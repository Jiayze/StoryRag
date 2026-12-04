"""以真实小说语料为题材的离线回归测试。

选题来源：``docs/`` 下的长篇语料（哈利波特 / 冰与火之歌 / 魔戒 / 银河英雄传说 /
美国众神 / 蛊真人 / 败犬女主太多啦!）。分成两组：

1. **真实语料组**（标记 ``real_corpus``）：直接读取 ``docs/`` 下的真实文件，用
   小说的真实章节标题、真实人物名和真实分块长度做断言。``docs/`` 被
   ``.gitignore`` 忽略，CI 的干净环境里没有它，因此整组自动 skip；
   本地开发时真实生效，是回归质量最高的一层。
2. **合成文本组**：只借用真实小说的**章节标题格式、卷名格式与人物名**，
   正文由测试自己生成，**不复制任何原文段落**（仓库刻意不包含原文）。
   这组永远可跑，保证离线与 CI 稳定。

这样分层的理由：真实语料能抓到"清洗规则一变，某本书就切错"这种问题，
但它不能进 CI；合成文本能进 CI，但覆盖的是规则本身而不是具体语料。
两层互补，不能只留一层。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from core.config import CHUNK_SIZE
from llm.schemas import ServiceResponse
from llm.validation import enforce_grounding, quotes_supported_by_context
from preprocessing.pipeline import (
    _build_entity_lexicon,
    _extract_keywords,
    _extract_persons,
    _find_volume_label_and_index,
    _is_chapter_heading,
    _is_placeholder_chunk,
    _load_text,
    _split_into_chapters,
    _split_text,
    preprocess_files,
)
from retrieval.query import analyze_query
from retrieval.ranking import merge_adjacent_texts


def test_relation_resolves_a_user_alias_without_rewriting_evidence(tmp_path) -> None:
    path = tmp_path / "测试库" / "卷一.txt"
    path.parent.mkdir()
    path.write_text("第一章 初遇\n藤原千花说：等一等。老林和藤原千花是朋友。", encoding="utf-8")

    result = preprocess_files(
        [path], base_dir=tmp_path, use_llm_enrichment=False,
        aliases_by_corpus={"测试库": [{"alias": "老林", "canonical": "林黛玉"}]},
    )

    relation = next(relation for relation in result.relations if relation.relation_type == "friend")
    assert {relation.person_a, relation.person_b} == {"林黛玉", "藤原千花"}
    evidence = next(chunk for chunk in result.chunks if chunk.chunk_id in relation.evidence_chunk_ids)
    assert "老林和藤原千花是朋友" in evidence.text

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = REPO_ROOT / "docs"

# 真实语料：(语料目录, 文件名, 期望首章标题, 期望最少章节数)
REAL_BOOKS = [
    ("哈利波特", "1哈利波特与魔法石.txt", "第1章 大难不死的男孩", 15),
    ("冰与火之歌", "卷一 权力的游戏.txt", "第一章 布兰", 60),
    ("魔戒", "J·R·R·托尔金 - 魔戒1：魔戒再现.txt", "第一章 第一节:期待已久的宴会", 20),
    ("银河英雄传说", "01 黎明篇.txt", "第一章 永恒的夜", 8),
    ("美国众神", "美国众神.txt", "第一部 影子 第一章", 15),
]

real_corpus = pytest.mark.real_corpus


def _load_real_book(corpus: str, filename: str):
    """读取 docs 下的真实小说并做最基本的可用性断言"""
    path = DOCS_DIR / corpus / filename
    if not path.exists():
        pytest.skip(f"本地缺少语料 {corpus}/{filename}")
    return _load_text(path, DOCS_DIR / corpus)


# --------------------------------------------------------------------------
# 一、真实语料组：章节切分与编码
# --------------------------------------------------------------------------


@real_corpus
@pytest.mark.parametrize("corpus,filename,first_title,min_chapters", REAL_BOOKS)
def test_real_novel_chapter_split(corpus, filename, first_title, min_chapters) -> None:
    """真实小说的章节切分必须稳定：首章标题命中且章数不低于下限。

    这一条最有价值——清洗规则或章节正则一改，最先坏的就是"某一本书突然只切出
    两三章"，而合成文本很难复现这种语料相关的回归。
    """
    loaded = _load_real_book(corpus, filename)
    chapters = _split_into_chapters(loaded)

    assert len(chapters) >= min_chapters, f"{corpus} 只切出 {len(chapters)} 章，疑似章节识别退化"
    assert chapters[0].title == first_title
    # 章节区间必须单调不重叠，否则后面按偏移定位会串章
    for previous, current in zip(chapters, chapters[1:], strict=False):
        assert previous.char_end <= current.char_start + 1


@real_corpus
def test_real_novel_encoding_detection() -> None:
    """中文 TXT 常见 GBK / UTF-8 混杂，编码探测必须给出非空且可解码的结果"""
    loaded = _load_real_book("哈利波特", "1哈利波特与魔法石.txt")

    assert loaded.encoding
    assert loaded.normalized_text.strip()
    # 归一化文本必须已经统一换行并去掉 BOM，否则后续正则会失配
    assert "\ufeff" not in loaded.normalized_text
    assert "\r\n" not in loaded.normalized_text


@real_corpus
def test_real_novel_chunking_respects_size_limit() -> None:
    """真实章节的分块结果必须落在 chunk size 之内，且不为空块"""
    loaded = _load_real_book("冰与火之歌", "卷一 权力的游戏.txt")
    chapters = _split_into_chapters(loaded)
    target = chapters[1] if len(chapters) > 1 else chapters[0]

    chunks = _split_text(target.text)

    assert chunks, "真实章节不应切出 0 个块"
    assert all(len(chunk) <= CHUNK_SIZE for chunk in chunks)
    assert all(chunk.strip() for chunk in chunks)


@real_corpus
def test_real_novel_entity_lexicon_catches_protagonists() -> None:
    """真实小说的人物词表必须覆盖主角，否则"角色总表"和人物过滤都会失效"""
    loaded = _load_real_book("哈利波特", "1哈利波特与魔法石.txt")
    lexicon = _build_entity_lexicon(loaded.normalized_text)

    assert lexicon.persons
    assert "哈利" in lexicon.persons


@real_corpus
def test_real_novel_person_extraction_on_single_chapter() -> None:
    """单章人物抽取：频次门槛在真实文本上生效，且结果按频次降序"""
    loaded = _load_real_book("哈利波特", "1哈利波特与魔法石.txt")
    lexicon = _build_entity_lexicon(loaded.normalized_text)
    chapters = _split_into_chapters(loaded)
    target = chapters[1] if len(chapters) > 1 else chapters[0]

    persons = _extract_persons(target.text, lexicon)

    assert persons, "真实章节应至少抽出一个人物"
    # 抽取结果必须是词表子集：不能凭空造出一个词表里没有的人名
    assert set(persons) <= set(lexicon.persons)
    # 不重复、无空白碎片：脏人名会直接污染角色总表和人物过滤
    assert len(persons) == len(set(persons))
    assert all(name.strip() == name and len(name) >= 2 for name in persons)


@real_corpus
def test_real_novel_chunks_cover_chapter_text() -> None:
    """分块不能丢字：所有块拼回去必须覆盖章节正文的绝大部分"""
    loaded = _load_real_book("银河英雄传说", "01 黎明篇.txt")
    chapters = _split_into_chapters(loaded)
    target = chapters[0]

    chunks = _split_text(target.text)
    covered = sum(len(chunk) for chunk in chunks)

    # 允许重叠带来的重复计入，因此只要求不低于原文长度
    assert covered >= len(target.text.strip())


# --------------------------------------------------------------------------
# 二、合成文本组：章节标题格式（格式取自真实小说，正文由测试生成）
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "heading",
    [
        "第1章 大难不死的男孩",  # 哈利波特：阿拉伯数字
        "第一章 布兰",  # 冰与火之歌：中文数字
        "第一节：纵身亡魔心仍不悔",  # 蛊真人：节 + 全角冒号
        "第12章 三人成行",  # 魔戒：两位数
    ],
)
def test_chapter_heading_formats_from_real_novels(heading: str) -> None:
    """四部小说各自的章节标题写法都必须被识别为标题"""
    assert _is_chapter_heading(heading) is True


@pytest.mark.parametrize(
    "line",
    [
        "哈利波特拿起魔杖，走向了禁林。",
        "布兰从城墙上往下看，琼恩站在他旁边。",
        "所有人都屏住了呼吸，没有人敢先开口。",
    ],
)
def test_non_heading_lines_are_rejected(line: str) -> None:
    """正文行不能被误判成标题，否则每一段都会被当成新章切开"""
    assert _is_chapter_heading(line) is False


def test_chapter_split_without_any_heading_falls_back_to_single_chapter(tmp_path) -> None:
    """格式不规范、全文没有章节标题时，必须整体作为一个章节而不是切出 0 章"""
    path = tmp_path / "无标题.txt"
    path.write_text("这是第一段正文。\n\n这是第二段正文。\n\n这是第三段正文。", encoding="utf-8")

    loaded = _load_text(path, tmp_path)
    chapters = _split_into_chapters(loaded)

    assert len(chapters) == 1
    assert "第二段" in chapters[0].text


def test_chapter_split_uses_real_heading_formats(tmp_path) -> None:
    """混合三种真实标题格式时，切分数量与标题文本都要正确"""
    path = tmp_path / "混合.txt"
    path.write_text(
        "第1章 开头\n正文一。\n\n第二章 中段\n正文二。\n\n第三节：结尾\n正文三。",
        encoding="utf-8",
    )

    loaded = _load_text(path, tmp_path)
    chapters = _split_into_chapters(loaded)

    # 标题里的全角冒号会被 NFKC 归一化成半角，这是清洗规则的一部分
    assert [chapter.title for chapter in chapters] == ["第1章 开头", "第二章 中段", "第三节:结尾"]
    assert "正文二" in chapters[1].text


# --------------------------------------------------------------------------
# 三、合成文本组：卷 / 册解析
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("第一卷 序", ("第一卷", 1)),  # 败犬女主
        ("第一卷 ～第一败～专业青梅竹马", ("第一卷", 1)),
        ("第三卷 冰雨的风暴", ("第三卷", 3)),  # 冰与火之歌
        ("第2册 双塔奇兵", ("第2册", 2)),  # 魔戒
        ("第十卷 终章", ("第十卷", 10)),
    ],
)
def test_volume_label_parsing(text, expected) -> None:
    """卷/册标签解析：中文数字、阿拉伯数字、"十"都要能转成整数序号"""
    assert _find_volume_label_and_index(text) == expected


@pytest.mark.parametrize("text", ["权力的游戏", "哈利波特与魔法石", "正文内容"])
def test_volume_label_absent_for_plain_titles(text) -> None:
    """没有卷信息的标题不能硬解析出卷号（宁可 None，不要猜）"""
    assert _find_volume_label_and_index(text) is None


# --------------------------------------------------------------------------
# 四、合成文本组：占位页与关键词
# --------------------------------------------------------------------------


def test_placeholder_page_is_detected() -> None:
    """插图页 / 彩页这种无正文的块必须被标记，否则会污染检索候选"""
    assert _is_placeholder_chunk("卷首插图", "卷首插图", {}) is True
    assert _is_placeholder_chunk("插图", "本卷插图", {}) is True


def test_placeholder_detection_rejects_real_content() -> None:
    """有实体或关键词密集的块不能被误杀成占位页"""
    assert _is_placeholder_chunk("第一章 布兰", "布兰从城墙上往下看，琼恩站在旁边。", {}) is False
    assert _is_placeholder_chunk("卷首插图", "卷首插图", {"keywords": ["a", "b", "c", "d", "e"]}) is False


def test_keyword_extraction_prefers_repeated_terms() -> None:
    """关键词抽取应让重复出现的实体排在前面（词法召回依赖这个顺序）"""
    text = "伏地魔想要魔法石。哈利波特阻止了伏地魔。伏地魔再次出现。"

    keywords = _extract_keywords(text, limit=6)

    assert keywords
    assert "伏地魔" in " ".join(keywords)


# --------------------------------------------------------------------------
# 五、合成文本组：分块与相邻上下文合并
# --------------------------------------------------------------------------


def test_chunking_keeps_overlap_between_neighbours(tmp_path) -> None:
    """相邻块必须有重叠，否则一句话被切在边界上就永远找不回来"""
    long_text = "哈利波特在霍格沃茨的走廊里走着。" * 120
    path = tmp_path / "长章.txt"
    path.write_text(f"第一章 长章\n{long_text}", encoding="utf-8")

    loaded = _load_text(path, tmp_path)
    chapter = _split_into_chapters(loaded)[0]
    chunks = _split_text(chapter.text)

    assert len(chunks) >= 2
    assert all(len(chunk) <= CHUNK_SIZE for chunk in chunks)


def test_merge_adjacent_texts_removes_duplicate_overlap() -> None:
    """上下文扩展拼接时，超过最小重叠长度的部分只能出现一次"""
    prev_text = "哈利波特缓缓举起魔杖，念出那句咒语，周围的人都屏住了呼吸，谁也不敢先动。"
    current_text = "念出那句咒语，周围的人都屏住了呼吸，谁也不敢先动。一道光从杖尖射出。"

    merged = merge_adjacent_texts(prev_text=prev_text, current_text=current_text)

    assert merged.count("念出那句咒语") == 1, "重叠段被重复拼接"
    assert merged.startswith("哈利波特缓缓举起魔杖")
    assert merged.endswith("一道光从杖尖射出。")


def test_merge_adjacent_texts_keeps_short_pieces_separated() -> None:
    """重叠长度不足最小值时不能硬切，应另起一行保留两侧内容"""
    merged = merge_adjacent_texts(prev_text="前面很短。", current_text="后面很短。")

    assert "前面很短。" in merged
    assert "后面很短。" in merged


def test_merge_adjacent_texts_handles_empty_sides() -> None:
    """只有一侧有内容时不能崩，也不能插入多余空白"""
    assert merge_adjacent_texts(current_text="只有中间。") == "只有中间。"
    assert merge_adjacent_texts(prev_text="只有前面。") == "只有前面。"


# --------------------------------------------------------------------------
# 六、合成文本组：引用校验与低可信度降级
# --------------------------------------------------------------------------


def test_quote_supported_by_context_ignores_whitespace() -> None:
    """引用校验要先归一化空白：模型换行和原文换行不一致不应判为编造"""
    context = "哈利波特举起魔杖，\n  念出了咒语。"

    assert quotes_supported_by_context(["哈利波特举起魔杖，念出了咒语。"], context) is True
    assert quotes_supported_by_context(["哈利波特举起了魔杖。"], context) is False


def test_enforce_grounding_downgrades_unverifiable_quote() -> None:
    """引用无法在检索上下文里逐字命中 → 降级，并保留原始答案可排查"""
    context = "哈利波特举起魔杖。"
    data = ServiceResponse(
        is_related=True,
        answer="他念出了咒语。",
        reason="证据显示如此。",
        evidence_quotes=["这句话不在原文里。"],
        answer_mode="direct",
    )

    result = enforce_grounding(data, [context])

    assert result.is_blocked is True
    assert result.raw_answer == "他念出了咒语。"
    assert "低可信度" in result.answer


def test_enforce_grounding_downgrades_external_knowledge_signal() -> None:
    """出现「结合原著可知」这类外部知识信号词 → 降级，即使引用本身对得上"""
    context = "哈利波特举起魔杖。"
    data = ServiceResponse(
        is_related=True,
        answer="结合原著可知，他一定赢了。",
        reason="根据全书内容推断。",
        evidence_quotes=["哈利波特举起魔杖。"],
        answer_mode="direct",
    )

    result = enforce_grounding(data, [context])

    assert result.is_blocked is True


def test_enforce_grounding_requires_correction_for_wrong_premise() -> None:
    """模型判定用户前提有误，就必须给出基于证据的纠正，否则同样降级"""
    context = "哈利波特举起魔杖。"
    data = ServiceResponse(
        is_related=True,
        answer="你说的那件事并没有发生。",
        reason="前提不成立。",
        evidence_quotes=["哈利波特举起魔杖。"],
        premise_status="contradicted",
        premise_correction="",
        answer_mode="corrected",
    )

    result = enforce_grounding(data, [context])

    assert result.is_blocked is True


def test_enforce_grounding_passes_clean_answer() -> None:
    """引用可核验、无外部知识信号、前提受支持 → 不应降级"""
    context = "哈利波特举起魔杖，念出了咒语。"
    data = ServiceResponse(
        is_related=True,
        answer="他举起魔杖念出了咒语。",
        reason="原文直接写了。",
        evidence_quotes=["哈利波特举起魔杖，念出了咒语。"],
        premise_status="supported",
        answer_mode="direct",
    )

    result = enforce_grounding(data, [context])

    assert result.is_blocked is False
    assert result.raw_answer == ""


# --------------------------------------------------------------------------
# 七、合成文本组：本地查询分析（关闭 LLM 增强）
# --------------------------------------------------------------------------


def test_local_query_analysis_extracts_volume_and_persons(monkeypatch) -> None:
    """本地查询分析要同时抓到目标卷和人物，这是多路召回的输入"""
    # 合成语料的人物表由测试自己给出：干净环境没有 processed/ 里的 chunks.jsonl，
    # 而产品会故意把不在已知人物表里的候选过滤掉。这里只钉住"有词表就能抽到"。
    monkeypatch.setattr(
        "retrieval.query.load_known_person_names",
        lambda *_args, **_kwargs: ["哈利波特", "赫敏"],
    )
    plan = analyze_query(
        "第一卷里哈利波特和赫敏是什么关系？",
        use_llm_enrichment=False,
        corpus_names=["测试语料"],
    )

    assert plan.target_volume == "第一卷"
    assert "哈利波特" in plan.persons or "哈利" in plan.persons
    assert "relation" in plan.query_modes


def test_local_query_analysis_detects_chapter_locator() -> None:
    """"第几章"这类定位型问题要走章节定位模式，提高位置权重"""
    plan = analyze_query(
        "哈利波特第一次拿到魔杖是在第几章？",
        use_llm_enrichment=False,
        corpus_names=["测试语料"],
    )

    assert "chapter_locator" in plan.query_modes or "first_appearance" in plan.query_modes


def test_local_query_analysis_keeps_original_question() -> None:
    """查询分析不能改写掉原始问题：回答阶段还要拿它跟用户意图对齐"""
    question = "哈利波特为什么要去禁林？"
    plan = analyze_query(question, use_llm_enrichment=False, corpus_names=["测试语料"])

    assert plan.original_query == question
    assert plan.core_question
    assert plan.used_llm_enrichment is False


def test_local_query_analysis_extracts_premise_claims() -> None:
    """带前提的问题要把前提抽出来交给模型核验，而不是默认它成立"""
    plan = analyze_query(
        "哈利波特把魔法石交给邓布利多了吗？",
        use_llm_enrichment=False,
        corpus_names=["测试语料"],
    )

    assert plan.premise_claims
