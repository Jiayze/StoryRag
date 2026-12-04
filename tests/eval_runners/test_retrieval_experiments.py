"""``eval/runners/evaluate_retrieval_optimization.py`` 里离线实验函数的测试。

覆盖这条"证据定位 → 重新分块 → 重映射题目 → 证据覆盖指标"的链路::

    normalize_offsets -> evidence_spans -> rechunk -> remap_questions
    -> evidence_coverage -> add_evidence_metrics

这条链路最容易"看起来对了":分块重叠会让 any-hit 口径虚高、跨块证据会被当成
单块命中、改 size 时若沿用旧 chunk ID 就等于换了标尺还比大小。用例全部用合成
章节 + 内存 payload,不打开真实 ``chroma_db``、不读真实语料、不联网、不调用
LLM 或 embedding。
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "eval" / "runners"
if str(SCRIPTS) not in sys.path:  # 被测脚本自己也会插,这里先插好让 import 可读
    sys.path.insert(0, str(SCRIPTS))

import evaluate_retrieval_optimization as exp  # noqa: E402

from retrieval.utils import normalize_for_lexical  # noqa: E402

# 有句读的长章节:每句都短于任何测试用的 size,保证走的是正常的句子分组路径。
CHAPTER_TEXT = (
    "第一章　雪夜来客\n\n"
    + "".join(f"第{index}句：哈利推开了霍格沃茨走廊尽头那扇沉重的木门。" for index in range(30))
    + "\n\n尾声：壁炉里的火苗慢慢矮了下去。"
)


# --------------------------------------------------------------------------- #
# 构造器                                                                        #
# --------------------------------------------------------------------------- #
def _chapter(
    chapter_id: str = "ch1",
    doc_id: str = "doc1",
    *,
    text: str = "",
    char_start: int = 0,
    **overrides: object,
) -> dict:
    """合成一个 chapter artifact(rechunk / evidence_spans 需要的字段全给齐)。"""
    chapter = {
        "chapter_id": chapter_id,
        "doc_id": doc_id,
        "corpus_name": "测试语料",
        "title": f"标题-{chapter_id}",
        "chapter_index": 0,
        "source_path": "docs/test.txt",
        "doc_name": "test.txt",
        "char_start": char_start,
        "summary": "章节摘要",
        "keywords": ["关键词"],
        "metadata": {"persons": ["哈利"], "locations": ["霍格沃茨"]},
        "text": text,
    }
    chapter.update(overrides)
    return chapter


def _source(rows: list[tuple[str, str, str]]) -> dict:
    """(chunk_id, chapter_id, 块正文) -> snapshot 结构(ids / documents / metadatas)。"""
    return {
        "ids": [row[0] for row in rows],
        "documents": [row[2] for row in rows],
        "metadatas": [{"chunk_id": row[0], "chapter_id": row[1]} for row in rows],
    }


def _payload(rows: list[tuple[str, str, int, int]]) -> dict:
    """(chunk_id, doc_id, char_start, char_end) -> add_evidence_metrics 需要的 payload。"""
    return {
        "ids": [row[0] for row in rows],
        "metadatas": [
            {"chunk_id": row[0], "doc_id": row[1], "char_start": row[2], "char_end": row[3]}
            for row in rows
        ],
    }


def _meta_by_id(payload: dict) -> dict[str, dict]:
    return dict(zip(payload["ids"], payload["metadatas"], strict=False))


def _compact(text: str) -> str:
    """和 rechunk 内部一致的去空白口径。"""
    return "".join(char for char in text if not char.isspace())


@pytest.fixture()
def chapter() -> dict:
    return _chapter(text=CHAPTER_TEXT, char_start=500)


# --------------------------------------------------------------------------- #
# normalize_offsets                                                             #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("text", "cleaned", "positions"),
    [
        (" 哈利，波特！\nA·B 你好。", "哈利波特a·b你好", [1, 2, 4, 5, 8, 9, 10, 12, 13]),
        ("第 12 章", "第12章", [0, 2, 3, 5]),
        ("", "", []),
        ("   \n\t！？，。“”", "", []),
    ],
)
def test_normalize_offsets_maps_characters_back_to_original(text: str, cleaned: str, positions: list[int]) -> None:
    """去标点/空白后,每个保留字符的坐标必须指回原文的同一个字符。"""
    assert exp.normalize_offsets(text) == (cleaned, positions)


def test_normalize_offsets_keeps_positions_monotonic_and_complete() -> None:
    text = "第一章\n他说：“我是哈利·波特！”\t然后 离开……"
    cleaned, positions = exp.normalize_offsets(text)

    assert len(cleaned) == len(positions)
    assert positions == sorted(positions)
    assert len(set(positions)) == len(positions)
    assert 0 < len(cleaned) < len(text)

    kept = set(positions)
    # 没被保留的字符,一定是 normalize_for_lexical 判为空的那些(标点/空白/数字)
    for index, char in enumerate(text):
        if index not in kept:
            assert normalize_for_lexical(char) == ""
    # 保留的字符逐个对得上,且没有整体偏移
    for char, index in zip(cleaned, positions, strict=False):
        assert normalize_for_lexical(text[index]) == char


# --------------------------------------------------------------------------- #
# evidence_spans                                                                #
# --------------------------------------------------------------------------- #
def test_evidence_spans_prefers_exact_gold_evidence_and_maps_to_chapter_offsets() -> None:
    text = "序章内容。" + "他看见了霍格沃茨的大厅。" + "随后他离开了。"
    chapter = _chapter(text=text, char_start=1000)
    source = _source([("old-1", "ch1", "他看见了霍格沃茨")])
    questions = [
        {"id": "q1", "question": "他看见了什么?", "gold_chunk_id": "old-1", "gold_evidence": "他看见了霍格沃茨的大厅。"}
    ]

    spans, methods = exp.evidence_spans(questions, source, [chapter])

    # 句号被 normalize 掉,所以 span 末尾落在"厅"之后,不含标点;坐标加上章节 char_start
    assert spans == {"q1": [("doc1", 1005, 1016)]}
    assert methods == {"q1": "gold_evidence"}


def test_evidence_spans_tolerates_whitespace_and_punctuation_differences() -> None:
    """gold_evidence 里的空白/异体标点不该影响定位,否则会被误判成需要 fallback。"""
    chapter = _chapter(text="序章内容。他看见了霍格沃茨的大厅。随后他离开了。")
    source = _source([("old-1", "ch1", "他看见了")])
    questions = [{"id": "q1", "gold_chunk_id": "old-1", "gold_evidence": "他 看见了\n霍格沃茨的大厅！"}]

    spans, methods = exp.evidence_spans(questions, source, [chapter])

    assert methods["q1"] == "gold_evidence"
    assert spans["q1"] == [("doc1", 5, 16)]


def test_evidence_spans_falls_back_to_source_chunk_and_labels_method() -> None:
    """gold_evidence 是模型改写的摘要时,回退到原 gold 块正文并显式标注方法。"""
    chunk_text = "他把魔杖放回了口袋"
    chapter = _chapter(text="开头段落。" + chunk_text + "结尾段落。", char_start=200)
    source = _source([("old-1", "ch1", chunk_text)])
    questions = [{"id": "q1", "gold_chunk_id": "old-1", "gold_evidence": "这是改写过的摘要式证据。"}]

    spans, methods = exp.evidence_spans(questions, source, [chapter])

    assert methods == {"q1": "source_chunk_fallback"}
    assert spans["q1"] == [("doc1", 205, 214)]  # 9 个字的块正文


def test_evidence_spans_raises_when_nothing_can_be_located() -> None:
    """完全定位不到证据必须抛错:静默排除难题会让实验指标虚高。"""
    chapter = _chapter(text="正文里完全没有目标证据。")
    source = _source([("old-1", "ch1", "这块正文也不在章节里")])
    questions = [{"id": "q-hard", "gold_chunk_id": "old-1", "gold_evidence": "找不到的证据"}]

    with pytest.raises(ValueError, match="q-hard"):
        exp.evidence_spans(questions, source, [chapter])


def test_evidence_spans_raises_when_gold_chapter_is_missing() -> None:
    """gold 块所属章节不在章节表里时同样报错,而不是把这道题丢掉。"""
    source = _source([("old-1", "ch-missing", "块正文")])
    questions = [{"id": "q1", "gold_chunk_id": "old-1", "gold_evidence": "块正文"}]

    with pytest.raises(ValueError, match="q1"):
        exp.evidence_spans(questions, source, [_chapter()])


def test_evidence_spans_returns_sorted_spans_for_multiple_gold_chunks() -> None:
    first = _chapter("ch1", "docA", text="甲段落。证据一在这里。")
    second = _chapter("ch2", "docB", text="乙段落。证据二在那里。", char_start=500)
    source = _source([("old-1", "ch1", "证据一在这里。"), ("old-2", "ch2", "证据二在那里。")])
    questions = [{"id": "q1", "gold_chunk_ids": ["old-2", "old-1"], "gold_evidence": "证据一在这里。"}]

    spans, methods = exp.evidence_spans(questions, source, [first, second])

    assert spans["q1"] == sorted(spans["q1"])
    assert {span[0] for span in spans["q1"]} == {"docA", "docB"}
    # 同一题包含回退时，整体按回退标注，不把它冒充全部精确定位。
    assert set(methods) == {"q1"}


def test_evidence_spans_rejects_partial_evidence_when_one_gold_chunk_fails() -> None:
    """任意 gold 定位失败必须报错，避免把部分证据冒充完整证据。"""
    chunk_text = "他把魔杖放回了口袋"
    chapter = _chapter(text="开头段落。" + chunk_text + "结尾段落。")
    source = _source([("old-1", "ch1", chunk_text), ("old-2", "ch-missing", "另一块")])
    questions = [
        {"id": "q1", "gold_chunk_ids": ["old-1", "old-2"], "gold_evidence": "两条都定位不到的证据"}
    ]

    with pytest.raises(ValueError, match="q1"):
        exp.evidence_spans(questions, source, [chapter])


# --------------------------------------------------------------------------- #
# rechunk                                                                       #
# --------------------------------------------------------------------------- #
def test_rechunk_different_sizes_cover_whole_chapter_with_chapter_offsets(chapter: dict) -> None:
    sizes = (80, 300, 700)
    payloads = {size: exp.rechunk([chapter], size, overlap=10) for size in sizes}
    compact = _compact(chapter["text"])
    counts: dict[int, int] = {}

    for size, payload in payloads.items():
        assert payload["source"] == f"rechunk-{size}"
        assert len(payload["ids"]) == len(payload["documents"]) == len(payload["metadatas"]) == len(set(payload["ids"]))
        covered: set[int] = set()
        for document, meta in zip(payload["documents"], payload["metadatas"], strict=False):
            assert meta["chunk_id"] in payload["ids"]
            assert meta["doc_id"] == "doc1" and meta["chapter_id"] == "ch1"
            # 块正文 == 去空白文本上的连续切片,compact_* 自洽
            assert meta["compact_start"] < meta["compact_end"]
            assert compact[meta["compact_start"] : meta["compact_end"]] == document
            # char_start/char_end 指回原章节:按它切片再去空白,应当还原出块正文
            start = meta["char_start"] - chapter["char_start"]
            end = meta["char_end"] - chapter["char_start"]
            assert 0 <= start < end <= len(chapter["text"])
            assert _compact(chapter["text"][start:end]) == document
            covered.update(range(meta["compact_start"], meta["compact_end"]))
        # 不重叠的并集必须铺满整章,不能有空洞
        assert covered == set(range(len(compact)))
        counts[size] = len(payload["ids"])

    # 同一章:size 越小块越多;块 ID 含 size 与坐标,不同 size 不会撞 ID
    assert counts[80] > counts[300] > counts[700]
    assert len({payloads[size]["ids"][0] for size in sizes}) == 3


def test_rechunk_links_neighbors_inside_a_chapter_only() -> None:
    first = _chapter("ch1", "doc1", text=CHAPTER_TEXT, char_start=0)
    second = _chapter("ch2", "doc2", text="另一个章节。" * 40, char_start=9000)
    payload = exp.rechunk([first, second], 200, overlap=20)
    meta_by_id = _meta_by_id(payload)

    for chapter_id in ("ch1", "ch2"):
        ids = [chunk_id for chunk_id in payload["ids"] if meta_by_id[chunk_id]["chapter_id"] == chapter_id]
        assert len(ids) > 1
        for index, chunk_id in enumerate(ids):
            previous = ids[index - 1] if index else ""
            following = ids[index + 1] if index + 1 < len(ids) else ""
            assert meta_by_id[chunk_id]["prev_chunk_id"] == previous
            assert meta_by_id[chunk_id]["next_chunk_id"] == following


def test_rechunk_overrides_chunk_size_and_overlap_then_restores_them(chapter: dict, monkeypatch) -> None:
    from preprocessing import pipeline

    monkeypatch.setattr(pipeline, "CHUNK_SIZE", 777)
    monkeypatch.setattr(pipeline, "CHUNK_OVERLAP", 66)
    seen: dict[str, int] = {}
    original = pipeline._split_text

    def spy(text: str) -> list[str]:
        seen["size"] = pipeline.CHUNK_SIZE
        seen["overlap"] = pipeline.CHUNK_OVERLAP
        return original(text)

    monkeypatch.setattr(pipeline, "_split_text", spy)

    exp.rechunk([chapter], 120, overlap=30)

    assert seen == {"size": 120, "overlap": 30}
    assert (pipeline.CHUNK_SIZE, pipeline.CHUNK_OVERLAP) == (777, 66)


def test_rechunk_restores_chunk_size_even_when_splitting_fails(chapter: dict, monkeypatch) -> None:
    from preprocessing import pipeline

    monkeypatch.setattr(pipeline, "CHUNK_SIZE", 500)
    monkeypatch.setattr(pipeline, "CHUNK_OVERLAP", 80)

    def boom(_text: str) -> list[str]:
        raise RuntimeError("分块失败")

    monkeypatch.setattr(pipeline, "_split_text", boom)

    with pytest.raises(RuntimeError, match="分块失败"):
        exp.rechunk([chapter], 100)

    assert (pipeline.CHUNK_SIZE, pipeline.CHUNK_OVERLAP) == (500, 80)


def test_rechunk_never_touches_llm_or_embedding_models(chapter: dict, monkeypatch) -> None:
    """rechunk 只做纯离线分块:任何模型入口被调用都要立刻炸出来。"""
    import retrieval.embedding as embedding
    from preprocessing import pipeline

    def forbidden(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("rechunk 不应调用 LLM / embedding")

    monkeypatch.setattr(embedding, "get_embedding_model", forbidden)
    monkeypatch.setattr(pipeline, "build_enricher", forbidden)

    payload = exp.rechunk([chapter], 200)

    assert payload["documents"]
    assert "embeddings" not in payload and "vectors" not in payload


@pytest.mark.parametrize("prefix,suffix", [("", ""), ("短句。", ""), ("", "。末尾短句。")])
def test_rechunk_covers_long_text_without_sentence_breaks(prefix, suffix) -> None:
    """无句读长段(诗歌/长对白/无标点排版)也应该能完整覆盖。"""
    chapter = _chapter(text=prefix + "".join(f"第{index}节内容各异" for index in range(100)) + suffix)
    payload = exp.rechunk([chapter], 500, overlap=120)
    compact = _compact(chapter["text"])
    covered: set[int] = set()

    for document, meta in zip(payload["documents"], payload["metadatas"], strict=False):
        assert compact[meta["compact_start"] : meta["compact_end"]] == document
        covered.update(range(meta["compact_start"], meta["compact_end"]))

    assert covered == set(range(len(compact)))


def test_context_index_caps_extra_candidates_without_hard_filtering() -> None:
    """章索引最多四章、每章四块；返回追加候选而不是过滤后的原候选。"""
    import numpy as np

    chapters = [f"chapter-{i}" for i in range(5)]
    descriptions = np.asarray([[1, 0], [0.9, 0.1], [0.7, 0.3], [0.3, 0.7], [-1, 0]])
    ids = [f"{chapter}/{i}" for chapter in chapters for i in range(6)]
    payload = {
        "ids": ids,
        "documents": ids,
        "metadatas": [{"chunk_id": chunk_id, "chapter_id": chunk_id.split("/")[0]} for chunk_id in ids],
        "embeddings": np.asarray([[1, i] for _ in chapters for i in range(6)]),
    }
    extra = exp.context_candidates(payload, chapters, descriptions, [1, 0])
    assert len(extra) == 16
    assert not any(doc.metadata["chapter_id"] == "chapter-4" for doc, _ in extra)
    for chapter in chapters[:4]:
        selected = [doc for doc, _ in extra if doc.metadata["chapter_id"] == chapter]
        assert [doc.id for doc in selected] == [f"{chapter}/{i}" for i in range(4)]
        assert all(doc.metadata["retrieval_sources"] == ["context_index"] for doc in selected)


# --------------------------------------------------------------------------- #
# remap_questions                                                               #
# --------------------------------------------------------------------------- #
def _boundary_span(chapter: dict, payload: dict) -> list[tuple[str, int, int]]:
    """构造一段正好跨过第 0/1 块边界的证据区间。"""
    first = payload["metadatas"][0]
    return [(first["doc_id"], first["char_end"] - 5, first["char_end"] + 5)]


def test_remap_questions_uses_new_chunk_ids_and_full_union_coverage(chapter: dict) -> None:
    payloads = {size: exp.rechunk([chapter], size, overlap=10) for size in (80, 300)}
    questions = [{"id": "q1", "question": "问题", "gold_chunk_id": "old-1", "gold_chunk_ids": ["old-1", "old-2"]}]
    mapped: dict[int, dict] = {}

    for size, payload in payloads.items():
        span = _boundary_span(chapter, payload)
        result = exp.remap_questions(questions, {"q1": span}, payload)
        mapped[size] = result[0]

        ids = result[0]["gold_chunk_ids"]
        assert ids and result[0]["gold_chunk_id"] == ids[0]
        assert set(ids) <= set(payload["ids"])
        # 不沿用旧 gold ID:换了 size 就是换了标尺
        assert not set(ids) & {"old-1", "old-2"}
        # 顺序与 payload 一致,可以直接当排名/截断用
        order = {chunk_id: index for index, chunk_id in enumerate(payload["ids"])}
        assert ids == sorted(ids, key=order.__getitem__)
        # 跨边界的证据必须由多个新块的并集才覆盖完整
        assert len(ids) >= 2
        assert exp.evidence_coverage(span, _meta_by_id(payload), ids) == pytest.approx(1.0)
        assert exp.evidence_coverage(span, _meta_by_id(payload), ids[:1]) < 1.0

    assert set(mapped[80]["gold_chunk_ids"]) != set(mapped[300]["gold_chunk_ids"])


def test_remap_questions_does_not_mutate_original_questions(chapter: dict) -> None:
    questions = [
        {
            "id": "q1",
            "question": "问题",
            "options": ["A", "B"],
            "gold_chunk_id": "old-1",
            "gold_chunk_ids": ["old-1"],
        }
    ]
    before = copy.deepcopy(questions)
    payload = exp.rechunk([chapter], 200, overlap=10)

    mapped = exp.remap_questions(questions, {"q1": _boundary_span(chapter, payload)}, payload)

    assert questions == before
    assert mapped[0] is not questions[0]
    assert mapped[0]["question"] == "问题" and mapped[0]["options"] == ["A", "B"]


def test_remap_questions_raises_when_no_new_chunk_covers_evidence(chapter: dict) -> None:
    payload = exp.rechunk([chapter], 200, overlap=10)
    questions = [{"id": "q1", "question": "问题", "gold_chunk_id": "old-1"}]

    with pytest.raises(ValueError, match="q1"):
        exp.remap_questions(questions, {"q1": [("别的书", 0, 50)]}, payload)


# --------------------------------------------------------------------------- #
# evidence_coverage                                                             #
# --------------------------------------------------------------------------- #
def test_evidence_coverage_dedupes_overlapping_chunks_and_clamps_overflow() -> None:
    metadata = {
        "head": {"doc_id": "d1", "char_start": 0, "char_end": 10},
        "tail": {"doc_id": "d1", "char_start": 5, "char_end": 20},
        "wide": {"doc_id": "d1", "char_start": 0, "char_end": 100},
    }
    spans = [("d1", 0, 20)]

    assert exp.evidence_coverage(spans, metadata, ["head", "tail"]) == pytest.approx(1.0)
    # 同一个块被列多次也只算一次
    assert exp.evidence_coverage(spans, metadata, ["head", "tail", "head", "tail"]) == pytest.approx(1.0)
    # 块比证据区间长,不能算出 >100% 的覆盖
    assert exp.evidence_coverage(spans, metadata, ["wide"]) == pytest.approx(1.0)
    assert exp.evidence_coverage(spans, metadata, ["head"]) == pytest.approx(0.5)
    assert exp.evidence_coverage(spans, metadata, ["tail"]) == pytest.approx(0.75)


def test_evidence_coverage_requires_union_across_blocks() -> None:
    metadata = {
        "head": {"doc_id": "d1", "char_start": 0, "char_end": 10},
        "tail": {"doc_id": "d1", "char_start": 10, "char_end": 20},
        "middle": {"doc_id": "d1", "char_start": 12, "char_end": 18},
    }
    spans = [("d1", 0, 20)]

    assert exp.evidence_coverage(spans, metadata, ["head"]) == pytest.approx(0.5)
    # middle 完全落在 tail 里面,单独加它不会增加覆盖
    assert exp.evidence_coverage(spans, metadata, ["tail", "middle"]) == pytest.approx(0.5)
    assert exp.evidence_coverage(spans, metadata, ["head", "tail"]) == pytest.approx(1.0)
    # 顺序无关
    assert exp.evidence_coverage(spans, metadata, ["tail", "head"]) == pytest.approx(1.0)


def test_evidence_coverage_ignores_chunks_from_other_documents() -> None:
    metadata = {
        "other": {"doc_id": "d2", "char_start": 0, "char_end": 20},
        "mine": {"doc_id": "d1", "char_start": 0, "char_end": 10},
    }
    spans = [("d1", 0, 20)]

    assert exp.evidence_coverage(spans, metadata, ["other"]) == pytest.approx(0.0)
    assert exp.evidence_coverage(spans, metadata, ["other", "mine"]) == pytest.approx(0.5)


def test_evidence_coverage_returns_zero_without_candidates_or_span() -> None:
    metadata = {"a": {"doc_id": "d1", "char_start": 0, "char_end": 10}}

    assert exp.evidence_coverage([("d1", 0, 20)], metadata, []) == pytest.approx(0.0)
    assert exp.evidence_coverage([("d1", 0, 20)], metadata, ["missing-id"]) == pytest.approx(0.0)
    assert exp.evidence_coverage([], metadata, ["a"]) == pytest.approx(0.0)
    # 零长度证据区间不做除零
    assert exp.evidence_coverage([("d1", 5, 5)], metadata, ["a"]) == pytest.approx(0.0)


def test_evidence_coverage_handles_multiple_spans_separately() -> None:
    metadata = {
        "a": {"doc_id": "d1", "char_start": 0, "char_end": 10},
        "b": {"doc_id": "d1", "char_start": 10, "char_end": 20},
    }
    spans = [("d1", 0, 10), ("d1", 10, 20)]

    assert exp.evidence_coverage(spans, metadata, ["a"]) == pytest.approx(0.5)
    assert exp.evidence_coverage(spans, metadata, ["a", "b"]) == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# add_evidence_metrics                                                          #
# --------------------------------------------------------------------------- #
def test_add_evidence_metrics_does_not_let_any_hit_pass_as_full_evidence() -> None:
    payload = _payload([("c1", "d1", 0, 10), ("c2", "d1", 10, 20)])
    row = {"metrics": {"stages": {"q1": {"final_output": {"chunk_ids": ["c1", "c2"]}}}}}

    exp.add_evidence_metrics(row, {"q1": [("d1", 0, 20)]}, payload)
    metrics = row["metrics"]

    # 第 1 名 c1 就与证据有交集(any-hit),但只覆盖一半
    assert metrics["evidence_full_recall"]["1"] == pytest.approx(0.0)
    assert metrics["evidence_full_recall"]["3"] == pytest.approx(100.0)
    # 完整证据 MRR 记在第 2 名,而不是 any-hit 的第 1 名
    assert metrics["evidence_mrr"] == pytest.approx(0.5)


def test_add_evidence_metrics_averages_first_fully_covered_rank() -> None:
    payload = _payload([("c1", "d1", 0, 10), ("c2", "d1", 10, 20)])
    row = {
        "metrics": {
            "stages": {
                "q1": {"final_output": {"chunk_ids": ["c1"]}},
                "q2": {"final_output": {"chunk_ids": ["c1", "c2"]}},
            }
        }
    }

    exp.add_evidence_metrics(row, {"q1": [("d1", 0, 10)], "q2": [("d1", 10, 20)]}, payload)
    metrics = row["metrics"]

    assert metrics["evidence_mrr"] == pytest.approx((1.0 + 0.5) / 2)
    assert metrics["evidence_full_recall"] == {"1": 50.0, "3": 100.0, "5": 100.0, "10": 100.0}


def test_add_evidence_metrics_counts_questions_without_results_as_misses() -> None:
    """没有出现在 stages 里的题(例如检索抛错)按未命中计,不能从分母里消失。"""
    payload = _payload([("c1", "d1", 0, 10), ("c2", "d1", 10, 20)])
    row = {"metrics": {"stages": {"q1": {"final_output": {"chunk_ids": ["c1"]}}}}}

    exp.add_evidence_metrics(row, {"q1": [("d1", 0, 10)], "q2": [("d1", 10, 20)]}, payload)
    metrics = row["metrics"]

    assert metrics["evidence_mrr"] == pytest.approx(0.5)
    assert metrics["evidence_full_recall"]["10"] == pytest.approx(50.0)


def test_add_evidence_metrics_only_looks_at_top_10() -> None:
    """证据要靠第 11 名才凑齐时,@10 必须算未命中。"""
    row = {
        "metrics": {
            "stages": {
                # 第 1 名就完整覆盖
                "cutoff": {"final_output": {"chunk_ids": ["c1"]}},
                # 前 10 名里最后一名是 c1,刚好凑齐
                "tenth": {"final_output": {"chunk_ids": [*(f"p{index}" for index in range(9)), "c1"]}},
                # c1 被挤到第 11 名,前 10 名只覆盖 10/11
                "eleventh": {"final_output": {"chunk_ids": [*(f"p{index}" for index in range(10)), "c1"]}},
            }
        }
    }
    payload = _payload([("c1", "d1", 0, 20)] + [(f"p{index}", "d1", index, index + 1) for index in range(10)])

    exp.add_evidence_metrics(
        row,
        {"cutoff": [("d1", 0, 20)], "tenth": [("d1", 0, 11)], "eleventh": [("d1", 0, 11)]},
        payload,
    )
    metrics = row["metrics"]

    assert metrics["evidence_mrr"] == pytest.approx((1.0 + 0.1 + 0.0) / 3)
    assert metrics["evidence_full_recall"] == {
        "1": pytest.approx(100 / 3),
        "3": pytest.approx(100 / 3),
        "5": pytest.approx(100 / 3),
        "10": pytest.approx(200 / 3),
    }


def test_json_result_survives_temporary_windows_file_lock(tmp_path, monkeypatch) -> None:
    """查看结果时的短暂文件占用不应破坏上一份结果，也不应丢掉新结果。"""
    target = tmp_path / "results.json"
    target.write_text('{"旧结果": true}', encoding="utf-8")
    original = Path.replace
    attempts = []

    def occupied_once(path, destination):
        attempts.append(path)
        if len(attempts) == 1:
            assert target.read_text(encoding="utf-8") == '{"旧结果": true}'
            raise OSError(22, "模拟 Windows 文件占用")
        return original(path, destination)

    monkeypatch.setattr(Path, "replace", occupied_once)
    monkeypatch.setattr(exp.time, "sleep", lambda _: None)
    exp.write_json(target, {"新结果": [1, 2]})
    assert len(attempts) == 2
    assert json.loads(target.read_text(encoding="utf-8")) == {"新结果": [1, 2]}
    assert not target.with_suffix(".json.tmp").exists()


def test_json_result_preserves_previous_file_when_replace_remains_blocked(tmp_path, monkeypatch) -> None:
    target = tmp_path / "results.json"
    target.write_text('{"有效结果": 1}', encoding="utf-8")

    def occupied(path, destination):
        raise PermissionError(13, "持续文件占用")

    monkeypatch.setattr(Path, "replace", occupied)
    monkeypatch.setattr(exp.time, "sleep", lambda _: None)
    with pytest.raises(PermissionError):
        exp.write_json(target, {"新结果": 2})
    assert json.loads(target.read_text(encoding="utf-8")) == {"有效结果": 1}
