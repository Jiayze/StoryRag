"""把 CLongEval 的长故事问答（LStQA）导入成 StoryRAG 能直接评测的格式。

为什么需要这样一个脚本
----------------------
CLongEval 的原始 jsonl 是「长文本理解」格式（`context` / `query` / `answer` / `refered_chunk`），
而 StoryRAG 的评测集是「检索式 RAG」格式（必须有 `gold_chunk_id` 指向向量库里的块）。
两者之间差一次「切块对齐」，这就是本脚本要做的事。

两阶段设计（重要：第一阶段完全不碰向量库，零风险）
------------------------------------------------
**阶段 1（默认）** —— 只写文件，不建库：
  - 把 60 个故事写成 ``docs/<corpus>/story_001.txt`` 等（**写成已归一化的文本**，见下）
  - 生成 ``eval/questions/<corpus>.json``，其中 ``gold_chunk_id`` 暂为 null，
    但记录好 ``gold_char_start`` / ``gold_char_end``（gold 证据在故事文本里的字符区间）

**阶段 2（--phase fill）** —— 建库之后回填 ``gold_chunk_id``：
  - 读向量库里该 corpus 的块（每块带 ``char_start`` / ``char_end``）
  - 用字符区间求交集，把 gold 区间覆盖到的块全部找出来
  - ``gold_chunk_id`` 写成「交集最大的一块」（向后兼容现有评测集格式）
    ``gold_chunk_ids`` 写成「覆盖 gold 区间的全部块」（更准确，run_eval 会优先用它）

为什么要把文本「先归一化再写盘」
------------------------------
StoryRAG 的预处理会做 NFKC 归一化 + 逐行 strip + 空白折叠（``_normalize_text``），
块上的 ``char_start`` / ``char_end`` 是**归一化之后**的坐标。
如果直接写原始文本，字符偏移会和块坐标对不上，gold 区间就定位错了。
好在 ``_normalize_text`` 是幂等的（实测 60 个故事全部成立），
所以「先归一化再写盘」之后，块坐标就和我们记录的区间在同一个坐标系里了。

实测依据（small 集 294 题）
- ``refered_chunk`` 是 ``context`` 的逐字子串：294/294 能定位
- 归一化之后仍能定位：294/294
- ``context`` 是完整故事（同一故事的多道题共享同一 ``context``），
  所以 gold 位置在全文里是分散的（实测同一故事 9 道题落在 0%~95%），能真正测「中段遗忘」
- 不要用 ``chunk_start_token_idx`` / ``chunk_end_token_idx``：实测其与 token/字符比自相矛盾，
  语义不可靠，本脚本只用字符串匹配

用法::

    # 阶段 1：生成 docs/ 与 eval/questions/（不建库）
    python scripts/import_clongeval.py

    # 建库（用 corpus 级函数，别用 build_vector_db_from_files，那个会重建整库！）
    # 见知识库模块的 build_corpus_vector_db

    # 阶段 2：回填 gold_chunk_id
    python scripts/import_clongeval.py --phase fill
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DEFAULT_INPUT = ROOT / "eval" / "datasets" / "CLongEval" / "1-1_long_story_qa" / "small.jsonl"

#: CLongEval 的 context 有一部分带「全文\n」前缀（实测 10/294），写盘前要剥掉，
#: 否则它会混进正文、成为第一章的标题。
CONTEXT_PREFIX = "全文\n"

#: 疑问词 → StoryRAG 的七类题型。**这是启发式规则**，不是 CLongEval 的官方标注，
#: 用 --types none 可以关掉（全部记 detail）。分题型统计时要记得这一点。
TYPE_RULES: list[tuple[tuple[str, ...], str]] = [
    (("哪里", "哪一", "哪儿", "什么地方", "何处", "在哪"), "location"),
    (("为什么", "为何", "原因", "凭什么", "怎么会"), "causal"),
    (("感觉", "心情", "情绪", "态度", "评价", "想法", "认为"), "emotion"),
    (("哪些", "都有谁", "几个", "多少"), "detail"),
    (("谁",), "relation"),
    (("如何", "怎么", "怎样", "做什么"), "event"),
]


def normalize_text(text: str) -> str:
    """复用预处理管线自己的归一化，保证写盘文本与块坐标同坐标系。"""
    from preprocessing.pipeline import _normalize_text

    return _normalize_text(text)


def guess_question_type(question: str) -> str:
    for keywords, qtype in TYPE_RULES:
        if any(kw in question for kw in keywords):
            return qtype
    return "detail"


def load_records(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_stories(records: list[dict]) -> tuple[dict[str, dict], list[dict]]:
    """按归一化文本去重出故事，并给每题算出 gold 字符区间。

    返回 (story_by_id, questions)。
    """
    stories: dict[str, dict] = {}
    by_text: dict[str, str] = {}  # normalized_text -> story_id
    questions: list[dict] = []

    for record in records:
        raw_context = record["context"]
        raw_refered = record["refered_chunk"]
        if raw_context.startswith(CONTEXT_PREFIX):
            raw_context = raw_context[len(CONTEXT_PREFIX):]
            if raw_refered.startswith(CONTEXT_PREFIX):
                raw_refered = raw_refered[len(CONTEXT_PREFIX):]

        context = normalize_text(raw_context)
        refered = normalize_text(raw_refered)

        story_id = by_text.get(context)
        if story_id is None:
            story_id = f"story_{len(stories) + 1:03d}"
            by_text[context] = story_id
            stories[story_id] = {"story_id": story_id, "text": context}

        span_start = context.find(refered)
        questions.append(
            {
                "record_id": record.get("id", ""),
                "story_id": story_id,
                "question": record["query"],
                "gold_answer": record["answer"],
                "gold_evidence": refered,
                "gold_char_start": span_start,
                "gold_char_end": (span_start + len(refered)) if span_start >= 0 else -1,
                "gold_span_located": span_start >= 0,
            }
        )

    return stories, questions


def phase_import(args) -> int:
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"找不到输入文件：{input_path}")
        print("请先下载：见 eval/DATASET-RESOURCES.md 第八节")
        return 2

    records = load_records(input_path)
    stories, questions = build_stories(records)

    located = sum(1 for q in questions if q["gold_span_located"])
    print(f"读入 {len(records)} 条 → {len(stories)} 个故事 / {len(questions)} 道题")
    print(f"gold 区间定位成功：{located}/{len(questions)}")
    if located < len(questions):
        missing = [q["record_id"] for q in questions if not q["gold_span_located"]]
        print(f"  ⚠️ 未定位的题（会被跳过）：{missing[:10]}{' …' if len(missing) > 10 else ''}")

    # ---- 写故事正文 ----
    corpus_dir = Path(args.doc_dir) / args.corpus_name
    corpus_dir.mkdir(parents=True, exist_ok=True)
    for story in stories.values():
        (corpus_dir / f"{story['story_id']}.txt").write_text(story["text"], encoding="utf-8")
    print(f"已写入 {len(stories)} 个故事正文 → {corpus_dir}")

    # ---- 写评测集 ----
    dataset: list[dict] = []
    for index, question in enumerate(questions, start=1):
        if not question["gold_span_located"]:
            continue
        qtype = "detail" if args.types == "none" else guess_question_type(question["question"])
        dataset.append(
            {
                "id": f"ce-{index:03d}",
                "question": question["question"],
                "question_type": qtype,
                # CLongEval 只提供「证据片段」，不提供章节/卷，留空
                "gold_answer": question["gold_answer"],
                "gold_chunk_id": None,  # 阶段 2 回填
                "gold_chunk_ids": None,  # 阶段 2 回填（覆盖式，优先使用）
                "gold_evidence": question["gold_evidence"],
                "chapter": "",
                "volume": "",
                # ---- 以下为本脚本的扩展字段，run_eval 会忽略 ----
                "story_id": question["story_id"],
                "doc_name": f"{question['story_id']}.txt",
                "source_record_id": question["record_id"],
                "gold_char_start": question["gold_char_start"],
                "gold_char_end": question["gold_char_end"],
            }
        )

    questions_dir = Path(args.questions_dir)
    questions_dir.mkdir(parents=True, exist_ok=True)
    out_path = questions_dir / f"{args.corpus_name}.json"
    out_path.write_text(
        json.dumps({"corpus": args.corpus_name, "questions": dataset}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"已写入评测集 {len(dataset)} 题 → {out_path}")

    # ---- 统计：gold 区间有多长、会不会跨块 ----
    spans = [q["gold_char_end"] - q["gold_char_start"] for q in dataset]
    print()
    print("gold 证据区间长度：中位 %d 字符，最长 %d 字符" % (
        int(statistics.median(spans)), max(spans)))
    over = sum(1 for s in spans if s > args.chunk_size)
    print(f"超过单块大小（{args.chunk_size} 字符）的：{over}/{len(spans)}"
          f" → 这些题的 gold 会**跨多个块**，必须用 gold_chunk_ids 才算得准")
    types = defaultdict(int)
    for item in dataset:
        types[item["question_type"]] += 1
    print("题型分布（启发式）：", dict(sorted(types.items(), key=lambda kv: -kv[1])))
    print()
    print("下一步：")
    print(f"  1) 用 build_corpus_vector_db('{args.corpus_name}') 建库（**不要**用 build_vector_db_from_files）")
    print("  2) 再跑 python scripts/import_clongeval.py --phase fill")
    return 0


def _overlap(start_a: int, end_a: int, start_b: int, end_b: int) -> int:
    return max(0, min(end_a, end_b) - max(start_a, start_b))


def phase_fill(args) -> int:
    questions_path = Path(args.questions_dir) / f"{args.corpus_name}.json"
    if not questions_path.exists():
        print(f"找不到评测集：{questions_path}，请先跑阶段 1")
        return 2

    import chromadb

    from core.config import CHROMA_DB_DIR

    payload = json.loads(questions_path.read_text(encoding="utf-8"))
    dataset = payload["questions"]

    client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
    collection = client.get_collection("langchain")
    got = collection.get(where={"corpus_name": args.corpus_name}, include=["metadatas"])

    chunks_by_doc: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    for meta in got.get("metadatas") or []:
        cid = str(meta.get("chunk_id") or "")
        if not cid:
            continue
        doc_key = str(meta.get("doc_name") or "")
        if not doc_key:
            doc_key = Path(str(meta.get("relative_path") or "")).name
        try:
            start = int(meta.get("char_start"))
            end = int(meta.get("char_end"))
        except (TypeError, ValueError):
            continue
        chunks_by_doc[doc_key].append((start, end, cid))

    total_chunks = sum(len(v) for v in chunks_by_doc.values())
    print(f"向量库里语料「{args.corpus_name}」共 {total_chunks} 块，覆盖 {len(chunks_by_doc)} 个文档")
    if not total_chunks:
        print("没有找到块——请确认已经建库，且 corpus_name 一致。")
        return 1

    filled = 0
    unfilled: list[str] = []
    cover_counts: dict[int, int] = defaultdict(int)

    for item in dataset:
        doc_key = item.get("doc_name") or ""
        candidates = chunks_by_doc.get(doc_key) or []
        start = item.get("gold_char_start")
        end = item.get("gold_char_end")
        if not candidates or start is None or end is None or start < 0:
            unfilled.append(item["id"])
            continue

        scored = sorted(
            ((_overlap(start, end, cs, ce), cs, ce, cid) for cs, ce, cid in candidates),
            key=lambda row: -row[0],
        )
        ranked = [cid for overlap, _, _, cid in scored if overlap > 0]
        if not ranked:
            unfilled.append(item["id"])
            continue

        # 贪心覆盖：按交集从小到大累加，直到盖住 gold 区间的 90%
        target = (end - start) * 0.9
        covered = 0
        picked: list[str] = []
        for overlap, _, _, cid in scored:
            if overlap <= 0 or covered >= target:
                break
            picked.append(cid)
            covered += overlap
        if not picked:
            picked = [ranked[0]]

        item["gold_chunk_id"] = scored[0][3]  # 交集最大的一块，兼容旧格式
        item["gold_chunk_ids"] = picked  # 覆盖式，run_eval 优先使用
        filled += 1
        cover_counts[len(picked)] += 1

    questions_path.write_text(
        json.dumps({"corpus": args.corpus_name, "questions": dataset}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"回填成功：{filled}/{len(dataset)}")
    print("每题 gold 块数分布：", dict(sorted(cover_counts.items())))
    if unfilled:
        print(f"⚠️ 未回填的题（{len(unfilled)} 道）：{unfilled[:10]}{' …' if len(unfilled) > 10 else ''}")
        print("   常见原因：该故事的块没进库（doc_name 对不上），或文本归一化后偏移仍不一致。")
    print(f"已更新 → {questions_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="导入 CLongEval LStQA 到 StoryRAG 评测格式")
    parser.add_argument("--input", default=str(DEFAULT_INPUT), help="CLongEval jsonl 路径")
    parser.add_argument("--corpus-name", default="CLongEval-LStQA", help="写入向量库时的 corpus_name")
    parser.add_argument("--phase", choices=("import", "fill"), default="import")
    parser.add_argument("--types", choices=("auto", "none"), default="auto",
                        help="auto=按疑问词猜题型；none=全部记 detail")
    parser.add_argument("--doc-dir", default=str(ROOT / "docs"))
    parser.add_argument("--questions-dir", default=str(ROOT / "eval" / "questions"))
    parser.add_argument("--chunk-size", type=int, default=800, help="仅用于统计提示")
    args = parser.parse_args()

    if args.phase == "import":
        return phase_import(args)
    return phase_fill(args)


if __name__ == "__main__":
    raise SystemExit(main())
