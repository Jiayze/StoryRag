"""把题目里的 ``gold_chunk_id`` 从「源库」重映射到「目标库」。

为什么可以精确重映射
--------------------
每个块的 ``char_start`` / ``char_end`` 是相对**归一化正文**的坐标,而归一化只做
NFKC / 换行 / 空白折叠 —— 与 chunk size、与是否富化**都无关**。所以:

    同一份 docs/ 文本 + 不同的 CHUNK_SIZE → 块边界变了,但坐标系没变。

于是「新库里哪些块覆盖了这段 gold 区间」可以纯靠区间求交算出来,不需要重新
读语料、不需要 LLM、也不需要 gold_evidence 文本匹配。

用途
----
- **chunk size 实验**:用 500 / 800 / 1200 各建一个库,把 gold 重映射过去再对比。
- 任何重建库之后,只要语料正文没改,都能用。

用法::

    python eval/runners/relocate_gold.py \\
        --questions eval/questions/哈利波特.json \\
        --source-db chroma_db --target-db chroma_db_cs800 \\
        --out eval/questions/哈利波特.cs800.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.config import CHROMA_COLLECTION_NAME  # noqa: E402

# 贪心覆盖的阈值:选出的块累计覆盖住 gold 区间的这个比例就停。
COVERAGE_TARGET = 0.9


def load_chunk_meta(db_path: str, corpus: str) -> dict[str, dict]:
    """读某个库里指定 corpus 的全部块元数据:``{chunk_id: metadata}``。"""
    import chromadb  # noqa: PLC0415

    client = chromadb.PersistentClient(path=db_path)
    collection = client.get_collection(CHROMA_COLLECTION_NAME)
    payload = collection.get(
        where={"corpus_name": corpus},
        include=["metadatas"],
    )
    return {
        chunk_id: dict(meta or {})
        for chunk_id, meta in zip(payload.get("ids") or [], payload.get("metadatas") or [], strict=False)
    }


def gold_id_list(question: dict) -> list[str]:
    gold = question.get("gold_chunk_ids") or question.get("gold_chunk_id")
    if isinstance(gold, str):
        return [gold] if gold else []
    return [g for g in (gold or []) if g]


def to_spans(chunk_ids: list[str], source: dict[str, dict]) -> list[tuple[str, int, int]]:
    """把 gold 块转成 ``(doc_id, char_start, char_end)`` 列表;缺字段的丢弃。"""
    spans: list[tuple[str, int, int]] = []
    for chunk_id in chunk_ids:
        meta = source.get(chunk_id)
        if not meta:
            continue
        try:
            start = int(meta["char_start"])
            end = int(meta["char_end"])
        except (KeyError, TypeError, ValueError):
            continue
        spans.append((str(meta.get("doc_id") or ""), start, end))
    return spans


def merge_spans(spans: list[tuple[str, int, int]]) -> list[tuple[str, int, int]]:
    """同一 doc 内合并重叠/相邻区间,避免同一段 gold 被重复计入覆盖度。"""
    by_doc: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for doc_id, start, end in spans:
        by_doc[doc_id].append((start, end))

    merged: list[tuple[str, int, int]] = []
    for doc_id, items in by_doc.items():
        items.sort()
        current_start, current_end = items[0]
        for start, end in items[1:]:
            if start <= current_end:
                current_end = max(current_end, end)
            else:
                merged.append((doc_id, current_start, current_end))
                current_start, current_end = start, end
        merged.append((doc_id, current_start, current_end))
    return merged


def overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    return max(0, min(a_end, b_end) - max(a_start, b_start))


def relocate(
    question: dict,
    source: dict[str, dict],
    target_by_doc: dict[str, list[tuple[str, int, int]]],
) -> tuple[str | None, list[str]]:
    """返回 ``(gold_chunk_id, gold_chunk_ids)``;映射不出来时返回 ``(None, [])``。"""
    spans = merge_spans(to_spans(gold_id_list(question), source))
    if not spans:
        return None, []

    scored: list[tuple[int, str]] = []
    for doc_id, gold_start, gold_end in spans:
        for chunk_id, chunk_start, chunk_end in target_by_doc.get(doc_id, []):
            size = overlap(gold_start, gold_end, chunk_start, chunk_end)
            if size > 0:
                scored.append((size, chunk_id))
    if not scored:
        return None, []

    # 同一个块可能被多段 gold 区间各命中一次,按 chunk_id 归并取最大交集。
    best: dict[str, int] = {}
    for size, chunk_id in scored:
        if size > best.get(chunk_id, 0):
            best[chunk_id] = size
    ranked = sorted(best.items(), key=lambda row: -row[1])

    # 覆盖目标取 **gold 区间本身的长度**,而不是"所有交集之和"。
    # 块之间有 CHUNK_OVERLAP 重叠,后者会把重叠段落重复计入,于是只覆盖了
    # 半段 gold 就达到阈值、提前停止 —— 反过来也会选出多余的邻块,把
    # gold_chunk_ids 撑大、让评测口径虚高。
    gold_length = sum(end - start for _, start, end in spans)
    target_coverage = gold_length * COVERAGE_TARGET
    covered = 0
    selected: list[str] = []
    for chunk_id, size in ranked:
        if covered >= target_coverage:
            break
        selected.append(chunk_id)
        covered += size

    return ranked[0][0], selected


def main() -> int:
    parser = argparse.ArgumentParser(description="跨库重映射 gold_chunk_id")
    parser.add_argument("--questions", required=True, help="源题目 JSON")
    parser.add_argument("--source-db", required=True, help="gold 当前指向的库目录")
    parser.add_argument("--target-db", required=True, help="要映射过去的新库目录")
    parser.add_argument("--corpus", default="", help="语料名;默认取题目文件里的 corpus 字段")
    parser.add_argument("--out", required=True, help="输出题目 JSON")
    args = parser.parse_args()

    questions_path = Path(args.questions)
    if not questions_path.is_absolute():
        questions_path = ROOT / questions_path
    data = json.loads(questions_path.read_text(encoding="utf-8"))
    corpus = args.corpus or data.get("corpus") or questions_path.stem
    questions = data["questions"]

    print(f"源库   : {args.source_db}")
    print(f"目标库 : {args.target_db}")
    print(f"语料   : {corpus}")

    source = load_chunk_meta(args.source_db, corpus)
    target = load_chunk_meta(args.target_db, corpus)
    print(f"块数   : 源 {len(source):,} → 目标 {len(target):,}")

    target_by_doc: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
    for chunk_id, meta in target.items():
        try:
            start = int(meta["char_start"])
            end = int(meta["char_end"])
        except (KeyError, TypeError, ValueError):
            continue
        target_by_doc[str(meta.get("doc_id") or "")].append((chunk_id, start, end))

    mapped = 0
    multi = 0
    failed: list[str] = []
    for question in questions:
        primary, all_ids = relocate(question, source, target_by_doc)
        if primary is None:
            failed.append(question["id"])
            question["gold_chunk_id"] = None
            question["gold_chunk_ids"] = None
            continue
        question["gold_chunk_id"] = primary
        question["gold_chunk_ids"] = all_ids
        mapped += 1
        if len(all_ids) > 1:
            multi += 1

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    print()
    print("=" * 60)
    print(f"重映射成功 {mapped}/{len(questions)} 题（其中 {multi} 题 gold 跨多块）")
    if failed:
        print(f"⚠️ 失败 {len(failed)} 题：{', '.join(failed[:12])}"
              f"{' ...' if len(failed) > 12 else ''}")
    print(f"已写出：{out_path}")
    print("=" * 60)
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
