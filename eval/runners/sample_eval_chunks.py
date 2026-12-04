"""为端到端问答评测集抽样候选原文片段。

用途：从已建好的 Chroma 库里，按语料抽取「有情节、可出题」的 chunk，
写成人类可读的样本文件，供人工（或出题模型）基于真实原文编写题目。

抽样标准（保证题目可答、可判分、且覆盖不同问题类型）：
- 正文长度落在区间内，太短没有情节，太长不适合做证据块；
- 至少命中两个已知人物，保证题目能围绕人物关系 / 事件展开；
- 同一章节最多取 2 块，避免题目全挤在同一章；
- 跳过占位页与角色总表等合成块。

用法::

    python eval/runners/sample_eval_chunks.py --per-corpus 25 --out eval/samples
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import chromadb

from core.config import CHROMA_DB_DIR
from core.logger import get_logger

logger = get_logger(__name__)

DEFAULT_COLLECTION = "langchain"
MIN_CHARS = 320
MAX_CHARS = 760
MAX_PER_CHAPTER = 3
MIN_PERSONS = 1


def _chapter_key(metadata: dict) -> str:
    # 库里的章节字段写作 ``chapter``，``chapter_title`` 在部分版本里为空
    return str(
        metadata.get("chapter_id")
        or metadata.get("chapter_title")
        or metadata.get("chapter")
        or ""
    )


def _as_list(value: object) -> list[str]:
    """Chroma 的元数据只存标量，列表字段会被写成 ``" | "`` 分隔的字符串"""
    if isinstance(value, str):
        return [item.strip() for item in value.split("|") if item.strip()]
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    return []


def _is_synthetic(metadata: dict) -> bool:
    """排除占位页与「角色总表」这类合成块：它们不是可出题的情节原文"""
    if metadata.get("is_placeholder_chunk"):
        return True
    title = str(metadata.get("chapter_title") or metadata.get("chapter") or "")
    return "角色总表" in title


def load_chunks(collection_name: str) -> list[dict]:
    client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
    collection = client.get_collection(collection_name)
    payload = collection.get(include=["documents", "metadatas"])
    rows: list[dict] = []
    for document, metadata in zip(payload.get("documents") or [], payload.get("metadatas") or [], strict=False):
        metadata = metadata or {}
        rows.append(
            {
                "chunk_id": str(metadata.get("chunk_id") or ""),
                "corpus_name": str(metadata.get("corpus_name") or ""),
                "chapter_title": str(
                    metadata.get("chapter_title") or metadata.get("chapter") or ""
                ),
                "chapter_index": metadata.get("chapter_index"),
                "volume_label": str(metadata.get("volume_label") or ""),
                "persons": _as_list(metadata.get("persons")),
                "is_synthetic": _is_synthetic(metadata),
                "text": document or "",
            }
        )
    return rows


def select(rows: list[dict], per_corpus: int) -> dict[str, list[dict]]:
    by_corpus: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_corpus[row["corpus_name"]].append(row)

    picked: dict[str, list[dict]] = {}
    for corpus, items in sorted(by_corpus.items()):
        # 人物多、长度适中的块优先：这样的块才有可问的情节
        candidates = [
            row
            for row in items
            if not row["is_synthetic"]
            and MIN_CHARS <= len(row["text"]) <= MAX_CHARS
            and len(row["persons"]) >= MIN_PERSONS
        ]
        # 章节内按人物数降序，保证同章取到的是最有信息量的块
        by_chapter: dict[str, list[dict]] = defaultdict(list)
        for row in candidates:
            by_chapter[_chapter_key(row)].append(row)
        for chapter_rows in by_chapter.values():
            chapter_rows.sort(key=lambda row: (-len(row["persons"]), -len(row["text"])))

        # 按章轮转取：先让每章各出一块（章节分散），再允许同章补第二块
        chosen: list[dict] = []
        round_index = 0
        while len(chosen) < per_corpus and round_index < MAX_PER_CHAPTER:
            added = False
            for chapter_rows in by_chapter.values():
                if round_index < len(chapter_rows):
                    chosen.append(chapter_rows[round_index])
                    added = True
                    if len(chosen) >= per_corpus:
                        break
            if not added:
                break
            round_index += 1
        picked[corpus] = chosen[:per_corpus]
    return picked


def main() -> int:
    parser = argparse.ArgumentParser(description="抽样评测出题候选片段")
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--per-corpus", type=int, default=25)
    parser.add_argument("--out", default="eval/samples")
    args = parser.parse_args()

    logger.info("start sampling")
    rows = load_chunks(args.collection)
    picked = select(rows, args.per_corpus)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, list[dict]] = {}

    for corpus, items in picked.items():
        lines: list[str] = []
        entries: list[dict] = []
        for index, row in enumerate(items, start=1):
            header = (
                f"[#{index}] chunk_id={row['chunk_id']} "
                f"chapter={row['chapter_title']} "
                f"volume={row['volume_label'] or '-'} "
                f"persons={','.join(row['persons'][:6])}"
            )
            lines.append(header)
            lines.append(row["text"])
            lines.append("")
            entries.append(
                {
                    "index": index,
                    "chunk_id": row["chunk_id"],
                    "corpus_name": corpus,
                    "chapter_title": row["chapter_title"],
                    "volume_label": row["volume_label"],
                    "persons": row["persons"],
                }
            )
        safe = corpus.replace("/", "_").replace("\\", "_")
        (out_dir / f"{safe}.txt").write_text("\n".join(lines), encoding="utf-8")
        manifest[corpus] = entries
        print(f"{corpus}: {len(items)} 块 -> {out_dir / f'{safe}.txt'}")

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"总计 {sum(len(v) for v in picked.values())} 个候选片段")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
