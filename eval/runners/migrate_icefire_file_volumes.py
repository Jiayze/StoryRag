from __future__ import annotations

"""Repair the legacy Ice and Fire file-volume metadata without calling any API.

Run with --dry-run first.  The script aborts before writes if either the source
documents, processed chunks, or Chroma vectors are inconsistent.
"""

import argparse
import json
import shutil
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import chromadb

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing.storage import _write_global_index, sanitize_corpus_name
from retrieval.config import CHROMA_COLLECTION_NAME

CORPUS_NAME = "冰与火之歌"
FILE_ORDER = [
    "卷一 权力的游戏.txt",
    "卷二 列王的纷争.txt",
    "卷三 冰雨的风暴.txt",
    "卷四 群鸦的盛宴.txt",
    "番外1 雇佣骑士.txt",
    "番外2 效忠剑士.txt",
    "番外3 神秘骑士.txt",
]
WRONG_ROLE_INDEX_TITLES = {f"第{number}部角色总表" for number in "二三四五六七"}
BATCH_SIZE = 200


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Repair Ice and Fire file volume metadata.")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--dry-run", action="store_true", help="Validate and report without changing files.")
    parser.add_argument("--yes", action="store_true", help="Allow writes after all validation succeeds.")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False))
            handle.write("\n")
    temporary.replace(path)


def _metadata(row: dict) -> dict:
    metadata = row.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
        row["metadata"] = metadata
    return metadata


def _volume_records(documents: list[dict]) -> tuple[dict[str, dict], list[dict]]:
    by_name = {str(row.get("doc_name") or ""): row for row in documents}
    unexpected = sorted(set(by_name) - set(FILE_ORDER))
    missing = [name for name in FILE_ORDER if name not in by_name]
    if unexpected or missing or len(by_name) != len(FILE_ORDER):
        raise RuntimeError(f"Unexpected document mapping: missing={missing}, unexpected={unexpected}.")
    by_doc_id: dict[str, dict] = {}
    records: list[dict] = []
    for index, doc_name in enumerate(FILE_ORDER, start=1):
        document = by_name[doc_name]
        doc_id = str(document.get("doc_id") or "").strip()
        if not doc_id:
            raise RuntimeError(f"Document {doc_name!r} has no doc_id.")
        record = {
            "volume_id": doc_id,
            "volume_label": Path(doc_name).stem,
            "volume_index": index,
            "doc_id": doc_id,
            "doc_name": doc_name,
            "relative_path": str(document.get("relative_path") or ""),
        }
        by_doc_id[doc_id] = record
        records.append(record)
    return by_doc_id, records


def _validate_sources(root: Path) -> None:
    docs_root = root / "docs" / CORPUS_NAME
    actual = {path.name for path in docs_root.glob("*.txt") if path.is_file()}
    if actual != set(FILE_ORDER):
        raise RuntimeError(f"Source TXT mapping is incomplete: expected={FILE_ORDER}, actual={sorted(actual)}.")


def _wrong_role_ids(chunks: list[dict]) -> set[str]:
    wrong: set[str] = set()
    for row in chunks:
        metadata = _metadata(row)
        if (
            row.get("doc_name") == "番外1 雇佣骑士.txt"
            and metadata.get("is_synthetic_role_index")
            and row.get("chapter_title") in WRONG_ROLE_INDEX_TITLES
        ):
            wrong.add(str(row["chunk_id"]))
    if len(wrong) != 6:
        raise RuntimeError(f"Expected six wrong role-index chunks, found {len(wrong)}: {sorted(wrong)}")
    return wrong


def _set_volume(row: dict, record: dict) -> None:
    metadata = _metadata(row)
    metadata.update(
        {
            "volume_id": record["volume_id"],
            "volume_label": record["volume_label"],
            "volume_index": record["volume_index"],
        }
    )
    if metadata.get("is_synthetic_role_index"):
        metadata["role_index_scope"] = record["volume_label"]
        row["chapter_title"] = f"{record['volume_label']}角色总表"


def _backup(root: Path, corpus_dir: Path) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    destination = root.parent / "my_agent" / "storyrag_data_backups" / f"icefire_file_volume_migration_{stamp}"
    destination.mkdir(parents=True, exist_ok=False)
    shutil.copytree(root / "chroma_db", destination / "chroma_db")
    shutil.copytree(corpus_dir, destination / "processed" / "corpora" / corpus_dir.name)
    shutil.copy2(root / "processed" / "manifest.json", destination / "processed" / "manifest.json")
    return destination


def main() -> None:
    args = parse_args()
    root = args.project_root.resolve()
    corpus_dir = root / "processed" / "corpora" / sanitize_corpus_name(CORPUS_NAME)
    if not args.dry_run and not args.yes:
        raise SystemExit("Refusing to write without --yes. Run --dry-run first.")
    _validate_sources(root)

    documents = read_jsonl(corpus_dir / "documents.jsonl")
    chapters = read_jsonl(corpus_dir / "chapters.jsonl")
    chunks = read_jsonl(corpus_dir / "chunks.jsonl")
    relations = read_jsonl(corpus_dir / "relations.jsonl")
    records_by_doc_id, volumes = _volume_records(documents)
    wrong_ids = _wrong_role_ids(chunks)

    client = chromadb.PersistentClient(path=str(root / "chroma_db"))
    collection = client.get_collection(CHROMA_COLLECTION_NAME)
    payload = collection.get(where={"corpus_name": CORPUS_NAME}, include=["metadatas"])
    vector_ids = {str(chunk_id) for chunk_id in payload.get("ids") or []}
    processed_ids = {str(row["chunk_id"]) for row in chunks}
    if vector_ids != processed_ids:
        raise RuntimeError(f"Processed/Chroma IDs differ before migration: processed={len(processed_ids)}, vectors={len(vector_ids)}")
    metadata_by_id = {
        str(chunk_id): dict(metadata or {})
        for chunk_id, metadata in zip(payload.get("ids") or [], payload.get("metadatas") or [], strict=False)
    }
    if set(metadata_by_id) != processed_ids:
        raise RuntimeError("Chroma metadata payload is incomplete.")

    kept_chunks = [row for row in chunks if str(row["chunk_id"]) not in wrong_ids]
    if len(kept_chunks) != len(chunks) - 6:
        raise RuntimeError("Wrong role-index removal did not preserve the expected body chunk count.")
    for row in [*documents, *chapters, *kept_chunks]:
        doc_id = str(row.get("doc_id") or "")
        record = records_by_doc_id.get(doc_id)
        if record is None:
            raise RuntimeError(f"Unknown document ID in processed artifacts: {doc_id!r}")
        _set_volume(row, record)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "mode": "dry-run",
                    "icefire_vectors_before": len(vector_ids),
                    "icefire_vectors_after": len(kept_chunks),
                    "total_vectors_before": collection.count(),
                    "total_vectors_after": collection.count() - len(wrong_ids),
                    "wrong_role_index_ids": sorted(wrong_ids),
                    "volumes": volumes,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        client.close()
        return

    backup = _backup(root, corpus_dir)
    manifest_path = corpus_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["volumes"] = volumes
    manifest["chunk_count"] = len(kept_chunks)
    manifest["document_count"] = len(documents)
    manifest["chapter_count"] = len(chapters)
    manifest["relation_count"] = len(relations)
    per_doc_chunks = Counter(str(row.get("doc_id") or "") for row in kept_chunks)
    for row in manifest.get("documents", []):
        doc_id = str(row.get("doc_id") or "")
        record = records_by_doc_id[doc_id]
        row.update(
            {
                "chunk_count": per_doc_chunks[doc_id],
                "volume_id": record["volume_id"],
                "volume_label": record["volume_label"],
                "volume_index": record["volume_index"],
            }
        )

    for start in range(0, len(kept_chunks), BATCH_SIZE):
        batch = kept_chunks[start : start + BATCH_SIZE]
        ids = [str(row["chunk_id"]) for row in batch]
        metadata = []
        for row in batch:
            current = metadata_by_id[str(row["chunk_id"])]
            record = records_by_doc_id[str(row["doc_id"])]
            current.update(
                {
                    "volume_id": record["volume_id"],
                    "volume_label": record["volume_label"],
                    "volume_index": record["volume_index"],
                }
            )
            if _metadata(row).get("is_synthetic_role_index"):
                current["role_index_scope"] = record["volume_label"]
            current["chapter"] = row.get("chapter_title")
            metadata.append(current)
        collection.update(ids=ids, metadatas=metadata)
    collection.delete(ids=sorted(wrong_ids))

    write_jsonl(corpus_dir / "documents.jsonl", documents)
    write_jsonl(corpus_dir / "chapters.jsonl", chapters)
    write_jsonl(corpus_dir / "chunks.jsonl", kept_chunks)
    temporary_manifest = manifest_path.with_suffix(".json.tmp")
    temporary_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary_manifest.replace(manifest_path)
    _write_global_index(root / "processed")

    after = collection.get(where={"corpus_name": CORPUS_NAME}, include=["metadatas"])
    after_ids = {str(chunk_id) for chunk_id in after.get("ids") or []}
    expected_ids = {str(row["chunk_id"]) for row in kept_chunks}
    if after_ids != expected_ids:
        raise RuntimeError(f"Post-migration IDs differ: processed={len(expected_ids)}, vectors={len(after_ids)}")
    by_id = {str(chunk_id): dict(metadata or {}) for chunk_id, metadata in zip(after.get("ids") or [], after.get("metadatas") or [], strict=False)}
    for row in kept_chunks:
        metadata = by_id[str(row["chunk_id"])]
        expected = records_by_doc_id[str(row["doc_id"])]
        if any(metadata.get(key) != expected[key] for key in ("volume_id", "volume_label", "volume_index")):
            raise RuntimeError(f"Post-migration metadata mismatch for {row['chunk_id']}")
    if wrong_ids & after_ids:
        raise RuntimeError("Wrong role-index chunks remain after migration.")
    client.close()  # 释放 Chroma 的共享 System / 文件句柄
    print(json.dumps({"backup": str(backup), "updated": len(kept_chunks), "removed": sorted(wrong_ids)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
