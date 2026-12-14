"""Verify the searchable set and infer chapter order only when file identities are unambiguous."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from retrieval import CHROMA_COLLECTION_NAME
from storage.artifact_store import CORPORA_DIRNAME, ArtifactStore, sanitize_corpus_name
from storage.vector_repo import ChromaRepository


def _reading_order(documents: list[dict], volumes: dict[str, set], limits: dict[str, int]) -> list[dict]:
    order = []
    if not documents or len(volumes) != len(documents):
        return []
    for doc in documents:
        key = doc["doc_id"]
        chapters = int(doc.get("chapter_count") or 0)
        if key not in limits or not 0 <= limits[key] < chapters:
            return []
        if len(documents) == 1:
            # Legacy single-file stories may have partial, heuristic volume labels. Use document ID.
            index = doc.get("volume_index") or 1
        else:
            numbers = volumes.get(key, set())
            if len(numbers) != 1:
                return []
            index = next(iter(numbers))
            if doc.get("volume_index") not in (None, index):
                return []
        if type(index) is not int or index < 1:
            return []
        order.append(
            {
                "doc_id": key,
                "index": index,
                "chapters": chapters,
                "label": doc.get("volume_label") or Path(doc["doc_name"]).stem,
            }
        )
    if len({row["index"] for row in order}) != len(documents):
        return []
    return sorted(order, key=lambda row: row["index"])


def inspect_book(processed: Path, item: dict, vector_ids: set[str]) -> list[dict] | None:
    """None means unavailable, [] means searchable without a reliable reading order."""
    name = item["corpus_name"]
    if not vector_ids or len(vector_ids) != item.get("chunk_count"):
        return None
    folder = processed / CORPORA_DIRNAME / sanitize_corpus_name(name)
    volumes = defaultdict(set)
    last = {}
    chunks = set()
    chapter_metadata_valid = True
    try:
        manifest = ArtifactStore.read_json(folder / "manifest.json")
        documents = manifest["documents"]
        if (
            len(documents) != item["document_count"]
            or manifest["chunk_count"] != len(vector_ids)
            or any(doc["corpus_name"] != name for doc in documents)
        ):
            return None
        for row in ArtifactStore.iter_jsonl(folder / "chunks.jsonl"):
            if row["corpus_name"] != name or row["chunk_id"] in chunks:
                return None
            chunks.add(row["chunk_id"])
            meta = row.get("metadata") or {}
            if meta.get("is_synthetic_role_index"):
                continue
            chapter = row.get("chapter_index")
            if type(chapter) is not int or chapter < 0:
                chapter_metadata_valid = False
                continue
            doc_id = row["doc_id"]
            volumes[doc_id].add(meta.get("volume_index"))
            last[doc_id] = max(last.get(doc_id, -1), chapter)
        if chunks != vector_ids:
            return None
        return _reading_order(documents, volumes, last) if chapter_metadata_valid else []
    except (KeyError, ValueError, OSError, TypeError, AttributeError):
        return None


def inspect_books(processed: Path, database: Path, corpora: list[dict]) -> dict[str, list[dict]]:
    books = [
        item for item in corpora if item.get("document_count") and item.get("chunk_count") and item.get("corpus_name")
    ]
    ids = ChromaRepository.corpus_id_sets(database, CHROMA_COLLECTION_NAME, [item["corpus_name"] for item in books])
    result = {}
    for item in books:
        name = item["corpus_name"]
        order = inspect_book(processed, item, ids.get(name, set()))
        if order is not None:
            result[name] = order
    return result
