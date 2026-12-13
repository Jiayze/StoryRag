from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from core.config import PROCESSED_DIR
from storage.artifact_store import (
    ALIASES_FILENAME,
    CORPORA_DIRNAME as CORPORA_DIRNAME,
    ArtifactStore,
    sanitize_corpus_name as sanitize_corpus_name,
    summarize_volumes,
)

from .schema import ChapterArtifact, ChunkArtifact, PreprocessingResult, RelationArtifact, SourceDocumentArtifact


def ensure_processed_dir(directory: Path = PROCESSED_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def corpus_processed_dir(corpus_name: str, output_dir: Path = PROCESSED_DIR) -> Path:
    safe_name = sanitize_corpus_name(corpus_name)
    return ensure_processed_dir(output_dir) / CORPORA_DIRNAME / safe_name


def persist_preprocessing_result(
    result: PreprocessingResult,
    output_dir: Path = PROCESSED_DIR,
) -> Path:
    output_dir = ensure_processed_dir(output_dir)
    corpora_root = output_dir / CORPORA_DIRNAME
    corpora_root.mkdir(parents=True, exist_ok=True)

    if result.documents:
        by_corpus = _split_result_by_corpus(result)
        for corpus_name, corpus_result in by_corpus.items():
            corpus_dir = corpus_processed_dir(corpus_name, output_dir)
            _persist_single_result(corpus_result, corpus_dir)

    _write_global_index(output_dir)
    return output_dir


def load_manifest(output_dir: Path = PROCESSED_DIR, corpus_name: str | None = None) -> dict:
    if corpus_name:
        manifest_path = corpus_processed_dir(corpus_name, output_dir) / "manifest.json"
    else:
        manifest_path = ensure_processed_dir(output_dir) / "manifest.json"
    if not manifest_path.exists():
        return {}
    return ArtifactStore.read_json(manifest_path)


def load_corpus_result(corpus_name: str, output_dir: Path = PROCESSED_DIR) -> PreprocessingResult | None:
    corpus_dir = corpus_processed_dir(corpus_name, output_dir)
    if not corpus_dir.exists():
        return None
    manifest = load_manifest(output_dir, corpus_name)
    documents = [SourceDocumentArtifact(**row) for row in ArtifactStore.iter_jsonl(corpus_dir / "documents.jsonl")]
    # Older exports only record the version at corpus level. Keep its provenance
    # even when these documents are later merged with a newly processed volume.
    for doc in documents:
        doc.metadata.setdefault("pipeline_version", str(manifest.get("pipeline_version") or "unknown"))
    return PreprocessingResult(
        pipeline_version=str(manifest.get("pipeline_version", "unknown")),
        generated_at=str(manifest.get("generated_at", "")),
        documents=documents,
        chapters=[ChapterArtifact(**row) for row in ArtifactStore.iter_jsonl(corpus_dir / "chapters.jsonl")],
        chunks=[ChunkArtifact(**row) for row in ArtifactStore.iter_jsonl(corpus_dir / "chunks.jsonl")],
        relations=[RelationArtifact(**row) for row in ArtifactStore.iter_jsonl(corpus_dir / "relations.jsonl")],
        volumes=_normalize_volume_records(manifest.get("volumes"), documents),
    )


def persist_corpus_result(
    corpus_name: str,
    result: PreprocessingResult,
    output_dir: Path = PROCESSED_DIR,
) -> Path:
    corpus_dir = corpus_processed_dir(corpus_name, output_dir)
    _persist_single_result(result, corpus_dir)
    _write_global_index(ensure_processed_dir(output_dir))
    return corpus_dir


def list_corpora(output_dir: Path = PROCESSED_DIR) -> list[dict]:
    manifest = load_manifest(output_dir)
    corpora = manifest.get("corpora", [])
    if isinstance(corpora, list):
        return corpora
    return []


def load_aliases(output_dir: Path = PROCESSED_DIR) -> dict[str, list[dict]]:
    aliases_path = ensure_processed_dir(output_dir) / ALIASES_FILENAME
    if not aliases_path.exists():
        return {}
    payload = json.loads(aliases_path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def save_aliases(payload: dict[str, list[dict]], output_dir: Path = PROCESSED_DIR) -> Path:
    aliases_path = ensure_processed_dir(output_dir) / ALIASES_FILENAME
    ArtifactStore.write_json(aliases_path, payload)
    return aliases_path


def _persist_single_result(result: PreprocessingResult, corpus_dir: Path) -> None:
    store = ArtifactStore(corpus_dir.parents[1])
    with store.stage_corpus(corpus_dir) as temp_dir:
        manifest = result.build_manifest()
        catalog = summarize_volumes(({"metadata": item.metadata} for item in result.chunks), result.volumes)
        if result.volumes:
            manifest["volumes"] = catalog
        manifest["volume_catalog"] = catalog
        store.write_json(temp_dir / "manifest.json", manifest)
        store.write_jsonl(temp_dir / "documents.jsonl", (item.to_dict() for item in result.documents))
        store.write_jsonl(temp_dir / "chapters.jsonl", (item.to_dict() for item in result.chapters))
        store.write_jsonl(temp_dir / "chunks.jsonl", (item.to_dict() for item in result.chunks))
        store.write_jsonl(temp_dir / "relations.jsonl", (item.to_dict() for item in result.relations))

def _write_global_index(output_dir: Path) -> None:
    corpora_root = ensure_processed_dir(output_dir) / CORPORA_DIRNAME
    corpora: list[dict] = []
    total_documents = 0
    total_chapters = 0
    total_chunks = 0
    total_relations = 0
    versions: set[str] = set()
    generated_at = ""

    if corpora_root.exists():
        for corpus_dir in sorted(path for path in corpora_root.iterdir() if path.is_dir()):
            manifest_path = corpus_dir / "manifest.json"
            if not manifest_path.exists():
                continue
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            corpus_record = {
                "corpus_name": _read_corpus_name(payload, corpus_dir.name),
                "storage_name": corpus_dir.name,
                "pipeline_version": str(payload.get("pipeline_version") or "unknown"),
                "preprocessing_profiles": payload.get("preprocessing_profiles", []),
                "document_count": int(payload.get("document_count", 0) or 0),
                "chapter_count": int(payload.get("chapter_count", 0) or 0),
                "chunk_count": int(payload.get("chunk_count", 0) or 0),
                "relation_count": int(payload.get("relation_count", 0) or 0),
                "documents": payload.get("documents", []),
                "volumes": payload.get("volumes", []),
            }
            corpora.append(corpus_record)
            total_documents += corpus_record["document_count"]
            total_chapters += corpus_record["chapter_count"]
            total_chunks += corpus_record["chunk_count"]
            total_relations += corpus_record["relation_count"]
            versions.add(corpus_record["pipeline_version"])
            generated_at = max(generated_at, str(payload.get("generated_at", "")))

    global_manifest = {
        "pipeline_version": "mixed" if len(versions) > 1 else next(iter(versions), "unknown"),
        "generated_at": generated_at,
        "document_count": total_documents,
        "chapter_count": total_chapters,
        "chunk_count": total_chunks,
        "relation_count": total_relations,
        "corpora": corpora,
    }
    ArtifactStore.write_json(output_dir / "manifest.json", global_manifest)


def _split_result_by_corpus(result: PreprocessingResult) -> dict[str, PreprocessingResult]:
    chapters_by_doc: dict[str, list] = defaultdict(list)
    chunks_by_corpus: dict[str, list[ChunkArtifact]] = defaultdict(list)
    relations_by_doc: dict[str, list] = defaultdict(list)
    corpus_by_doc = {document.doc_id: document.corpus_name for document in result.documents}

    for chapter in result.chapters:
        chapters_by_doc[chapter.doc_id].append(chapter)
    for chunk in result.chunks:
        corpus = corpus_by_doc.get(chunk.doc_id)
        if corpus is None and chunk.metadata.get("is_synthetic_role_index"):
            corpus = chunk.corpus_name
        if corpus is not None:
            chunks_by_corpus[corpus].append(chunk)
    for relation in result.relations:
        relations_by_doc[relation.doc_id].append(relation)

    grouped: dict[str, PreprocessingResult] = {}
    docs_by_corpus: dict[str, list] = defaultdict(list)
    for document in result.documents:
        docs_by_corpus[document.corpus_name].append(document)

    for corpus_name, documents in docs_by_corpus.items():
        doc_ids = {item.doc_id for item in documents}
        grouped[corpus_name] = PreprocessingResult(
            pipeline_version=result.pipeline_version,
            generated_at=result.generated_at,
            documents=documents,
            chapters=[chapter for doc_id in doc_ids for chapter in chapters_by_doc.get(doc_id, [])],
            chunks=chunks_by_corpus[corpus_name],
            relations=[relation for doc_id in doc_ids for relation in relations_by_doc.get(doc_id, [])],
            volumes=[
                dict(volume)
                for volume in result.volumes
                if str(volume.get("doc_id") or "") in doc_ids
            ],
        )
    return grouped


def _read_corpus_name(manifest: dict, default_name: str) -> str:
    documents = manifest.get("documents", [])
    if isinstance(documents, list):
        for item in documents:
            if isinstance(item, dict) and item.get("corpus_name"):
                return str(item["corpus_name"])
    return default_name


def volume_records_from_documents(documents: list[SourceDocumentArtifact]) -> list[dict]:
    """Build the canonical, user-orderable file-volume list for one corpus."""
    records: list[dict] = []
    for document in documents:
        metadata = document.metadata if isinstance(document.metadata, dict) else {}
        volume_id = str(metadata.get("volume_id") or "").strip()
        label = str(metadata.get("volume_label") or "").strip()
        try:
            index = int(metadata.get("volume_index"))
        except (TypeError, ValueError):
            continue
        if not volume_id or not label or index < 1:
            continue
        records.append(
            {
                "volume_id": volume_id,
                "volume_label": label,
                "volume_index": index,
                "doc_id": document.doc_id,
                "doc_name": document.doc_name,
                "relative_path": document.relative_path,
            }
        )
    return sorted(records, key=lambda item: (int(item["volume_index"]), str(item["volume_id"])))


def _normalize_volume_records(raw_volumes, documents: list[SourceDocumentArtifact]) -> list[dict]:
    if isinstance(raw_volumes, list):
        records = [dict(item) for item in raw_volumes if isinstance(item, dict)]
        if records:
            return sorted(records, key=lambda item: int(item.get("volume_index", 0) or 0))
    return volume_records_from_documents(documents)
