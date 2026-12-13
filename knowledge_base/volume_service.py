from __future__ import annotations

import copy
import shutil
import tempfile
from functools import wraps
from pathlib import Path

from core import get_logger
from preprocessing import (
    PreprocessingResult,
    ensure_processed_dir,
    load_corpus_result,
    persist_corpus_result,
)
from preprocessing.storage import (
    PROCESSED_DIR,
    corpus_processed_dir,
    load_aliases,
    save_aliases,
)
from retrieval import CHROMA_DB_DIR
from storage.vector_repo import ChromaRepository

from .service import (
    DOC_DIR,
    _apply_volume_plan,
    _canonical_file_volumes,
    _close_vector_db,
    _load_or_create_vector_db,
    _remove_directory_with_retry,
    _update_vector_metadata_from_result,
    _volume_metadata,
)
from .transactions import library_lock

logger = get_logger(__name__)


def _serialized_volume_edit(func):
    @wraps(func)
    def run(*args, **kwargs):
        with library_lock(PROCESSED_DIR):
            return func(*args, **kwargs)
    return run


@_serialized_volume_edit
def reorder_corpus_volumes(
    corpus_name: str,
    volume_ids: list[str],
    *,
    db_path: str = CHROMA_DB_DIR,
    vector_db=None,
) -> list[dict]:
    """Persist a user supplied file-volume order without creating embeddings."""
    result = _require_file_volume_result(corpus_name)
    current = _canonical_file_volumes(result)
    requested = [str(volume_id).strip() for volume_id in volume_ids]
    if len(requested) != len(current) or len(set(requested)) != len(requested):
        raise ValueError("The requested volume order must include every file volume exactly once.")
    by_id = {str(volume["volume_id"]): volume for volume in current}
    if set(requested) != set(by_id):
        raise ValueError("The requested volume order does not match the corpus file volumes.")

    ordered = [{**by_id[volume_id], "volume_index": index} for index, volume_id in enumerate(requested, start=1)]
    _mutate_corpus_volumes(
        corpus_name,
        result,
        ordered_volumes=ordered,
        deleted_volume_ids=set(),
        db_path=db_path,
        vector_db=vector_db,
    )
    return ordered


@_serialized_volume_edit
def delete_corpus_volumes(
    corpus_name: str,
    volume_ids: list[str],
    *,
    db_path: str = CHROMA_DB_DIR,
    vector_db=None,
) -> dict[str, object]:
    """Delete complete file volumes atomically, including artifacts and existing vectors."""
    result = _require_file_volume_result(corpus_name)
    current = _canonical_file_volumes(result)
    requested = {str(volume_id).strip() for volume_id in volume_ids if str(volume_id).strip()}
    by_id = {str(volume["volume_id"]): volume for volume in current}
    if not requested:
        raise ValueError("Select at least one file volume to delete.")
    if not requested.issubset(by_id):
        raise ValueError("One or more selected items are not deletable file volumes.")

    remaining = [volume for volume in current if str(volume["volume_id"]) not in requested]
    ordered = [{**volume, "volume_index": index} for index, volume in enumerate(remaining, start=1)]
    deleted = [by_id[volume_id] for volume_id in volume_ids if volume_id in by_id]
    _mutate_corpus_volumes(
        corpus_name,
        result,
        ordered_volumes=ordered,
        deleted_volume_ids=requested,
        db_path=db_path,
        vector_db=vector_db,
    )
    return {
        "deleted_volumes": deleted,
        "remaining_volumes": ordered,
        "deleted_count": len(deleted),
    }


def _require_file_volume_result(corpus_name: str) -> PreprocessingResult:
    result = load_corpus_result(corpus_name, PROCESSED_DIR)
    if result is None:
        raise ValueError(f"Processed corpus '{corpus_name}' does not exist.")
    if not _canonical_file_volumes(result):
        raise ValueError(f"Corpus '{corpus_name}' has no managed file volumes.")
    return result


def _mutate_corpus_volumes(
    corpus_name: str,
    original: PreprocessingResult,
    *,
    ordered_volumes: list[dict],
    deleted_volume_ids: set[str],
    db_path: str,
    vector_db,
) -> None:
    before = copy.deepcopy(original)
    deleted_doc_ids = {
        str(volume["doc_id"])
        for volume in _canonical_file_volumes(before)
        if str(volume["volume_id"]) in deleted_volume_ids
    }
    after = _remove_volume_documents(copy.deepcopy(before), deleted_doc_ids, deleted_volume_ids)
    _apply_volume_plan(after, ordered_volumes)
    _apply_role_volume_order(after, ordered_volumes)
    _verify_volume_mutation_sources(corpus_name, before, deleted_doc_ids)

    owns_db = vector_db is None
    db = vector_db or _load_or_create_vector_db(Path(db_path))
    transaction_dir = None
    keep_backup = False
    try:
        aliases_before = copy.deepcopy(load_aliases(PROCESSED_DIR))
        payload_before = _snapshot_corpus_vectors(db, corpus_name)
        before_ids = {chunk.chunk_id for chunk in before.chunks}
        vector_ids = set(payload_before["ids"])
        if before_ids != vector_ids:
            raise RuntimeError(
                f"Cannot change volumes because processed/Chroma IDs differ: "
                f"processed={len(before_ids)}, vectors={len(vector_ids)}."
            )

        root = ensure_processed_dir(PROCESSED_DIR) / ".volume_transactions"
        root.mkdir(parents=True, exist_ok=True)
        transaction_dir = Path(tempfile.mkdtemp(prefix=f"{corpus_name}_", dir=root))
        _backup_volume_transaction_sources(corpus_name, transaction_dir)

        deleted_chunk_ids = sorted(before_ids - {chunk.chunk_id for chunk in after.chunks})
        try:
            _update_vector_metadata_from_result(db, after)
            if deleted_chunk_ids:
                db.delete(ids=deleted_chunk_ids)
            persist_corpus_result(corpus_name, after, output_dir=PROCESSED_DIR)
            _remove_explicit_document_aliases(corpus_name, deleted_doc_ids, aliases_before)
            _delete_source_documents(corpus_name, before, deleted_doc_ids)
        except BaseException:
            keep_backup = True
            logger.exception("Volume mutation failed for '%s'; restoring from %s.", corpus_name, transaction_dir)
            _restore_corpus_vectors(db, corpus_name, payload_before)
            persist_corpus_result(corpus_name, before, output_dir=PROCESSED_DIR)
            save_aliases(aliases_before, PROCESSED_DIR)
            _restore_volume_transaction_sources(corpus_name, transaction_dir)
            keep_backup = False
            raise
    finally:
        if owns_db:
            _close_vector_db(db)
        if transaction_dir is not None and not keep_backup:
            try:
                _remove_directory_with_retry(transaction_dir)
            except OSError:
                logger.warning("Could not remove volume transaction backup %s.", transaction_dir, exc_info=True)


def _remove_volume_documents(
    result: PreprocessingResult,
    deleted_doc_ids: set[str],
    deleted_volume_ids: set[str],
) -> PreprocessingResult:
    result.documents = [item for item in result.documents if item.doc_id not in deleted_doc_ids]
    result.chapters = [item for item in result.chapters if item.doc_id not in deleted_doc_ids]
    result.relations = [item for item in result.relations if item.doc_id not in deleted_doc_ids]
    deleted_chunk_ids = {
        item.chunk_id
        for item in result.chunks
        if item.doc_id in deleted_doc_ids
        or str(item.metadata.get("volume_id") or "") in deleted_volume_ids
    }
    result.chunks = [
        item
        for item in result.chunks
        if item.doc_id not in deleted_doc_ids
        and str(item.metadata.get("volume_id") or "") not in deleted_volume_ids
        and not (
            item.metadata.get("is_synthetic_role_index")
            and (
                (deleted_doc_ids and item.metadata.get("role_index_scope") == "全文")
                or deleted_chunk_ids.intersection(str(chunk_id) for chunk_id in item.metadata.get("source_chunk_ids", []) or [])
            )
        )
    ]
    result.volumes = [
        dict(volume)
        for volume in result.volumes
        if str(volume.get("volume_id") or "") not in deleted_volume_ids
    ]
    return result


def _apply_role_volume_order(result: PreprocessingResult, volumes: list[dict]) -> None:
    by_id = {str(volume["volume_id"]): volume for volume in volumes}
    for chunk in result.chunks:
        if not chunk.metadata.get("is_synthetic_role_index"):
            continue
        volume = by_id.get(str(chunk.metadata.get("volume_id") or ""))
        if volume:
            chunk.metadata.update(_volume_metadata(volume))


def _snapshot_corpus_vectors(vector_db, corpus_name: str) -> dict[str, list]:
    payload = ChromaRepository(vector_db).get(
        where={"corpus_name": corpus_name},
        include=["documents", "metadatas", "embeddings"],
    )
    embeddings = payload.get("embeddings", []) if isinstance(payload, dict) else []
    if hasattr(embeddings, "tolist"):
        embeddings = embeddings.tolist()
    return {
        "ids": list(payload.get("ids", []) if isinstance(payload, dict) else []),
        "documents": list(payload.get("documents", []) if isinstance(payload, dict) else []),
        "metadatas": [dict(item or {}) for item in (payload.get("metadatas", []) if isinstance(payload, dict) else [])],
        "embeddings": list(embeddings or []),
    }


def _restore_corpus_vectors(vector_db, corpus_name: str, payload: dict[str, list]) -> None:
    existing = ChromaRepository(vector_db).get(where={"corpus_name": corpus_name}, include=[])
    ids = list(existing.get("ids", []) if isinstance(existing, dict) else [])
    if ids:
        vector_db.delete(ids=ids)
    if payload["ids"]:
        ChromaRepository(vector_db).upsert(
            ids=payload["ids"],
            documents=payload["documents"],
            metadatas=payload["metadatas"],
            embeddings=payload["embeddings"],
        )


def _backup_volume_transaction_sources(corpus_name: str, transaction_dir: Path) -> None:
    source_processed = corpus_processed_dir(corpus_name, PROCESSED_DIR)
    if source_processed.exists():
        shutil.copytree(source_processed, transaction_dir / "processed")
    source_docs = DOC_DIR / corpus_name
    if source_docs.exists():
        shutil.copytree(source_docs, transaction_dir / "docs")


def _restore_volume_transaction_sources(corpus_name: str, transaction_dir: Path) -> None:
    backup_processed = transaction_dir / "processed"
    current_processed = corpus_processed_dir(corpus_name, PROCESSED_DIR)
    if backup_processed.exists():
        if current_processed.exists():
            shutil.rmtree(current_processed)
        shutil.copytree(backup_processed, current_processed)
    backup_docs = transaction_dir / "docs"
    current_docs = DOC_DIR / corpus_name
    if backup_docs.exists():
        if current_docs.exists():
            shutil.rmtree(current_docs)
        shutil.copytree(backup_docs, current_docs)


def _delete_source_documents(corpus_name: str, result: PreprocessingResult, deleted_doc_ids: set[str]) -> None:
    for document in result.documents:
        if document.doc_id not in deleted_doc_ids:
            continue
        candidate = DOC_DIR / Path(document.relative_path)
        corpus_root = (DOC_DIR / corpus_name).resolve()
        try:
            candidate.resolve().relative_to(corpus_root)
        except ValueError as exc:
            raise RuntimeError(f"Refusing to delete a source outside corpus '{corpus_name}'.") from exc
        if candidate.exists():
            candidate.unlink()


def _verify_volume_mutation_sources(corpus_name: str, result: PreprocessingResult, deleted_doc_ids: set[str]) -> None:
    corpus_root = (DOC_DIR / corpus_name).resolve()
    for document in result.documents:
        if document.doc_id not in deleted_doc_ids:
            continue
        candidate = DOC_DIR / Path(document.relative_path)
        try:
            candidate.resolve().relative_to(corpus_root)
        except ValueError as exc:
            raise RuntimeError(f"Refusing to delete a source outside corpus '{corpus_name}'.") from exc
        if not candidate.is_file():
            raise RuntimeError(f"Cannot delete volume because its source document is missing: {candidate}")


def _remove_explicit_document_aliases(
    corpus_name: str,
    deleted_doc_ids: set[str],
    aliases_before: dict,
) -> None:
    aliases = copy.deepcopy(aliases_before)
    kept: list[dict] = []
    for item in aliases.get(corpus_name, []) or []:
        if not isinstance(item, dict):
            kept.append(item)
            continue
        owner = str(item.get("doc_id") or "").strip()
        if owner and owner in deleted_doc_ids:
            continue
        kept.append(item)
    aliases[corpus_name] = kept
    save_aliases(aliases, PROCESSED_DIR)


def reorder_file_volumes(corpus_name: str, volume_ids: list[str]) -> list[dict]:
    return reorder_corpus_volumes(corpus_name, volume_ids)


def delete_file_volumes(corpus_name: str, volume_ids: list[str]) -> dict[str, object]:
    return delete_corpus_volumes(corpus_name, volume_ids)
