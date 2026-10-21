from __future__ import annotations

import json
import os
import shutil
import time
import copy
import tempfile
from pathlib import Path
from threading import Event
from typing import Any, Callable

from langchain_chroma import Chroma
from langchain_core.documents import Document

from env_loader import load_project_env
from core import get_logger, raise_if_cancelled
from core.config import DOC_DIR
from preprocessing import (
    ChunkArtifact,
    PreprocessingResult,
    chunk_to_payload,
    ensure_processed_dir,
    load_corpus_result,
    persist_corpus_result,
    persist_preprocessing_result,
    preprocess_files,
)
from preprocessing.storage import PROCESSED_DIR
from preprocessing.storage import corpus_processed_dir, load_aliases, save_aliases, volume_records_from_documents
from retrieval import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DB_DIR,
    COLLECTION_CONFIGURATION,
    close_vector_db,
    get_embedding_model,
    load_vector_db,
)
from retrieval.config import embedding_collection_metadata, embedding_mode
from retrieval.vectorstore import validate_embedding_configuration


load_project_env()


logger = get_logger(__name__)


VOLUME_METADATA_KEYS = ("volume_id", "volume_label", "volume_index")


def ensure_doc_dir(directory: Path = DOC_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def ensure_corpus_dir(corpus_name: str, directory: Path = DOC_DIR) -> Path:
    corpus_dir = ensure_doc_dir(directory) / corpus_name
    corpus_dir.mkdir(parents=True, exist_ok=True)
    return corpus_dir


def get_all_txt_files(directory: Path = DOC_DIR) -> list[Path]:
    ensure_doc_dir(directory)
    return sorted(path for path in directory.rglob("*.txt") if path.is_file())


def get_corpus_txt_files(corpus_name: str, directory: Path = DOC_DIR) -> list[Path]:
    corpus_dir = ensure_corpus_dir(corpus_name, directory)
    return sorted(path for path in corpus_dir.rglob("*.txt") if path.is_file())


def list_available_corpora() -> list[str]:
    names = []
    doc_dir = ensure_doc_dir(DOC_DIR)
    for entry in sorted(doc_dir.iterdir()):
        if entry.is_dir():
            names.append(entry.name)
    return names


def build_vector_db_from_files(
    file_paths: list[Path],
    db_path: str = CHROMA_DB_DIR,
    *,
    use_llm_enrichment: bool | None = None,
    llm_model: str | None = None,
    incremental: bool = False,
    progress_callback: Callable[[int, str], None] | None = None,
    cancel_event: Event | None = None,
) -> tuple[Chroma, list[Document]]:
    if not file_paths:
        raise ValueError("No .txt files were provided for indexing.")

    doc_dir = ensure_doc_dir(DOC_DIR)
    normalized_paths = [Path(path).resolve() for path in file_paths]
    _emit_progress(progress_callback, 5, "已准备待处理文件")
    result = preprocess_files(
        normalized_paths,
        base_dir=doc_dir,
        use_llm_enrichment=use_llm_enrichment,
        llm_model=llm_model,
        progress_callback=progress_callback,
        progress_start=5,
        progress_end=82,
        cancel_event=cancel_event,
    )
    if not result.chunks:
        raise ValueError("No valid text chunks were generated from the provided files.")

    ensure_processed_dir(PROCESSED_DIR)
    _emit_progress(progress_callback, 84, "正在保存预处理结果")
    persist_preprocessing_result(result, output_dir=PROCESSED_DIR)

    documents = [artifact_to_document(chunk) for chunk in result.chunks]
    _emit_progress(progress_callback, 88, f"正在写入向量库：{len(documents)} 个 chunks")
    if incremental:
        vector_db = upsert_documents(documents, db_path=db_path, cancel_event=cancel_event, preprocessing_result=result)
    else:
        vector_db = rebuild_vector_db(documents, db_path=db_path, cancel_event=cancel_event, preprocessing_result=result)
    _emit_progress(progress_callback, 100, "向量库构建完成")
    return vector_db, documents


def build_corpus_vector_db(
    corpus_name: str,
    *,
    file_paths: list[Path] | None = None,
    use_llm_enrichment: bool | None = None,
    llm_model: str | None = None,
    db_path: str = CHROMA_DB_DIR,
    progress_callback: Callable[[int, str], None] | None = None,
    cancel_event: Event | None = None,
) -> tuple[Chroma, list[Document]]:
    target_files = file_paths or get_corpus_txt_files(corpus_name, DOC_DIR)
    if not target_files:
        raise ValueError(f"No .txt files found for corpus '{corpus_name}'.")

    doc_dir = ensure_doc_dir(DOC_DIR)
    normalized_paths = [Path(path).resolve() for path in target_files]
    existing_volume_state = load_corpus_result(corpus_name, PROCESSED_DIR)
    if existing_volume_state is not None:
        _normalize_existing_file_volumes(existing_volume_state)
    _emit_progress(progress_callback, 5, f"已准备知识库“{corpus_name}”的 {len(normalized_paths)} 个文件")
    result = preprocess_files(
        normalized_paths,
        base_dir=doc_dir,
        volume_metadata_by_relative_path=_full_rebuild_volume_plan(existing_volume_state, normalized_paths, doc_dir),
        use_llm_enrichment=use_llm_enrichment,
        llm_model=llm_model,
        progress_callback=progress_callback,
        progress_start=5,
        progress_end=82,
        cancel_event=cancel_event,
    )
    if not result.chunks:
        raise ValueError("No valid text chunks were generated from the provided files.")

    documents = [artifact_to_document(chunk) for chunk in result.chunks]
    _emit_progress(progress_callback, 84, "正在加载向量库")
    raise_if_cancelled(cancel_event)
    vector_db = _load_or_create_vector_db(Path(db_path), cancel_event=cancel_event)
    try:
        existing_ids = set(_existing_corpus_document_ids(vector_db, corpus_name))
        new_ids = {str(document.id or document.metadata.get("chunk_id")) for document in documents}
        _emit_progress(progress_callback, 88, f"正在写入向量库：{len(documents)} 个 chunks")
        raise_if_cancelled(cancel_event)
        _add_documents(vector_db, documents, preprocessing_result=result)
        stale_ids = sorted(existing_ids - new_ids)
        if stale_ids:
            _emit_progress(progress_callback, 94, f"正在清理旧 chunks：{len(stale_ids)} 条")
            logger.info("Removing %d stale chunks for corpus '%s'.", len(stale_ids), corpus_name)
            vector_db.delete(ids=stale_ids)
        ensure_processed_dir(PROCESSED_DIR)
        _emit_progress(progress_callback, 97, "正在保存预处理结果")
        persist_preprocessing_result(result, output_dir=PROCESSED_DIR)
        _emit_progress(progress_callback, 100, "向量库构建完成")
    except BaseException:
        # 取消/异常时把已经打开的客户端关掉,否则句柄一直留到进程退出
        _close_vector_db(vector_db)
        raise
    return vector_db, documents


def update_corpus_vector_db_incremental(
    corpus_name: str,
    *,
    file_paths: list[Path],
    use_llm_enrichment: bool | None = None,
    llm_model: str | None = None,
    db_path: str = CHROMA_DB_DIR,
    progress_callback: Callable[[int, str], None] | None = None,
    cancel_event: Event | None = None,
) -> tuple[Chroma, list[Document], dict[str, Any]]:
    if not file_paths:
        raise ValueError("No .txt files were provided for incremental indexing.")

    doc_dir = ensure_doc_dir(DOC_DIR)
    normalized_paths = [Path(path).resolve() for path in file_paths]
    _emit_progress(progress_callback, 5, "正在检查文件变化")
    existing = load_corpus_result(corpus_name, PROCESSED_DIR)
    if existing is not None:
        _normalize_existing_file_volumes(existing)
    existing_by_relative = {
        str(document.relative_path).replace("\\", "/"): document
        for document in (existing.documents if existing else [])
    }

    changed_paths: list[Path] = []
    skipped_paths: list[Path] = []
    for path in normalized_paths:
        loaded = _quick_load_text(path, doc_dir)
        existing_doc = existing_by_relative.get(loaded["relative_path"])
        if existing_doc and existing_doc.normalized_sha1 == loaded["normalized_sha1"]:
            skipped_paths.append(path)
        else:
            changed_paths.append(path)

    vector_db = _load_or_create_vector_db(Path(db_path), cancel_event=cancel_event)
    try:
        if not changed_paths:
            _emit_progress(progress_callback, 100, "没有文件变化，增量更新完成")
            return vector_db, [], {
                "added_files": 0,
                "updated_files": 0,
                "skipped_files": len(skipped_paths),
                "new_chunks": 0,
                "role_index_rebuilt": False,
            }

        result = preprocess_files(
            changed_paths,
            base_dir=doc_dir,
            volume_metadata_by_relative_path=_incremental_volume_plan(existing, changed_paths, doc_dir),
            use_llm_enrichment=use_llm_enrichment,
            llm_model=llm_model,
            progress_callback=progress_callback,
            progress_start=12,
            progress_end=78,
            cancel_event=cancel_event,
        )
        if not result.chunks:
            raise ValueError("No valid text chunks were generated from the selected files.")

        changed_doc_ids = {document.doc_id for document in result.documents}
        changed_relative_paths = {document.relative_path for document in result.documents}
        existing_replaced_docs = [
            document
            for document in (existing.documents if existing else [])
            if document.relative_path in changed_relative_paths
        ]
        replaced_doc_ids = {document.doc_id for document in existing_replaced_docs}
        ids_to_delete = _chunk_ids_for_docs(existing, replaced_doc_ids) if existing else []
        ids_to_delete.extend(_role_index_chunk_ids(existing) if existing else [])

        _emit_progress(progress_callback, 86, "正在合并增量预处理结果")
        merged_result = _merge_corpus_results(
            corpus_name=corpus_name,
            existing=existing,
            incoming=result,
            replaced_doc_ids=replaced_doc_ids,
            changed_doc_ids=changed_doc_ids,
        )
        _apply_volume_plan(merged_result, _merged_volume_plan(existing, result, replaced_doc_ids))
        merged_result = _rebuild_corpus_role_index_from_existing(corpus_name, merged_result)
        documents = [
            artifact_to_document(chunk)
            for chunk in merged_result.chunks
            if chunk.doc_id in changed_doc_ids or chunk.metadata.get("is_synthetic_role_index")
        ]
        new_ids = {str(document.id or document.metadata.get("chunk_id")) for document in documents}
        _emit_progress(progress_callback, 88, f"正在写入向量库：{len(documents)} 个 chunks")
        raise_if_cancelled(cancel_event)
        _add_documents(vector_db, documents, preprocessing_result=merged_result)
        stale_ids = sorted(set(ids_to_delete) - new_ids)
        if stale_ids:
            logger.info("Incremental update removes %d stale chunks after successful upsert.", len(stale_ids))
            _emit_progress(progress_callback, 94, f"正在删除旧 chunks：{len(stale_ids)} 条")
            vector_db.delete(ids=stale_ids)
        _update_vector_metadata_from_result(vector_db, merged_result)
        ensure_processed_dir(PROCESSED_DIR)
        _emit_progress(progress_callback, 97, "正在保存增量结果")
        persist_corpus_result(corpus_name, merged_result, output_dir=PROCESSED_DIR)
        added_files = sum(1 for document in result.documents if document.doc_id not in replaced_doc_ids)
        updated_files = len(result.documents) - added_files
        _emit_progress(progress_callback, 100, "增量更新完成")
    except BaseException:
        # 取消/异常时把已经打开的客户端关掉,否则句柄一直留到进程退出
        _close_vector_db(vector_db)
        raise
    return vector_db, documents, {
        "added_files": added_files,
        "updated_files": updated_files,
        "skipped_files": len(skipped_paths),
        "new_chunks": len([chunk for chunk in result.chunks if not chunk.metadata.get("is_synthetic_role_index")]),
        "written_chunks": len(documents),
        "role_index_rebuilt": True,
    }


def rebuild_existing_corpus(
    corpus_name: str,
    *,
    use_llm_enrichment: bool | None = None,
    llm_model: str | None = None,
    db_path: str = CHROMA_DB_DIR,
    progress_callback: Callable[[int, str], None] | None = None,
    cancel_event: Event | None = None,
) -> tuple[Chroma, list[Document]]:
    target_files = get_corpus_txt_files(corpus_name, DOC_DIR)
    if not target_files:
        raise ValueError(f"No .txt files found for corpus '{corpus_name}'.")
    return build_corpus_vector_db(
        corpus_name,
        file_paths=target_files,
        use_llm_enrichment=use_llm_enrichment,
        llm_model=llm_model,
        db_path=db_path,
        progress_callback=progress_callback,
        cancel_event=cancel_event,
    )


def _emit_progress(
    progress_callback: Callable[[int, str], None] | None,
    percent: int,
    message: str,
) -> None:
    if progress_callback is None:
        return
    try:
        progress_callback(max(0, min(100, int(percent))), message)
    except Exception:
        logger.debug("Progress callback failed.", exc_info=True)


def _quick_load_text(path: Path, base_dir: Path) -> dict[str, str]:
    encodings = ("utf-8-sig", "utf-8", "gb18030", "gbk")
    raw_text = None
    for encoding in encodings:
        try:
            raw_text = path.read_text(encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
    if raw_text is None:
        raw_text = path.read_text(encoding="utf-8", errors="ignore")
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    try:
        relative_path = str(path.relative_to(base_dir)).replace("\\", "/")
    except Exception:
        relative_path = path.name
    return {
        "relative_path": relative_path,
        "normalized_sha1": _sha1_hex(normalized),
        "char_count": str(len(normalized)),
    }


def _full_rebuild_volume_plan(
    existing: PreprocessingResult | None,
    file_paths: list[Path],
    base_dir: Path,
) -> dict[str, dict[str, object]]:
    """Preserve manual order on rebuild; otherwise use the caller's file picker order."""
    existing_by_relative = {
        str(document.relative_path).replace("\\", "/"): document
        for document in (existing.documents if existing else [])
    }
    next_index = max(
        (int(document.metadata.get("volume_index", 0) or 0) for document in existing_by_relative.values()),
        default=0,
    ) + 1
    plan: dict[str, dict[str, object]] = {}
    for index, path in enumerate(file_paths, start=1):
        relative_path = _relative_path(path, base_dir)
        old_document = existing_by_relative.get(relative_path)
        if old_document is None:
            plan[relative_path] = {"volume_index": next_index if existing else index}
            next_index += 1
            continue
        metadata = old_document.metadata if isinstance(old_document.metadata, dict) else {}
        plan[relative_path] = {
            "volume_id": str(metadata.get("volume_id") or old_document.doc_id),
            "volume_index": int(metadata.get("volume_index", index) or index),
        }
    return plan


def _relative_path(path: Path, base_dir: Path) -> str:
    try:
        return str(path.relative_to(base_dir)).replace("\\", "/")
    except ValueError:
        return path.name


def _incremental_volume_plan(
    existing: PreprocessingResult | None,
    changed_paths: list[Path],
    base_dir: Path,
) -> dict[str, dict[str, object]]:
    existing_by_relative = {
        str(document.relative_path).replace("\\", "/"): document
        for document in (existing.documents if existing else [])
    }
    next_index = max(
        (
            int(document.metadata.get("volume_index", 0) or 0)
            for document in (existing.documents if existing else [])
        ),
        default=0,
    ) + 1
    plan: dict[str, dict[str, object]] = {}
    for path in changed_paths:
        relative_path = _quick_load_text(path, base_dir)["relative_path"]
        old_document = existing_by_relative.get(relative_path)
        if old_document is not None:
            metadata = old_document.metadata if isinstance(old_document.metadata, dict) else {}
            plan[relative_path] = {
                "volume_id": str(metadata.get("volume_id") or old_document.doc_id),
                "volume_index": int(metadata.get("volume_index", next_index) or next_index),
            }
        else:
            plan[relative_path] = {"volume_index": next_index}
            next_index += 1
    return plan


def _normalize_existing_file_volumes(result: PreprocessingResult) -> None:
    """Upgrade legacy processed files to file volumes before an incremental change."""
    existing = _canonical_file_volumes(result)
    by_doc_id = {str(volume["doc_id"]): dict(volume) for volume in existing}
    next_index = len(by_doc_id) + 1
    for document in result.documents:
        if document.doc_id in by_doc_id:
            continue
        metadata = document.metadata if isinstance(document.metadata, dict) else {}
        by_doc_id[document.doc_id] = {
            "volume_id": str(metadata.get("volume_id") or document.doc_id),
            "volume_label": Path(document.doc_name).stem or document.doc_name,
            "volume_index": next_index,
            "doc_id": document.doc_id,
            "doc_name": document.doc_name,
            "relative_path": document.relative_path,
        }
        next_index += 1
    ordered = sorted(by_doc_id.values(), key=lambda item: int(item["volume_index"]))
    for index, volume in enumerate(ordered, start=1):
        volume["volume_index"] = index
    _apply_volume_plan(result, ordered)


def _merged_volume_plan(
    existing: PreprocessingResult | None,
    incoming: PreprocessingResult,
    replaced_doc_ids: set[str],
) -> list[dict]:
    existing_documents = [
        document
        for document in (existing.documents if existing else [])
        if document.doc_id not in replaced_doc_ids
    ]
    return volume_records_from_documents([*existing_documents, *incoming.documents])


def _apply_volume_plan(result: PreprocessingResult, volumes: list[dict]) -> None:
    by_doc_id = {str(volume["doc_id"]): dict(volume) for volume in volumes}
    for document in result.documents:
        volume = by_doc_id.get(document.doc_id)
        if volume:
            document.metadata.update(_volume_metadata(volume))
    for chapter in result.chapters:
        volume = by_doc_id.get(chapter.doc_id)
        if volume:
            chapter.metadata.update(_volume_metadata(volume))
    for chunk in result.chunks:
        if chunk.metadata.get("is_synthetic_role_index"):
            continue
        volume = by_doc_id.get(chunk.doc_id)
        if volume:
            chunk.metadata.update(_volume_metadata(volume))
    result.volumes = sorted((dict(volume) for volume in volumes), key=lambda item: int(item["volume_index"]))


def _volume_metadata(volume: dict) -> dict[str, object]:
    return {key: volume[key] for key in VOLUME_METADATA_KEYS if key in volume}


def _merge_corpus_results(
    *,
    corpus_name: str,
    existing: PreprocessingResult | None,
    incoming: PreprocessingResult,
    replaced_doc_ids: set[str],
    changed_doc_ids: set[str],
) -> PreprocessingResult:
    if existing is None:
        return incoming
    kept_doc_ids = {
        document.doc_id
        for document in existing.documents
        if document.doc_id not in replaced_doc_ids
    }
    documents = [document for document in existing.documents if document.doc_id in kept_doc_ids]
    chapters = [chapter for chapter in existing.chapters if chapter.doc_id in kept_doc_ids]
    chunks = [
        chunk
        for chunk in existing.chunks
        if chunk.doc_id in kept_doc_ids and not chunk.metadata.get("is_synthetic_role_index")
    ]
    relations = [relation for relation in existing.relations if relation.doc_id in kept_doc_ids]
    documents.extend(incoming.documents)
    chapters.extend(incoming.chapters)
    chunks.extend(chunk for chunk in incoming.chunks if not chunk.metadata.get("is_synthetic_role_index"))
    relations.extend(incoming.relations)
    return PreprocessingResult(
        pipeline_version=incoming.pipeline_version,
        generated_at=incoming.generated_at,
        documents=documents,
        chapters=chapters,
        chunks=chunks,
        relations=relations,
        volumes=[*existing.volumes, *incoming.volumes],
    )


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


def _canonical_file_volumes(result: PreprocessingResult) -> list[dict]:
    records = result.volumes or volume_records_from_documents(result.documents)
    valid: list[dict] = []
    seen: set[str] = set()
    for volume in records:
        volume_id = str(volume.get("volume_id") or "").strip()
        label = str(volume.get("volume_label") or "").strip()
        doc_id = str(volume.get("doc_id") or "").strip()
        if not volume_id or not label or not doc_id or volume_id in seen:
            continue
        seen.add(volume_id)
        valid.append(dict(volume))
    return sorted(valid, key=lambda item: int(item.get("volume_index", 0) or 0))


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
    try:
        transaction_dir = _create_volume_transaction_backup(corpus_name)
        aliases_before = copy.deepcopy(load_aliases(PROCESSED_DIR))
        payload_before = _snapshot_corpus_vectors(db, corpus_name)
        before_ids = {chunk.chunk_id for chunk in before.chunks}
        vector_ids = set(payload_before["ids"])
    except BaseException:
        if owns_db:
            _close_vector_db(db)
        raise
    if before_ids != vector_ids:
        if owns_db:
            _close_vector_db(db)
        raise RuntimeError(
            f"Cannot change volumes because processed/Chroma IDs differ: "
            f"processed={len(before_ids)}, vectors={len(vector_ids)}."
        )

    deleted_chunk_ids = sorted(before_ids - {chunk.chunk_id for chunk in after.chunks})
    try:
        _update_vector_metadata_from_result(db, after)
        if deleted_chunk_ids:
            db.delete(ids=deleted_chunk_ids)
        persist_corpus_result(corpus_name, after, output_dir=PROCESSED_DIR)
        _remove_explicit_document_aliases(corpus_name, deleted_doc_ids, aliases_before)
        _delete_source_documents(corpus_name, before, deleted_doc_ids)
    except Exception:
        logger.exception("Volume mutation failed; restoring corpus '%s'.", corpus_name)
        _restore_corpus_vectors(db, corpus_name, payload_before)
        persist_corpus_result(corpus_name, before, output_dir=PROCESSED_DIR)
        save_aliases(aliases_before, PROCESSED_DIR)
        _restore_volume_transaction_sources(corpus_name, transaction_dir)
        raise
    finally:
        if owns_db:
            _close_vector_db(db)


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
            and deleted_chunk_ids.intersection(str(chunk_id) for chunk_id in item.metadata.get("source_chunk_ids", []) or [])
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
    payload = vector_db._collection.get(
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


def _update_vector_metadata_from_result(vector_db, result: PreprocessingResult, *, batch_size: int = 200) -> None:
    metadata_by_id = {
        chunk.chunk_id: _sanitize_metadata_for_chroma(chunk_to_payload(chunk)[1])
        for chunk in result.chunks
    }
    ids = list(metadata_by_id)
    for start in range(0, len(ids), batch_size):
        batch_ids = ids[start : start + batch_size]
        vector_db._collection.update(
            ids=batch_ids,
            metadatas=[metadata_by_id[chunk_id] for chunk_id in batch_ids],
        )


def _restore_corpus_vectors(vector_db, corpus_name: str, payload: dict[str, list]) -> None:
    existing = vector_db._collection.get(where={"corpus_name": corpus_name}, include=[])
    ids = list(existing.get("ids", []) if isinstance(existing, dict) else [])
    if ids:
        vector_db.delete(ids=ids)
    if payload["ids"]:
        vector_db._collection.upsert(
            ids=payload["ids"],
            documents=payload["documents"],
            metadatas=payload["metadatas"],
            embeddings=payload["embeddings"],
        )


def _create_volume_transaction_backup(corpus_name: str) -> Path:
    root = ensure_processed_dir(PROCESSED_DIR) / ".volume_transactions"
    root.mkdir(parents=True, exist_ok=True)
    transaction_dir = Path(tempfile.mkdtemp(prefix=f"{corpus_name}_", dir=root))
    source_processed = corpus_processed_dir(corpus_name, PROCESSED_DIR)
    if source_processed.exists():
        shutil.copytree(source_processed, transaction_dir / "processed")
    source_docs = DOC_DIR / corpus_name
    if source_docs.exists():
        shutil.copytree(source_docs, transaction_dir / "docs")
    return transaction_dir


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


def _rebuild_corpus_role_index_from_existing(corpus_name: str, result: PreprocessingResult) -> PreprocessingResult:
    source_chunks = [chunk for chunk in result.chunks if not chunk.metadata.get("is_synthetic_role_index")]
    if not source_chunks:
        return result
    max_index = max((chunk.chunk_index for chunk in source_chunks), default=0) + 1
    role_chunks: list[ChunkArtifact] = []
    role_chunks.append(_make_role_index_chunk(corpus_name, "全文", None, None, source_chunks, max_index))
    max_index += 1
    by_volume: dict[tuple[str, str, int], list[ChunkArtifact]] = {}
    for chunk in source_chunks:
        label = str(chunk.metadata.get("volume_label") or "").strip()
        volume_id = str(chunk.metadata.get("volume_id") or "").strip()
        index = chunk.metadata.get("volume_index")
        if not label or not volume_id or index is None:
            continue
        try:
            key = (volume_id, label, int(index))
        except Exception:
            continue
        by_volume.setdefault(key, []).append(chunk)
    for (volume_id, label, index), chunks in sorted(by_volume.items(), key=lambda item: item[0][2]):
        role_chunks.append(_make_role_index_chunk(corpus_name, label, index, volume_id, chunks, max_index))
        max_index += 1
    result.chunks = source_chunks + [chunk for chunk in role_chunks if chunk is not None]
    return result


def _make_role_index_chunk(
    corpus_name: str,
    scope_label: str,
    volume_index: int | None,
    volume_id: str | None,
    source_chunks: list[ChunkArtifact],
    chunk_index: int,
) -> ChunkArtifact:
    person_counter: dict[str, int] = {}
    relationship_counter: dict[str, int] = {}
    female_counter: dict[str, int] = {}
    male_counter: dict[str, int] = {}
    for chunk in source_chunks:
        for person in chunk.metadata.get("persons", []) or []:
            person_counter[str(person)] = person_counter.get(str(person), 0) + 1
        for relationship in chunk.metadata.get("relations", []) or chunk.metadata.get("important_relationships", []) or []:
            relationship_counter[str(relationship)] = relationship_counter.get(str(relationship), 0) + 1
        for person in chunk.metadata.get("female_characters", []) or []:
            female_counter[str(person)] = female_counter.get(str(person), 0) + 1
        for person in chunk.metadata.get("male_characters", []) or []:
            male_counter[str(person)] = male_counter.get(str(person), 0) + 1
    major = [name for name, _ in sorted(person_counter.items(), key=lambda item: item[1], reverse=True)[:16]]
    relationships = [name for name, _ in sorted(relationship_counter.items(), key=lambda item: item[1], reverse=True)[:12]]
    female = [name for name, _ in sorted(female_counter.items(), key=lambda item: item[1], reverse=True)[:10]]
    male = [name for name, _ in sorted(male_counter.items(), key=lambda item: item[1], reverse=True)[:10]]
    title = "角色总表" if volume_index is None else f"{scope_label}角色总表"
    text = "\n".join(
        part
        for part in [
            f"【{scope_label}角色总表】",
            f"主要角色：{'、'.join(major) if major else '暂无'}",
            f"女性角色：{'、'.join(female) if female else '暂无'}",
            f"男性角色：{'、'.join(male) if male else '暂无'}",
            f"重要关系：{'；'.join(relationships) if relationships else '暂无'}",
            "质量标记：基于已有 chunk metadata 汇总生成。",
        ]
        if part
    )
    doc_id = _stable_id("doc", corpus_name, "synthetic-role-index")
    chapter_id = _stable_id("chapter", doc_id, scope_label, "角色总表")
    chunk_id = _stable_id("chunk", doc_id, chapter_id, "role_index", scope_label, _sha1_hex(text))
    metadata: dict[str, Any] = {
        "persons": major[:12],
        "chapter_persons": major[:12],
        "keywords": ["角色总表", "人物关系", *major[:8]],
        "chapter_keywords": ["角色总表", "人物关系", *major[:8]],
        "locations": [],
        "events": [],
        "objects": [],
        "aliases": [],
        "chapter_locations": [],
        "chapter_events": [],
        "chapter_objects": [],
        "chapter_aliases": [],
        "relative_path": f"{corpus_name}/__role_index__",
        "is_synthetic_role_index": True,
        "role_index_scope": scope_label,
        "female_characters": female,
        "male_characters": male,
        "important_relationships": relationships,
        "source_chunk_ids": [chunk.chunk_id for chunk in source_chunks[:24]],
        "role_index_quality": "metadata_summary",
    }
    if volume_index is not None:
        metadata["volume_label"] = scope_label
        metadata["volume_index"] = volume_index
        metadata["volume_id"] = volume_id
    return ChunkArtifact(
        chunk_id=chunk_id,
        doc_id=doc_id,
        chapter_id=chapter_id,
        source_path=f"{corpus_name}/__role_index__",
        doc_name="角色总表",
        corpus_name=corpus_name,
        chapter_title=title,
        chapter_index=-1,
        chunk_index=chunk_index,
        char_start=0,
        char_end=0,
        text=text,
        summary=text,
        keywords=metadata["keywords"],
        metadata=metadata,
    )


def _chunk_ids_for_docs(result: PreprocessingResult | None, doc_ids: set[str]) -> list[str]:
    if result is None or not doc_ids:
        return []
    return [chunk.chunk_id for chunk in result.chunks if chunk.doc_id in doc_ids]


def _role_index_chunk_ids(result: PreprocessingResult | None) -> list[str]:
    if result is None:
        return []
    return [chunk.chunk_id for chunk in result.chunks if chunk.metadata.get("is_synthetic_role_index")]


def _role_index_doc_ids(result: PreprocessingResult) -> set[str]:
    return {chunk.doc_id for chunk in result.chunks if chunk.metadata.get("is_synthetic_role_index")}


def _stable_id(prefix: str, *parts: str) -> str:
    import hashlib

    joined = "\x1f".join(str(part) for part in parts)
    return f"{prefix}_{hashlib.sha1(joined.encode('utf-8')).hexdigest()[:24]}"


def _sha1_hex(text: str) -> str:
    import hashlib

    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def artifact_to_document(chunk) -> Document:
    chunk_id, metadata, text = chunk_to_payload(chunk)
    return Document(page_content=text, metadata=_sanitize_metadata_for_chroma(metadata), id=chunk_id)


def rebuild_vector_db(
    documents: list[Document],
    db_path: str = CHROMA_DB_DIR,
    *,
    cancel_event: Event | None = None,
    preprocessing_result: PreprocessingResult | None = None,
) -> Chroma:
    if not documents:
        raise ValueError("Cannot rebuild Chroma DB with empty documents.")

    persist_path = Path(db_path)
    temp_path = persist_path.with_name(f"{persist_path.name}_tmp")
    backup_path = persist_path.with_name(f"{persist_path.name}_bak")

    embeddings_model = None
    embeddings = None
    if embedding_mode() == "late_chunking":
        # 模型加载、边界检查、全部编码成功后才进入替换流程，避免失败时先删旧库。
        embeddings_model = get_embedding_model(cancel_event=cancel_event)
        embeddings = _embed_documents_with_context(embeddings_model, documents, preprocessing_result)
        raise_if_cancelled(cancel_event)

    if os.name == "nt":
        return _rebuild_vector_db_in_place(
            documents, persist_path, cancel_event=cancel_event,
            embeddings_model=embeddings_model, embeddings=embeddings,
        )

    if temp_path.exists():
        shutil.rmtree(temp_path)
    if backup_path.exists():
        shutil.rmtree(backup_path)

    logger.info("Initializing embedding model and writing documents to temporary Chroma DB.")
    embeddings_model = embeddings_model or get_embedding_model(cancel_event=cancel_event)
    vector_db = _create_vector_db(documents, temp_path, embeddings_model, embeddings)

    count = int(vector_db._collection.count())
    if count != len(documents):
        raise RuntimeError(
            f"Temporary Chroma collection count mismatch: expected {len(documents)}, got {count}."
        )

    _close_vector_db(vector_db)
    del vector_db
    time.sleep(0.5)

    if persist_path.exists():
        persist_path.rename(backup_path)

    rename_error: Exception | None = None
    for attempt in range(1, 6):
        try:
            temp_path.rename(persist_path)
        except PermissionError as exc:
            rename_error = exc
            logger.info(f"Waiting for Chroma files to unlock before swap (attempt {attempt}/5).")
            time.sleep(1.0 * attempt)
        except Exception:
            if backup_path.exists() and not persist_path.exists():
                backup_path.rename(persist_path)
            raise
        else:
            rename_error = None
            break

    if rename_error is not None:
        if backup_path.exists() and not persist_path.exists():
            backup_path.rename(persist_path)
        raise rename_error

    if backup_path.exists():
        shutil.rmtree(backup_path)

    return load_vector_db(str(persist_path))


def upsert_documents(
    documents: list[Document],
    db_path: str = CHROMA_DB_DIR,
    *,
    cancel_event: Event | None = None,
    preprocessing_result: PreprocessingResult | None = None,
) -> Chroma:
    if not documents:
        raise ValueError("Cannot upsert empty documents.")
    persist_path = Path(db_path)
    vector_db = _load_or_create_vector_db(persist_path, cancel_event=cancel_event)
    try:
        _add_documents(vector_db, documents, preprocessing_result=preprocessing_result)
    except BaseException:
        _close_vector_db(vector_db)
        raise
    return vector_db


def _load_or_create_vector_db(persist_path: Path, *, cancel_event: Event | None = None) -> Chroma:
    if persist_path.exists():
        return load_vector_db(str(persist_path), cancel_event=cancel_event)

    persist_path.mkdir(parents=True, exist_ok=True)
    embeddings_model = get_embedding_model(cancel_event=cancel_event)
    return Chroma(
        collection_name=CHROMA_COLLECTION_NAME,
        persist_directory=str(persist_path),
        embedding_function=embeddings_model,
        collection_metadata=embedding_collection_metadata(),
        collection_configuration=COLLECTION_CONFIGURATION,
    )


def _delete_existing_corpus_documents(vector_db: Chroma, corpus_name: str) -> None:
    ids = _existing_corpus_document_ids(vector_db, corpus_name)
    if ids:
        logger.info(f"Removing {len(ids)} existing chunks for corpus '{corpus_name}'.")
        vector_db.delete(ids=ids)


def _existing_corpus_document_ids(vector_db: Chroma, corpus_name: str) -> list[str]:
    try:
        existing = vector_db._collection.get(where={"corpus_name": corpus_name}, include=[])
    except Exception:
        return []
    ids = existing.get("ids", []) if isinstance(existing, dict) else []
    return [str(item) for item in ids]


def _embed_documents_with_context(
    embeddings_model,
    documents: list[Document],
    preprocessing_result: PreprocessingResult | None,
) -> list[list[float]]:
    if preprocessing_result is None:
        raise ValueError("late chunking 建库需要完整章节及 chunk 边界，请从正式预处理流程建库。")
    chunks_by_id = {chunk.chunk_id: chunk for chunk in preprocessing_result.chunks}
    chunks = []
    for document in documents:
        chunk_id = str(document.id or document.metadata.get("chunk_id"))
        chunk = chunks_by_id.get(chunk_id)
        if chunk is None or chunk.text != document.page_content:
            raise ValueError(f"late chunking 无法匹配 chunk 正文和边界：{chunk_id}")
        chunks.append(chunk)
    embeddings = embeddings_model.embed_chunks(preprocessing_result.chapters, chunks)
    if len(embeddings) != len(documents):
        raise RuntimeError("late chunking 返回的向量数与 chunk 数不一致。")
    return embeddings


def _upsert_precomputed(vector_db: Chroma, documents: list[Document], embeddings: list[list[float]]) -> None:
    if len(embeddings) != len(documents):
        raise RuntimeError("late chunking 返回的向量数与 chunk 数不一致。")
    batch_size = vector_db._client.get_max_batch_size()
    for start in range(0, len(documents), batch_size):
        raise_if_cancelled(getattr(vector_db._embedding_function, "cancel_event", None))
        batch = documents[start : start + batch_size]
        vector_db._collection.upsert(
            ids=[str(doc.id or doc.metadata.get("chunk_id")) for doc in batch],
            documents=[doc.page_content for doc in batch],
            metadatas=[doc.metadata for doc in batch],
            embeddings=embeddings[start : start + batch_size],
        )


def _create_vector_db(documents: list[Document], path: Path, embeddings_model, embeddings=None) -> Chroma:
    metadata = embedding_collection_metadata()
    if embeddings is None:
        return Chroma.from_documents(
            documents=documents,
            embedding=embeddings_model,
            ids=[str(doc.id or doc.metadata.get("chunk_id")) for doc in documents],
            collection_name=CHROMA_COLLECTION_NAME,
            persist_directory=str(path),
            collection_metadata=metadata,
            collection_configuration=COLLECTION_CONFIGURATION,
        )
    vector_db = Chroma(
        embedding_function=embeddings_model,
        collection_name=CHROMA_COLLECTION_NAME,
        persist_directory=str(path),
        collection_metadata=metadata,
        collection_configuration=COLLECTION_CONFIGURATION,
    )
    try:
        _upsert_precomputed(vector_db, documents, embeddings)
    except BaseException:
        _close_vector_db(vector_db)
        raise
    return vector_db


def _add_documents(
    vector_db: Chroma, documents: list[Document], *, preprocessing_result: PreprocessingResult | None = None
) -> None:
    validate_embedding_configuration(vector_db)
    if embedding_mode() == "late_chunking":
        embeddings = _embed_documents_with_context(vector_db._embedding_function, documents, preprocessing_result)
        _upsert_precomputed(vector_db, documents, embeddings)
        return
    ids = [str(doc.id or doc.metadata.get("chunk_id")) for doc in documents]
    texts = [doc.page_content for doc in documents]
    metadatas = [doc.metadata for doc in documents]
    logger.info(f"Writing {len(documents)} chunks into Chroma.")
    vector_db.add_texts(texts=texts, metadatas=metadatas, ids=ids)


def _should_retry_removal(exc: OSError) -> bool:
    """只重试"文件被占用"这类**可能自行消失**的错误。

    Windows 上是 WinError 32(SHARING_VIOLATION = 句柄尚未释放);
    非 Windows 上没有 winerror,用 PermissionError 兜底。
    其它错误(如 Windows 的 WinError 5 = 拒绝访问/只读)不会因为等待而消失,
    重试只会白白拖慢失败。
    """
    winerror = getattr(exc, "winerror", None)
    if winerror is not None:
        return winerror == 32
    return isinstance(exc, PermissionError)


def _remove_directory_with_retry(path: Path, *, attempts: int = 4, delay_seconds: float = 0.25) -> None:
    """删除目录;Windows 上文件句柄可能稍后才释放,因此对"被占用"做有限重试。

    重建路径最初是裸 ``shutil.rmtree``,一旦进程里还有 Chroma 客户端持有
    SQLite / HNSW 句柄(句柄不会因为 ``del`` / GC 而释放),就会直接抛
    ``PermissionError: [WinError 32]`` 把重建打断。

    注意:重试只能救"刚释放完还没落地的瞬态占用";如果句柄被一个已不可达的
    客户端长期持有,重试必然失败 —— 所以失败日志会显式提示这一点,并且最终
    抛出的是原始异常,不掩盖。
    """
    last_error: Exception | None = None
    for attempt in range(1, max(1, attempts) + 1):
        try:
            shutil.rmtree(path)
            return
        except FileNotFoundError:
            return
        except OSError as exc:
            if not _should_retry_removal(exc):
                raise
            last_error = exc
            if attempt < attempts:
                logger.warning(
                    "Failed to remove %s (attempt %s/%s): %s; retrying.",
                    path,
                    attempt,
                    attempts,
                    exc,
                )
                time.sleep(delay_seconds)
    if last_error is None:  # pragma: no cover — attempts<=0 时才可能,正常不会发生
        raise RuntimeError(f"Failed to remove {path}: no attempt was made.")
    logger.error(
        "Giving up removing %s after %s attempts: %s. "
        "A vector DB client in this process may still hold the file handles.",
        path,
        attempts,
        last_error,
    )
    raise last_error


def _rebuild_vector_db_in_place(
    documents: list[Document],
    persist_path: Path,
    *,
    cancel_event: Event | None = None,
    embeddings_model=None,
    embeddings: list[list[float]] | None = None,
) -> Chroma:
    raise_if_cancelled(cancel_event)
    if persist_path.exists():
        logger.info("Windows mode: removing existing Chroma DB before in-place rebuild.")
        _remove_directory_with_retry(persist_path)

    logger.info("Windows mode: rebuilding Chroma DB in place to avoid rename/file-lock issues.")
    embeddings_model = embeddings_model or get_embedding_model(cancel_event=cancel_event)
    vector_db = _create_vector_db(documents, persist_path, embeddings_model, embeddings)

    count = int(vector_db._collection.count())
    if count != len(documents):
        _close_vector_db(vector_db)
        raise RuntimeError(
            f"Chroma collection count mismatch after in-place rebuild: expected {len(documents)}, got {count}."
        )

    logger.info("Windows in-place Chroma rebuild completed.")
    return vector_db


def _close_vector_db(vector_db: Chroma) -> None:
    """关闭 langchain ``Chroma`` 包装对象,释放底层 Chroma System 的引用。

    真正的关闭逻辑在 :func:`retrieval.vectorstore.close_vector_db`(走官方
    ``Client.close()`` 的引用计数语义);这里保留原函数名以兼容既有调用点。
    """
    close_vector_db(vector_db)


def main() -> None:
    target_files = get_all_txt_files(DOC_DIR)

    if not target_files:
        logger.warning(f"No .txt files found in {DOC_DIR}.")
        logger.info("Put your source text files into the docs directory and run again.")
        return

    logger.info(f"Found {len(target_files)} text files in {DOC_DIR}:")
    for file_path in target_files:
        logger.info(f" - {file_path}")

    logger.info("\nStart preprocessing documents and rebuilding vector DB...")
    vector_db, documents = build_vector_db_from_files(target_files)
    try:
        logger.info(f"Generated {len(documents)} chunks.")
        logger.info(f"Processed artifacts directory: {PROCESSED_DIR}")
        logger.info(f"Chroma DB directory: {CHROMA_DB_DIR}")
        logger.info(f"Collection count: {vector_db._collection.count()}")
    finally:
        # CLI 一次性进程,但也不必把句柄留到退出(便于脚本化/被别处调用时不留副作用)
        _close_vector_db(vector_db)


def _sanitize_metadata_for_chroma(metadata: dict[str, object]) -> dict[str, Any]:
    sanitized: dict[str, Any] = {}
    for key, value in metadata.items():
        cleaned = _sanitize_metadata_value(value)
        if cleaned is None:
            continue
        sanitized[key] = cleaned
    return sanitized


def _sanitize_metadata_value(value: object) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, list):
        if not value:
            return None
        scalar_items = []
        for item in value:
            if item is None:
                continue
            if isinstance(item, (str, int, float, bool)):
                scalar_items.append(str(item) if not isinstance(item, bool) else ("true" if item else "false"))
            elif isinstance(item, dict):
                scalar_items.append(_flatten_dict_for_metadata(item))
            else:
                scalar_items.append(str(item))
        scalar_items = [item for item in scalar_items if str(item).strip()]
        if not scalar_items:
            return None
        return " | ".join(scalar_items)
    if isinstance(value, dict):
        if not value:
            return None
        return _flatten_dict_for_metadata(value)
    return str(value)


def _flatten_dict_for_metadata(value: dict[str, Any]) -> str:
    pairs = []
    for key, item in value.items():
        if item is None:
            continue
        if isinstance(item, (str, int, float, bool)):
            rendered = item if isinstance(item, str) else str(item)
            if str(rendered).strip():
                pairs.append(f"{key}={rendered}")
        elif isinstance(item, list):
            if not item:
                continue
            rendered = ",".join(str(part) for part in item if str(part).strip())
            if rendered:
                pairs.append(f"{key}={rendered}")
        else:
            rendered = str(item).strip()
            if rendered:
                pairs.append(f"{key}={rendered}")
    return "; ".join(pairs) if pairs else ""
