from __future__ import annotations

import argparse
import os
import shutil
import tempfile
import time
from collections.abc import Callable
from functools import wraps
from pathlib import Path
from threading import Event
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document

from core import get_logger, raise_if_cancelled
from core.config import DOC_DIR
from preprocessing import (
    PreprocessingResult,
    chunk_to_payload,
    ensure_processed_dir,
    load_corpus_result,
    persist_corpus_result,
    persist_preprocessing_result,
    preprocess_files,
)
from preprocessing.loader import quick_text_signature as _quick_load_text
from preprocessing.role_index import rebuild_role_indexes
from preprocessing.storage import (
    PROCESSED_DIR,
    load_aliases,
    sanitize_corpus_name,
    volume_records_from_documents,
)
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
from storage.vector_repo import ChromaRepository

from .transactions import (
    application_lock,
    assert_corpus_identity,
    checked_child,
    corpus_ids,
    corpus_transaction,
    library_lock,
    pending_imports,
    recover_import,
)

logger = get_logger(__name__)


VOLUME_METADATA_KEYS = ("volume_id", "volume_label", "volume_index")


def ensure_doc_dir(directory: Path = DOC_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def ensure_corpus_dir(corpus_name: str, directory: Path = DOC_DIR) -> Path:
    corpus_dir = checked_child(ensure_doc_dir(directory), corpus_name)
    corpus_dir.mkdir(parents=True, exist_ok=True)
    return corpus_dir


def get_all_txt_files(directory: Path = DOC_DIR) -> list[Path]:
    ensure_doc_dir(directory)
    return sorted(path for path in directory.rglob("*.txt") if path.is_file())


def get_corpus_txt_files(corpus_name: str, directory: Path = DOC_DIR) -> list[Path]:
    corpus_dir = ensure_corpus_dir(corpus_name, directory)
    paths = sorted(path for path in corpus_dir.rglob("*.txt") if path.is_file())
    if any(p.is_symlink() or not p.resolve().is_relative_to(corpus_dir.resolve()) for p in paths):
        raise ValueError("原文目录中存在链接，请核对后再重建。")
    return paths


def list_available_corpora() -> list[str]:
    names = []
    doc_dir = ensure_doc_dir(DOC_DIR)
    for entry in sorted(doc_dir.iterdir()):
        if entry.is_dir():
            names.append(entry.name)
    return names


def _load_preprocessing_aliases() -> dict[str, list[dict[str, str]]]:
    try:
        return load_aliases(PROCESSED_DIR)
    except (OSError, ValueError):
        logger.warning("无法读取预处理别名表，将使用正文抽取人名。", exc_info=True)
        return {}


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

    # The public facade is scoped to the supplied books. Never clear unrelated collections.
    doc_dir = DOC_DIR.resolve()
    groups: dict[str, list[Path]] = {}
    storage: dict[str, str] = {}
    for source in file_paths:
        path = Path(source)
        if not path.is_file() or path.is_symlink() or path.suffix.lower() != ".txt":
            raise ValueError("请选择书库目录中的 TXT 文件。")
        relative = path.resolve().relative_to(doc_dir)
        name = relative.parts[0] if len(relative.parts) > 1 else path.stem
        assert_corpus_identity(name, DOC_DIR, PROCESSED_DIR)
        key = sanitize_corpus_name(name).casefold()
        if storage.setdefault(key, name) != name:
            raise ValueError("本次选择的知识库名称冲突。")
        groups.setdefault(name, []).append(path.resolve())

    db = None
    documents = []
    build = update_corpus_vector_db_incremental if incremental else build_corpus_vector_db
    with library_lock(PROCESSED_DIR):
        for name, paths in groups.items():
            if db is not None:
                _close_vector_db(db)
            raise_if_cancelled(cancel_event)
            db, written, *_ = build(
                name, file_paths=paths, db_path=db_path, use_llm_enrichment=use_llm_enrichment, llm_model=llm_model,
                progress_callback=progress_callback, cancel_event=cancel_event,
            )
            documents.extend(written)
    assert db is not None
    return db, documents


def _serialized_build(func):
    @wraps(func)
    def run(corpus_name: str, **kwargs):
        with library_lock(PROCESSED_DIR):
            assert_corpus_identity(corpus_name, DOC_DIR, PROCESSED_DIR)
            return func(corpus_name, **kwargs)
    return run


def _prepare_sources(result: PreprocessingResult, name: str, staged_root: Path | None) -> None:
    if any(doc.corpus_name != name or not doc.chunk_count for doc in result.documents):
        raise ValueError("文件不属于目标知识库或没有可索引正文。")
    if staged_root is None:
        return
    # Keep stable IDs based on <book>/<file>, but never persist the staging path.
    for doc in result.documents:
        doc.metadata["base_dir"] = str(DOC_DIR.resolve())
    for records in (result.documents, result.chapters, result.chunks, result.relations):
        for row in records:
            if row.metadata.get("is_synthetic_role_index") and row.source_path == f"{name}/__role_index__":
                continue
            relative = Path(row.source_path).resolve().relative_to(staged_root.resolve())
            if len(relative.parts) != 2 or relative.parts[0] != name:
                raise ValueError("暂存文件不属于目标知识库。")
            row.source_path = str(DOC_DIR.resolve() / relative)


def _commit_corpus(
    vector_db, name, db_path, result, documents, sources, progress_callback, cancel_event, *, incremental=False,
):
    existing_ids = _existing_corpus_document_ids(vector_db, name)
    expected = {chunk.chunk_id for chunk in result.chunks}
    if len(expected) != len(result.chunks):
        raise ValueError("本次生成的分块 ID 重复。")
    ensure_processed_dir(PROCESSED_DIR)
    with corpus_transaction(
        db=vector_db, name=name, docs=DOC_DIR, processed=PROCESSED_DIR, db_path=Path(db_path),
        original_ids=existing_ids, expected_ids=expected, sources=sources, cancel_event=cancel_event,
    ):
        _emit_progress(progress_callback, 88, f"正在写入向量库：{len(documents)} 个 chunks")
        raise_if_cancelled(cancel_event)
        _add_documents(vector_db, documents, preprocessing_result=result)
        raise_if_cancelled(cancel_event)
        stale_ids = sorted(set(existing_ids) - expected)
        if stale_ids:
            _emit_progress(progress_callback, 94, f"正在清理旧 chunks：{len(stale_ids)} 条")
            for offset in range(0, len(stale_ids), 500):
                raise_if_cancelled(cancel_event)
                vector_db.delete(ids=stale_ids[offset : offset + 500])
        raise_if_cancelled(cancel_event)
        if incremental:
            _update_vector_metadata_from_result(vector_db, result)
        _emit_progress(progress_callback, 97, "正在保存和校验预处理结果")
        raise_if_cancelled(cancel_event)
        if incremental:
            persist_corpus_result(name, result, output_dir=PROCESSED_DIR)
        else:
            persist_preprocessing_result(result, output_dir=PROCESSED_DIR)


@_serialized_build
def build_corpus_vector_db(
    corpus_name: str,
    *,
    file_paths: list[Path] | None = None,
    staged_root: Path | None = None,
    allow_removals: bool = False,
    use_llm_enrichment: bool | None = None,
    llm_model: str | None = None,
    db_path: str = CHROMA_DB_DIR,
    progress_callback: Callable[[int, str], None] | None = None,
    cancel_event: Event | None = None,
) -> tuple[Chroma, list[Document]]:
    target_files = get_corpus_txt_files(corpus_name, DOC_DIR) if file_paths is None else file_paths
    if not target_files:
        raise ValueError(f"No .txt files found for corpus '{corpus_name}'.")

    doc_dir = staged_root or ensure_doc_dir(DOC_DIR)
    normalized_paths = [Path(path).resolve() for path in target_files]
    existing_volume_state = load_corpus_result(corpus_name, PROCESSED_DIR)
    if existing_volume_state is not None:
        _normalize_existing_file_volumes(existing_volume_state)
        requested = {_relative_path(path, doc_dir) for path in normalized_paths}
        removed = {doc.relative_path for doc in existing_volume_state.documents} - requested
        if removed and not allow_removals:
            raise ValueError("本次重建会移除已有卷，请使用增量更新或先确认移除清单：" + "、".join(sorted(removed)))
    _emit_progress(progress_callback, 5, f"已准备知识库“{corpus_name}”的 {len(normalized_paths)} 个文件")
    result = preprocess_files(
        normalized_paths,
        base_dir=doc_dir,
        aliases_by_corpus=_load_preprocessing_aliases(),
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

    _prepare_sources(result, corpus_name, staged_root)
    documents = [artifact_to_document(chunk) for chunk in result.chunks]
    _emit_progress(progress_callback, 84, "正在加载向量库")
    raise_if_cancelled(cancel_event)
    vector_db = _load_or_create_vector_db(Path(db_path), cancel_event=cancel_event)
    try:
        _commit_corpus(
            vector_db, corpus_name, db_path, result, documents, normalized_paths if staged_root else [],
            progress_callback, cancel_event,
        )
        _emit_progress(progress_callback, 100, "向量库构建完成")
    except BaseException:
        # 取消/异常时把已经打开的客户端关掉,否则句柄一直留到进程退出
        _close_vector_db(vector_db)
        raise
    return vector_db, documents


@_serialized_build
def update_corpus_vector_db_incremental(
    corpus_name: str,
    *,
    file_paths: list[Path],
    staged_root: Path | None = None,
    use_llm_enrichment: bool | None = None,
    llm_model: str | None = None,
    db_path: str = CHROMA_DB_DIR,
    progress_callback: Callable[[int, str], None] | None = None,
    cancel_event: Event | None = None,
) -> tuple[Chroma, list[Document], dict[str, Any]]:
    if not file_paths:
        raise ValueError("No .txt files were provided for incremental indexing.")

    doc_dir = staged_root or ensure_doc_dir(DOC_DIR)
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
        if (existing_doc and existing_doc.normalized_sha1 == loaded["normalized_sha1"]
                and (not staged_root or (
                    (DOC_DIR / loaded["relative_path"]).is_file()
                    and _quick_load_text(DOC_DIR / loaded["relative_path"], DOC_DIR)["normalized_sha1"] == loaded["normalized_sha1"]
                ))):
            skipped_paths.append(path)
        else:
            changed_paths.append(path)

    vector_db = _load_or_create_vector_db(Path(db_path), cancel_event=cancel_event)
    try:
        raise_if_cancelled(cancel_event)
        previous = {chunk.chunk_id for chunk in existing.chunks} if existing else set()
        if previous != set(_existing_corpus_document_ids(vector_db, corpus_name)):
            raise RuntimeError("原库向量与预处理清单不一致，请检查后再重建该库。")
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
            aliases_by_corpus=_load_preprocessing_aliases(),
            volume_metadata_by_relative_path=_incremental_volume_plan(existing, changed_paths, doc_dir),
            use_llm_enrichment=use_llm_enrichment,
            llm_model=llm_model,
            progress_callback=progress_callback,
            progress_start=12,
            progress_end=78,
            cancel_event=cancel_event,
            include_role_indexes=False,
        )
        if not result.chunks:
            raise ValueError("No valid text chunks were generated from the selected files.")

        _prepare_sources(result, corpus_name, staged_root)
        changed_doc_ids = {document.doc_id for document in result.documents}
        changed_relative_paths = {document.relative_path for document in result.documents}
        existing_replaced_docs = [
            document
            for document in (existing.documents if existing else [])
            if document.relative_path in changed_relative_paths
        ]
        replaced_doc_ids = {document.doc_id for document in existing_replaced_docs}

        _emit_progress(progress_callback, 86, "正在合并增量预处理结果")
        merged_result = _merge_corpus_results(
            corpus_name=corpus_name,
            existing=existing,
            incoming=result,
            replaced_doc_ids=replaced_doc_ids,
            changed_doc_ids=changed_doc_ids,
        )
        _apply_volume_plan(merged_result, _merged_volume_plan(existing, result, replaced_doc_ids))
        rebuild_role_indexes(merged_result, cancel_event=cancel_event)
        documents = [
            artifact_to_document(chunk)
            for chunk in merged_result.chunks
            if chunk.doc_id in changed_doc_ids or chunk.metadata.get("is_synthetic_role_index")
        ]
        _commit_corpus(
            vector_db, corpus_name, db_path, merged_result, documents, changed_paths if staged_root else [],
            progress_callback, cancel_event, incremental=True,
        )
        added_files = sum(1 for document in result.documents if document.relative_path not in existing_by_relative)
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
    allow_removals: bool = False,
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
        allow_removals=allow_removals,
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


def _update_vector_metadata_from_result(vector_db, result: PreprocessingResult, *, batch_size: int = 200) -> None:
    metadata_by_id = {
        chunk.chunk_id: _sanitize_metadata_for_chroma(chunk_to_payload(chunk)[1])
        for chunk in result.chunks
    }
    ids = list(metadata_by_id)
    for start in range(0, len(ids), batch_size):
        batch_ids = ids[start : start + batch_size]
        ChromaRepository(vector_db).update(
            ids=batch_ids,
            metadatas=[metadata_by_id[chunk_id] for chunk_id in batch_ids],
        )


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

    count = int(ChromaRepository(vector_db).count())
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
    return corpus_ids(vector_db, corpus_name)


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
    batch_size = ChromaRepository(vector_db).max_batch_size
    for start in range(0, len(documents), batch_size):
        raise_if_cancelled(getattr(ChromaRepository(vector_db).embedding_function, "cancel_event", None))
        batch = documents[start : start + batch_size]
        ChromaRepository(vector_db).upsert(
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
        embeddings = _embed_documents_with_context(ChromaRepository(vector_db).embedding_function, documents, preprocessing_result)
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

    count = int(ChromaRepository(vector_db).count())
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


def recover_pending_imports(docs: Path, processed: Path, db_path: Path) -> int:
    with library_lock(processed, recovery=True):
        markers = pending_imports(processed)
        if not markers:
            return 0
        if len(markers) != 1 or not (db_path / "chroma.sqlite3").is_file():
            raise RuntimeError("未找到唯一的恢复记录或原向量库缺失，请核对目录。")
        # Restoring already computed vectors requires no model or credentials.
        db = ChromaRepository.open(
            db_path, CHROMA_COLLECTION_NAME, COLLECTION_CONFIGURATION,
            embedding_collection_metadata, lambda _metadata: None,
        )
        try:
            recover_import(db, docs, processed, db_path, markers[0])
        finally:
            _close_vector_db(db)
        shutil.rmtree(markers[0].parent, ignore_errors=True)
        return 1


def _confirmed(action: str, names: list[str]) -> bool:
    expected = "我确认" + action + "、".join(f"'{name}'" for name in names) + "且操作无法撤销"
    try:
        if input(f"请输入以下文字确认操作，或直接回车取消：\n{expected}\n") == expected:
            return True
    except EOFError:
        pass
    print("已取消。")
    return False


def _manage_volumes(name: str, args: argparse.Namespace) -> None:
    from .volume_service import delete_file_volumes, reorder_file_volumes

    assert_corpus_identity(name, DOC_DIR, PROCESSED_DIR)
    result = load_corpus_result(name, PROCESSED_DIR)
    volumes = _canonical_file_volumes(result) if result else []
    if not volumes:
        raise ValueError("未找到可管理的文件卷。")
    by_id = {v["volume_id"]: v["relative_path"] for v in volumes}
    if args.list_volumes:
        for item in volumes:
            print(item["volume_index"], item["volume_id"], item["relative_path"], sep="\t")
    elif args.reorder:
        reorder_file_volumes(name, args.reorder)
        print("分卷顺序已更新。")
    else:
        ids = args.delete_volumes
        if len(ids) != len(set(ids)) or not set(ids).issubset(by_id):
            raise ValueError("卷 ID 不存在或重复，请先用 --list-volumes 核对。")
        if _confirmed("删除原文和索引", [by_id[key] for key in ids]):
            delete_file_volumes(name, ids)
            print(f"已删除 {len(ids)} 卷。")


def _import_zip(path: Path) -> None:
    from .package_service import import_knowledge_package, inspect_knowledge_package

    # Inspect and import the same bytes even if the source ZIP is replaced at the prompt.
    with tempfile.TemporaryDirectory(prefix="storyrag-zip-") as tmp:
        staged = shutil.copyfile(path, Path(tmp) / "book.zip")
        info = inspect_knowledge_package(staged)
        print("即将导入：" + "、".join(info["corpus_names"]))
        conflicts = info["conflicts"]
        if conflicts and not _confirmed("整书替换", conflicts):
            return
        imported = import_knowledge_package(staged, overwrite_corpora=bool(conflicts))
        print(f"已导入 {imported['corpus_count']} 本书。")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="按书导入 TXT。未指定范围时仅列出文件。")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--corpus", help="仅处理指定的 docs 子目录")
    scope.add_argument("--all", action="store_true", help="显式选择所有目录，包括尚未入库的文件")
    scope.add_argument("--recover", action="store_true", help="恢复中断的 TXT 或知识包导入")
    parser.add_argument("--dry-run", action="store_true", help="只列出输入，不加载模型和向量库")
    scope.add_argument("--import-zip", type=Path, metavar="ZIP", help="导入可信的本地知识包")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--rebuild", action="store_true", help="重新计算所选库中的全部文件，默认只更新变更文件")
    action.add_argument("--list-volumes", action="store_true", help="按顺序列出卷 ID 和文件名")
    action.add_argument("--reorder", nargs="+", metavar="ID", help="按新顺序给出该书所有卷 ID")
    action.add_argument("--delete-volumes", nargs="+", metavar="ID", help="删除指定卷的 TXT 和索引，需确认")
    parser.add_argument("--confirm-removals", action="store_true", help="单书重建时交互确认移除缺卷索引")
    args = parser.parse_args(argv)
    if args.confirm_removals and not (args.corpus and args.rebuild and not args.dry_run):
        parser.error("--confirm-removals 仅可用于 --corpus 书名 --rebuild")
    if args.list_volumes or args.reorder or args.delete_volumes:
        if not args.corpus or args.dry_run:
            parser.error("分卷操作请指定 --corpus 书名，不能同时指定 --dry-run")
        with application_lock(PROCESSED_DIR, CHROMA_DB_DIR):
            _manage_volumes(args.corpus, args)
        return
    if args.import_zip:
        if args.dry_run or args.rebuild:
            parser.error("--import-zip 请单独使用")
        with application_lock(PROCESSED_DIR, CHROMA_DB_DIR):
            _import_zip(args.import_zip)
        return
    if args.recover:
        if args.dry_run or args.rebuild:
            parser.error("--recover 请单独使用")
        with application_lock(PROCESSED_DIR, CHROMA_DB_DIR, recovery=True):
            count = recover_pending_imports(DOC_DIR, PROCESSED_DIR, Path(CHROMA_DB_DIR))
        print(f"已恢复 {count} 次中断的导入。")
        return
    root = checked_child(DOC_DIR, args.corpus) if args.corpus else DOC_DIR
    grouped: dict[str, list[Path]] = {}
    for path in sorted(root.rglob("*.txt")):
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(DOC_DIR.resolve()):
            continue
        relative = path.relative_to(DOC_DIR)
        name = relative.parts[0] if len(relative.parts) > 1 else path.stem
        grouped.setdefault(name, []).append(path)
        print(relative.as_posix())
    if not grouped:
        print("未找到符合条件的 TXT 文件。")
        return
    if args.dry_run or not (args.corpus or args.all):
        print(f"预览 {len(grouped)} 个知识库。使用 --corpus 名称 或 --all 执行导入。")
        return
    with application_lock(PROCESSED_DIR, CHROMA_DB_DIR):
        if args.confirm_removals:
            from .ingest_service import preview_rebuild, rebuild_selected_corpus

            removed = preview_rebuild(args.corpus)
            if not removed or _confirmed("移除缺卷索引", removed):
                rebuild_selected_corpus(args.corpus, confirmed_removals=removed)
                print(f"{args.corpus} 已重建。")
            return
        for name, paths in grouped.items():
            build = build_corpus_vector_db if args.rebuild else update_corpus_vector_db_incremental
            db, documents, *_ = build(name, file_paths=paths)
            _close_vector_db(db)
            print(f"{name} 已写入 {len(documents)} 个分块。")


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
