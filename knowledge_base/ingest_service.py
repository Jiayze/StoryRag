from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path
from threading import Event
from typing import Any

import retrieval.config as retrieval_config
from core import get_logger
from core.config import CHUNK_OVERLAP, CHUNK_SIZE
from llm import ensure_embedding_key, normalize_deepseek_model
from preprocessing.storage import PROCESSED_DIR
from retrieval import close_vector_db

from .service import (
    DOC_DIR,
    build_corpus_vector_db,
    ensure_corpus_dir,
    ensure_doc_dir,
    get_all_txt_files,
    rebuild_existing_corpus,
    update_corpus_vector_db_incremental,
)

logger = get_logger(__name__)


def ensure_build_runtime() -> None:
    if retrieval_config.embedding_mode() == "api":
        ensure_embedding_key()


def copy_local_files_to_corpus(file_paths: list[str | Path], *, corpus_name: str) -> list[Path]:
    corpus_dir = ensure_corpus_dir(corpus_name, DOC_DIR)
    saved_paths: list[Path] = []
    for source in file_paths:
        source_path = Path(source).resolve()
        if not source_path.is_file():
            continue
        file_path = corpus_dir / source_path.name
        shutil.copy2(source_path, file_path)
        saved_paths.append(file_path)
    return saved_paths


def rebuild_knowledge_base_from_local_files(
    file_paths: list[str | Path],
    *,
    corpus_name: str,
    model: str | None = None,
    progress_callback: Callable[[int, str], None] | None = None,
    cancel_event: Event | None = None,
) -> tuple[list[Path], int]:
    ensure_build_runtime()
    _emit_progress(progress_callback, 1, "正在复制源文件")
    saved_paths = copy_local_files_to_corpus(file_paths, corpus_name=corpus_name)
    if not saved_paths:
        raise ValueError("No valid local txt files were selected for import.")
    _emit_progress(progress_callback, 4, f"已复制 {len(saved_paths)} 个文件，开始构建向量库")
    built_db, _documents = build_corpus_vector_db(
        corpus_name,
        file_paths=saved_paths,
        llm_model=normalize_deepseek_model(model) if model else None,
        progress_callback=progress_callback,
        cancel_event=cancel_event,
    )
    close_vector_db(built_db)  # 没人再用了,留着会把向量库锁到进程结束
    file_count = len(get_all_txt_files(DOC_DIR))
    _emit_progress(progress_callback, 100, "知识库构建完成")
    return saved_paths, file_count


def rebuild_selected_corpus(
    corpus_name: str,
    *,
    model: str | None = None,
    progress_callback: Callable[[int, str], None] | None = None,
    cancel_event: Event | None = None,
) -> int:
    ensure_build_runtime()
    _emit_progress(progress_callback, 1, f"开始重建知识库“{corpus_name}”")
    rebuilt_db, _documents = rebuild_existing_corpus(
        corpus_name,
        llm_model=normalize_deepseek_model(model) if model else None,
        progress_callback=progress_callback,
        cancel_event=cancel_event,
    )
    close_vector_db(rebuilt_db)  # 重建完不关,下一次重建的 rmtree 就会撞上自己刚锁住的库
    _emit_progress(progress_callback, 100, "知识库重建完成")
    return len(get_all_txt_files(DOC_DIR))


def update_corpus_incrementally(
    file_paths: list[str | Path],
    *,
    corpus_name: str,
    model: str | None = None,
    progress_callback: Callable[[int, str], None] | None = None,
    cancel_event: Event | None = None,
) -> dict[str, Any]:
    ensure_build_runtime()
    _emit_progress(progress_callback, 1, "正在复制增量文件")
    saved_paths = copy_local_files_to_corpus(file_paths, corpus_name=corpus_name)
    if not saved_paths:
        raise ValueError("No valid local txt files were selected for incremental update.")
    _emit_progress(progress_callback, 4, f"已复制 {len(saved_paths)} 个文件，开始增量更新")
    updated_db, _documents, stats = update_corpus_vector_db_incremental(
        corpus_name,
        file_paths=saved_paths,
        llm_model=normalize_deepseek_model(model) if model else None,
        progress_callback=progress_callback,
        cancel_event=cancel_event,
    )
    close_vector_db(updated_db)
    stats["saved_files"] = len(saved_paths)
    stats["file_count"] = len(get_all_txt_files(DOC_DIR))
    _emit_progress(progress_callback, 100, "增量更新完成")
    return stats


def preview_incremental_update(file_paths: list[str | Path], *, corpus_name: str) -> dict[str, Any]:
    from preprocessing import load_corpus_result
    from preprocessing.loader import quick_text_signature

    ensure_doc_dir(DOC_DIR)
    existing = load_corpus_result(corpus_name, PROCESSED_DIR)
    existing_by_name = {
        Path(str(document.relative_path).replace("\\", "/")).name: document
        for document in (existing.documents if existing else [])
    }
    added = 0
    updated = 0
    skipped = 0
    estimated_chunks = 0
    for source in file_paths:
        source_path = Path(source).resolve()
        if not source_path.is_file():
            continue
        loaded = quick_text_signature(source_path, source_path.parent)
        existing_doc = existing_by_name.get(source_path.name)
        if existing_doc is None:
            added += 1
            estimated_chunks += _estimate_chunk_count(int(loaded.get("char_count", "0") or 0))
        elif existing_doc.normalized_sha1 == loaded["normalized_sha1"]:
            skipped += 1
        else:
            updated += 1
            estimated_chunks += _estimate_chunk_count(int(loaded.get("char_count", "0") or 0))
    return {
        "added_files": added,
        "updated_files": updated,
        "skipped_files": skipped,
        "estimated_chunks": estimated_chunks,
        "will_call_deepseek": added + updated > 0,
        "will_call_embedding": added + updated > 0,
    }


def _estimate_chunk_count(char_count: int) -> int:
    chunk_size = CHUNK_SIZE
    overlap = CHUNK_OVERLAP
    step = max(chunk_size - overlap, 1)
    if char_count <= 0:
        return 0
    return max(1, (char_count + step - 1) // step)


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
