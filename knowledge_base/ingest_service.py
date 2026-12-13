from __future__ import annotations

import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from threading import Event
from typing import Any

import retrieval.config as retrieval_config
from core import get_logger, raise_if_cancelled
from core.config import CHUNK_OVERLAP, CHUNK_SIZE, DEEPSEEK_PREPROCESS_ENABLED
from llm import ensure_embedding_key, normalize_deepseek_model
from preprocessing.loader import quick_text_signature
from preprocessing.storage import PROCESSED_DIR, corpus_processed_dir, load_corpus_result
from retrieval import close_vector_db
from storage.artifact_store import ArtifactStore

from .service import (
    DOC_DIR,
    build_corpus_vector_db,
    ensure_corpus_dir,
    get_all_txt_files,
    get_corpus_txt_files,
    rebuild_existing_corpus,
    update_corpus_vector_db_incremental,
)
from .transactions import assert_corpus_identity, atomic_copy, checked_child, library_lock, validate_name

logger = get_logger(__name__)


def ensure_build_runtime() -> None:
    if retrieval_config.embedding_mode() == "api":
        ensure_embedding_key()


def _validated_files(file_paths: list[str | Path], corpus_name: str) -> list[Path]:
    assert_corpus_identity(corpus_name, DOC_DIR, PROCESSED_DIR)
    if not file_paths:
        raise ValueError("请先选择 TXT 文件。")
    sources = []
    seen: set[str] = set()
    target = DOC_DIR / corpus_name
    existing = {p.name.casefold(): p.name for p in target.iterdir()} if target.is_dir() else {}
    known = ArtifactStore.read_json(corpus_processed_dir(corpus_name, PROCESSED_DIR) / "manifest.json")
    indexed = {row["relative_path"]: row.get("normalized_sha1") for row in known.get("documents", [])}
    for item in file_paths:
        path = Path(item)
        filename = validate_name(path.name)
        checked_child(target, filename)
        key = filename.casefold()
        if key in seen or existing.get(key, filename) != filename:
            raise ValueError(f"文件名重复或大小写冲突：{filename}")
        if not path.is_file() or path.is_symlink() or path.suffix.lower() != ".txt" or not path.stat().st_size:
            raise ValueError(f"文件不存在、为空或不是普通 TXT：{filename}")
        destination = target / filename
        if destination.exists() and not path.samefile(destination):
            current = quick_text_signature(destination, DOC_DIR)["normalized_sha1"]
            if (current != indexed.get(f"{corpus_name}/{filename}") and
                    current != quick_text_signature(path, path.parent)["normalized_sha1"]):
                raise ValueError(f"同名原文未登记或已在本地修改，请先核对：{filename}")
        seen.add(key)
        sources.append(path.resolve())
    return sources


def copy_local_files_to_corpus(file_paths: list[str | Path], *, corpus_name: str) -> list[Path]:
    """Legacy copy-only helper. Indexed imports always use staging and a transaction."""
    with library_lock(PROCESSED_DIR):
        sources = _validated_files(file_paths, corpus_name)
        corpus_dir = ensure_corpus_dir(corpus_name, DOC_DIR)
        if any((corpus_dir / source.name).exists() for source in sources):
            raise ValueError("复制操作不能覆盖已有文件，请使用增量导入。")
        for source in sources:
            atomic_copy(source, corpus_dir / source.name)
        return [corpus_dir / source.name for source in sources]


def _import_files(file_paths, corpus_name, model, progress_callback, cancel_event, *, incremental):
    with library_lock(PROCESSED_DIR), tempfile.TemporaryDirectory(prefix="storyrag-input-") as stage:
        raise_if_cancelled(cancel_event)
        sources = _validated_files(file_paths, corpus_name)
        ensure_build_runtime()
        _emit_progress(progress_callback, 1, "正在暂存源文件")
        root = Path(stage)
        folder = root / corpus_name
        folder.mkdir()
        staged = []
        for source in sources:
            raise_if_cancelled(cancel_event)
            destination = folder / source.name
            shutil.copy2(source, destination)
            staged.append(destination)
        raise_if_cancelled(cancel_event)
        _emit_progress(progress_callback, 4, f"已暂存 {len(staged)} 个文件，开始构建索引")
        kwargs = dict(
            file_paths=staged, staged_root=root, llm_model=normalize_deepseek_model(model) if model else None,
            progress_callback=progress_callback, cancel_event=cancel_event,
        )
        if incremental or corpus_processed_dir(corpus_name, PROCESSED_DIR).is_dir():
            db, _, stats = update_corpus_vector_db_incremental(corpus_name, **kwargs)
        else:
            db, _ = build_corpus_vector_db(corpus_name, **kwargs)
            stats = {"added_files": len(staged)}
        close_vector_db(db)
        saved = [DOC_DIR / corpus_name / file.name for file in staged]
        stats["saved_files"] = len(saved) - stats.get("skipped_files", 0)
        stats["file_count"] = len(get_all_txt_files(DOC_DIR))
        return saved, stats


def rebuild_knowledge_base_from_local_files(
    file_paths: list[str | Path],
    *,
    corpus_name: str,
    model: str | None = None,
    progress_callback: Callable[[int, str], None] | None = None,
    cancel_event: Event | None = None,
) -> tuple[list[Path], int]:
    saved, stats = _import_files(file_paths, corpus_name, model, progress_callback, cancel_event, incremental=False)
    return saved, stats["file_count"]


def preview_rebuild(corpus_name: str) -> list[str]:
    assert_corpus_identity(corpus_name, DOC_DIR, PROCESSED_DIR)
    result = load_corpus_result(corpus_name, PROCESSED_DIR)
    files = {p.relative_to(DOC_DIR).as_posix() for p in get_corpus_txt_files(corpus_name, DOC_DIR)}
    return sorted(doc.relative_path for doc in result.documents if doc.relative_path not in files) if result else []


def rebuild_selected_corpus(
    corpus_name: str,
    *,
    confirmed_removals: list[str] | None = None,
    model: str | None = None,
    progress_callback: Callable[[int, str], None] | None = None,
    cancel_event: Event | None = None,
) -> int:
    ensure_build_runtime()
    _emit_progress(progress_callback, 1, f"开始重建知识库“{corpus_name}”")
    with library_lock(PROCESSED_DIR):
        if preview_rebuild(corpus_name) != (confirmed_removals or []):
            raise ValueError("待移除的卷已变化，请重新确认重建。")
        rebuilt_db, _documents = rebuild_existing_corpus(
            corpus_name,
            allow_removals=bool(confirmed_removals),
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
    _, stats = _import_files(file_paths, corpus_name, model, progress_callback, cancel_event, incremental=True)
    return stats


def preview_incremental_update(file_paths: list[str | Path], *, corpus_name: str) -> dict[str, Any]:
    sources = _validated_files(file_paths, corpus_name)
    existing = load_corpus_result(corpus_name, PROCESSED_DIR)
    existing_by_path = {doc.relative_path: doc for doc in (existing.documents if existing else [])}
    changes: dict[str, list[str]] = {"added": [], "updated": [], "skipped": []}
    estimated_chunks = 0
    for path in sources:
        loaded = quick_text_signature(path, path.parent)
        if not int(loaded["char_count"]):
            raise ValueError(f"文件不含可索引正文：{path.name}")
        relative = f"{corpus_name}/{path.name}"
        existing_doc = existing_by_path.get(relative)
        if existing_doc is None:
            status = "added"
        elif (existing_doc.normalized_sha1 == loaded["normalized_sha1"] and (DOC_DIR / relative).is_file()
              and quick_text_signature(DOC_DIR / relative, DOC_DIR)["normalized_sha1"] == loaded["normalized_sha1"]):
            status = "skipped"
        else:
            status = "updated"
        changes[status].append(path.name)
        if status != "skipped":
            estimated_chunks += _estimate_chunk_count(int(loaded["char_count"]))
    changed = bool(changes["added"] or changes["updated"])
    return {
        **{f"{key}_files": len(names) for key, names in changes.items()},
        "files": changes,
        "estimated_chunks": estimated_chunks,
        "will_call_deepseek": changed and DEEPSEEK_PREPROCESS_ENABLED,
        "will_call_embedding": changed and retrieval_config.embedding_mode() == "api",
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
