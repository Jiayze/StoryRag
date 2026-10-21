from __future__ import annotations

import json
import shutil
import os
import retrieval.config as retrieval_config
import tempfile
import zipfile
from datetime import datetime, timezone
from threading import Event
from typing import Any, Callable
from pathlib import Path

from knowledge_base import (
    DOC_DIR,
    build_corpus_vector_db,
    ensure_corpus_dir,
    ensure_doc_dir,
    get_all_txt_files,
    get_corpus_txt_files,
    list_available_corpora,
    rebuild_existing_corpus,
    delete_corpus_volumes,
    reorder_corpus_volumes,
    update_corpus_vector_db_incremental,
)
from llm import create_deepseek_client, ensure_embedding_key, list_compatible_models, normalize_deepseek_model
from preprocessing.storage import (
    CORPORA_DIRNAME,
    corpus_processed_dir,
    list_corpora,
    load_aliases,
    load_manifest,
    sanitize_corpus_name,
    save_aliases,
)
from qa import answer_with_evidence, build_followup_payload_options
from retrieval import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DB_DIR,
    COLLECTION_METADATA,
    PROCESSED_DIR,
    close_vector_db,
    embedding_model,
    load_vector_db,
    read_collection_info,
)
from env_loader import resolve_project_path
from core import get_logger
from core.config import CHUNK_OVERLAP, CHUNK_SIZE, DEFAULT_TOP_K, EMBEDDING_MODEL_DEFAULT
from core.http_headers import EXTRA_HEADERS_SETTING

logger = get_logger(__name__)

LEGACY_DEFAULT_CHAT_MODELS = {
    "dsv4pro",
    "ds-v4-pro",
    "deepseek-v4pro",
    "deepseek-v4-pro",
    "dsv4flash",
    "ds-v4-flash",
    "deepseek-v4flash",
    "deepseek-v4-flash",
}

MIN_TOP_K = 1
MAX_TOP_K = 10


def normalize_top_k(value: Any) -> int:
    try:
        parsed = int(str(value).strip())
    except (TypeError, ValueError):
        return DEFAULT_TOP_K
    return max(MIN_TOP_K, min(MAX_TOP_K, parsed))


def require_app_client():
    return create_deepseek_client()


def ensure_build_runtime() -> None:
    if retrieval_config.embedding_mode() == "api":
        ensure_embedding_key()


def safe_load_vector_db():
    try:
        vector_db = load_vector_db()
        return vector_db, int(vector_db._collection.count())
    except Exception:
        return None, 0


def count_indexed_vectors() -> int:
    """打开向量库数一下条数后**立刻关闭**。

    只为了拿个计数就别把客户端留着:Chroma 的共享 System 会一直持有 SQLite /
    HNSW 文件句柄,``del`` / GC 都不释放,Windows 上会让随后的强制重建
    (``shutil.rmtree``)报 WinError 32。GUI 每次刷新工作区都会走这里,
    泄漏一次就等于整个进程生命周期都锁着库。
    """
    vector_db = None
    try:
        vector_db = load_vector_db()
        return int(vector_db._collection.count())
    except Exception:
        return 0
    finally:
        close_vector_db(vector_db)


def safe_load_processed_manifest() -> dict[str, Any]:
    try:
        return load_manifest()
    except Exception:
        return {}


def safe_list_processed_corpora() -> list[dict]:
    try:
        return list_corpora()
    except Exception:
        return []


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
    from knowledge_base.service import _quick_load_text
    from preprocessing import load_corpus_result

    doc_dir = ensure_doc_dir(DOC_DIR)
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
        loaded = _quick_load_text(source_path, source_path.parent)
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


def load_alias_entries(corpus_name: str | None = None) -> dict[str, list[dict]] | list[dict]:
    payload = load_aliases(PROCESSED_DIR)
    if corpus_name is None:
        return payload
    return list(payload.get(corpus_name, []))


def save_alias_entries(corpus_name: str, entries: list[dict]) -> list[dict]:
    cleaned = []
    seen = set()
    for item in entries:
        alias = str(item.get("alias", "")).strip()
        canonical = str(item.get("canonical", "")).strip()
        note = str(item.get("note", "")).strip()
        if not alias or not canonical:
            continue
        key = (alias, canonical)
        if key in seen:
            continue
        seen.add(key)
        cleaned.append({"alias": alias, "canonical": canonical, "note": note})
    payload = load_aliases(PROCESSED_DIR)
    payload[corpus_name] = cleaned
    save_aliases(payload, PROCESSED_DIR)
    return cleaned


def available_corpus_names() -> list[str]:
    names = set(list_available_corpora())
    for item in safe_list_processed_corpora():
        corpus_name = str(item.get("corpus_name", "")).strip()
        if corpus_name:
            names.add(corpus_name)
    return sorted(names)


def load_search_scope_catalog() -> dict[str, dict[str, Any]]:
    catalog: dict[str, dict[str, Any]] = {}
    for corpus in safe_list_processed_corpora():
        corpus_name = str(corpus.get("corpus_name", "")).strip()
        if not corpus_name:
            continue
        storage_name = str(corpus.get("storage_name") or sanitize_corpus_name(corpus_name))
        volumes = _load_corpus_volumes(corpus_name, storage_name)
        catalog[corpus_name] = {
            "corpus_name": corpus_name,
            "storage_name": storage_name,
            "volumes": volumes,
            "has_unlabeled_chunks": any(volume.get("volume_index") is None for volume in volumes),
        }
    return catalog


def _load_corpus_volumes(corpus_name: str, storage_name: str | None = None) -> list[dict[str, Any]]:
    safe_name = storage_name or sanitize_corpus_name(corpus_name)
    manifest_path = PROCESSED_DIR / CORPORA_DIRNAME / safe_name / "manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            managed = manifest.get("volumes")
            if isinstance(managed, list) and managed:
                chunk_counts: dict[str, int] = {}
                chunks_path = manifest_path.with_name("chunks.jsonl")
                if chunks_path.exists():
                    for line in chunks_path.read_text(encoding="utf-8").splitlines():
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
                        volume_id = str(metadata.get("volume_id") or "").strip()
                        if volume_id:
                            chunk_counts[volume_id] = chunk_counts.get(volume_id, 0) + 1
                return [
                    {
                        "volume_id": str(volume.get("volume_id") or ""),
                        "volume_label": str(volume.get("volume_label") or ""),
                        "volume_index": int(volume.get("volume_index", 0) or 0),
                        "chunk_count": chunk_counts.get(str(volume.get("volume_id") or ""), 0),
                    }
                    for volume in sorted(managed, key=lambda item: int(item.get("volume_index", 0) or 0))
                    if str(volume.get("volume_id") or "").strip()
                ]
        except Exception:
            logger.warning("Unable to read managed volumes for corpus '%s'.", corpus_name, exc_info=True)
    chunks_path = PROCESSED_DIR / CORPORA_DIRNAME / safe_name / "chunks.jsonl"
    volumes: dict[int, dict[str, Any]] = {}
    unlabeled_count = 0
    if not chunks_path.exists():
        return []
    with chunks_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
            raw_index = row.get("volume_index", metadata.get("volume_index"))
            label = str(row.get("volume_label") or metadata.get("volume_label") or "").strip()
            try:
                volume_index = int(raw_index)
            except Exception:
                unlabeled_count += 1
                continue
            record = volumes.setdefault(
                volume_index,
                {"volume_index": volume_index, "volume_label": label or f"第{volume_index}卷", "chunk_count": 0},
            )
            record["chunk_count"] = int(record.get("chunk_count", 0)) + 1
            if label and not record.get("volume_label"):
                record["volume_label"] = label
    result = sorted(volumes.values(), key=lambda item: int(item.get("volume_index", 0)))
    if unlabeled_count:
        result.append({"volume_index": None, "volume_label": "未标卷内容", "chunk_count": unlabeled_count})
    return result


def reorder_file_volumes(corpus_name: str, volume_ids: list[str]) -> list[dict[str, Any]]:
    return reorder_corpus_volumes(corpus_name, volume_ids)


def delete_file_volumes(corpus_name: str, volume_ids: list[str]) -> dict[str, Any]:
    return delete_corpus_volumes(corpus_name, volume_ids)


def load_workspace_snapshot() -> dict[str, Any]:
    manifest = safe_load_processed_manifest()
    corpora = safe_list_processed_corpora()
    indexed_files = get_all_txt_files(DOC_DIR)
    vector_chunk_count = count_indexed_vectors()
    return {
        "manifest": manifest,
        "corpora": corpora,
        "indexed_file_count": len(indexed_files),
        "vector_chunk_count": vector_chunk_count,
        "doc_dir": str(ensure_doc_dir(DOC_DIR)),
        "scope_catalog": load_search_scope_catalog(),
    }


def load_runtime_settings() -> dict[str, str]:
    return {
        "DEEPSEEK_API_KEY": os.getenv("DEEPSEEK_API_KEY", ""),
        "DEEPSEEK_API_BASE": os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com"),
        "DEEPSEEK_MODEL": os.getenv("DEEPSEEK_MODEL", "dsv4pro"),
        "SILICONFLOW_API_KEY": os.getenv("SILICONFLOW_API_KEY", ""),
        "SILICONFLOW_API_BASE": os.getenv("SILICONFLOW_API_BASE", "https://api.siliconflow.cn/v1"),
        "RAG_EMBEDDING_MODEL": os.getenv("RAG_EMBEDDING_MODEL", "BAAI/bge-m3"),
        "RAG_EMBEDDING_MODE": os.getenv("RAG_EMBEDDING_MODE", "api"),
        "RAG_LATE_CHUNKING_MODEL": os.getenv("RAG_LATE_CHUNKING_MODEL", "BAAI/bge-m3"),
        "RAG_LATE_CHUNKING_WINDOW_TOKENS": os.getenv("RAG_LATE_CHUNKING_WINDOW_TOKENS", "7000"),
        "RAG_LATE_CHUNKING_OVERLAP_TOKENS": os.getenv("RAG_LATE_CHUNKING_OVERLAP_TOKENS", "500"),
        "RAG_LATE_CHUNKING_CACHE_DIR": os.getenv("RAG_LATE_CHUNKING_CACHE_DIR", "cache/hf/hub"),
        "RAG_LATE_CHUNKING_DEVICE": os.getenv("RAG_LATE_CHUNKING_DEVICE", "cpu"),
        "RAG_TOP_K": os.getenv("RAG_TOP_K", str(DEFAULT_TOP_K)),
        "RAG_PREPROCESS_ALLOW_FALLBACK": os.getenv("RAG_PREPROCESS_ALLOW_FALLBACK", "false"),
        "RAG_QUERY_PREPROCESS_USE_DEEPSEEK": os.getenv("RAG_QUERY_PREPROCESS_USE_DEEPSEEK", "true"),
        "STORYRAG_SHOW_DEBUG_PANEL": os.getenv("STORYRAG_SHOW_DEBUG_PANEL", "0"),
        EXTRA_HEADERS_SETTING: os.getenv(EXTRA_HEADERS_SETTING, ""),
    }


def load_chat_model_options(
    settings: dict[str, str] | None = None,
    *,
    fetch_from_api: bool = True,
) -> dict[str, Any]:
    active_settings = dict(load_runtime_settings())
    if settings:
        active_settings.update({key: str(value).strip() for key, value in settings.items()})

    raw_configured_model = str(active_settings.get("DEEPSEEK_MODEL") or "").strip()
    configured_model = normalize_deepseek_model(raw_configured_model or "deepseek-v4-pro")
    api_models: list[str] = []
    error = ""
    if fetch_from_api and active_settings.get("DEEPSEEK_API_KEY"):
        try:
            api_models = list_compatible_models(
                api_key=active_settings.get("DEEPSEEK_API_KEY"),
                base_url=active_settings.get("DEEPSEEK_API_BASE") or "https://api.deepseek.com",
            )
        except Exception as exc:
            error = str(exc)
            logger.warning("Failed to load model list from configured API: %s", exc)
    api_models = sorted(set(api_models), key=str.lower)

    options: list[dict[str, str]] = []
    seen: set[str] = set()

    def add_option(value: str) -> None:
        model_id = normalize_deepseek_model(value)
        if not model_id or model_id in seen:
            return
        seen.add(model_id)
        options.append({"label": model_id, "value": model_id})

    if api_models and raw_configured_model and raw_configured_model.lower() not in LEGACY_DEFAULT_CHAT_MODELS:
        add_option(configured_model)
    if not api_models:
        add_option(configured_model)
    for model_id in api_models:
        add_option(model_id)

    return {
        "options": options,
        "source": "api" if api_models else "configured",
        "error": error,
    }


def save_runtime_settings(settings: dict[str, str]) -> None:
    allowed = {
        "DEEPSEEK_API_KEY",
        "DEEPSEEK_API_BASE",
        "DEEPSEEK_MODEL",
        "SILICONFLOW_API_KEY",
        "SILICONFLOW_API_BASE",
        "RAG_EMBEDDING_MODEL",
        "RAG_EMBEDDING_MODE",
        "RAG_LATE_CHUNKING_MODEL",
        "RAG_LATE_CHUNKING_WINDOW_TOKENS",
        "RAG_LATE_CHUNKING_OVERLAP_TOKENS",
        "RAG_LATE_CHUNKING_CACHE_DIR",
        "RAG_LATE_CHUNKING_DEVICE",
        "RAG_TOP_K",
        "RAG_PREPROCESS_ALLOW_FALLBACK",
        "RAG_QUERY_PREPROCESS_USE_DEEPSEEK",
        "STORYRAG_SHOW_DEBUG_PANEL",
        EXTRA_HEADERS_SETTING,
    }
    env_path = resolve_project_path(None, ".env")
    existing_lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
    incoming = {key: str(value).strip() for key, value in settings.items() if key in allowed}
    if "RAG_TOP_K" in incoming:
        incoming["RAG_TOP_K"] = str(normalize_top_k(incoming["RAG_TOP_K"]))
    written: set[str] = set()
    output: list[str] = []
    for line in existing_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in line:
            output.append(line)
            continue
        key = line.split("=", 1)[0].strip()
        if key in incoming:
            output.append(f"{key}={incoming[key]}")
            os.environ[key] = incoming[key]
            written.add(key)
        else:
            output.append(line)
    for key, value in incoming.items():
        if key not in written:
            output.append(f"{key}={value}")
            os.environ[key] = value
    env_path.write_text("\n".join(output).rstrip() + "\n", encoding="utf-8")
    _apply_runtime_settings(incoming)


def _apply_runtime_settings(settings: dict[str, str]) -> None:
    # 凭证/接口地址/模型名已在各自模块按调用实时读取(见 llm/client.py、
    # retrieval/config.py),这里只需同步 embedding 模型名相关的派生常量。
    if "RAG_EMBEDDING_MODEL" not in settings:
        return
    # 空值也必须同步:用户"先保存过 model-A、再清空输入框保存"时,若在这里跳过,
    # 进程内会继续用陈旧的 model-A,而**下一个进程**实际生效的是默认模型 ——
    # 于是"清空后要不要提醒重建"的判断会依赖进程,静默漏提醒。
    embedding_model = str(settings.get("RAG_EMBEDDING_MODEL") or "").strip() or EMBEDDING_MODEL_DEFAULT
    retrieval_config.EMBEDDING_MODEL = embedding_model
    retrieval_config.COLLECTION_METADATA["embedding_model"] = embedding_model


def configured_embedding_model() -> str:
    """当前配置里的 embedding 模型名(会随保存设置立刻变化)。"""
    return str(COLLECTION_METADATA.get("embedding_model", "") or "").strip()


def built_embedding_model() -> str:
    """向量库里真实使用的 embedding 模型名(建库时写入)。

    读不到集合元数据时回退到当前配置值(等于退回"标签当事实");此时
    :func:`retrieval.vectorstore.read_collection_info` 会打 warning 说明发生了回退,
    不会静默。
    """
    recorded = read_collection_info().embedding_model
    return recorded or configured_embedding_model()


def embedding_model_change_notice(new_model: str) -> str:
    """保存设置后判断是否需要提醒重建向量库;需要时返回文案,否则返回空串。

    只在"库里已经有向量、且记录的模型与新配置不同"时提醒 —— 此时查询向量由新
    模型计算、和库里的旧向量比对,同维度会静默失真,不同维度会直接报错。

    ``new_model`` 为空(用户清空了模型输入框)时按**实际生效的模型**判断:
    空值会回退到默认模型,而"回退成默认模型"同样可能和库里的模型不一致,
    不能因为输入框是空的就不提醒。
    """
    new_model = str(new_model or "").strip() or embedding_model()
    if not new_model:
        return ""
    info = read_collection_info()
    if not info.available or info.vector_count <= 0:
        return ""
    if not info.embedding_model or info.embedding_model == new_model:
        return ""
    return (
        f"向量库当前是用「{info.embedding_model}」建立的(共 {info.vector_count} 条向量),"
        f"而新配置是「{new_model}」。\n\n"
        "已有的向量不会自动重算:\n"
        "  · 提问时会用新模型计算查询向量,却和旧模型的向量比相似度,结果可能严重失真;\n"
        "  · 两个模型维度不同时,提问会直接报维度错误;\n"
        "  · 导出的建库包会按旧模型标注,导入到别处时校验依据也会跟着错。\n\n"
        "请点击「强制重建」重新建库,让向量与新模型一致。"
    )


PACKAGE_MANIFEST_NAME = "storyrag_package_manifest.json"
PACKAGE_TYPE = "storyrag_kb_package"
PACKAGE_VERSION = 1


def _embedding_signature(metadata: dict[str, Any]) -> dict[str, Any]:
    """旧库和旧建库包未记录的编码方式按原来的 API 路径解释。"""
    return {
        "embedding_model": str(metadata.get("embedding_model") or "").strip(),
        "embedding_mode": str(metadata.get("embedding_mode") or "api").strip(),
        "embedding_pooling": str(metadata.get("embedding_pooling") or "provider").strip(),
        "late_chunking_window_tokens": int(metadata.get("late_chunking_window_tokens") or 0),
        "late_chunking_overlap_tokens": int(metadata.get("late_chunking_overlap_tokens") or 0),
    }


def _collection_embedding_signature(info) -> dict[str, Any]:
    return _embedding_signature({
        "embedding_model": info.embedding_model,
        "embedding_mode": info.embedding_mode,
        "embedding_pooling": info.embedding_pooling,
        "late_chunking_window_tokens": info.late_chunking_window_tokens,
        "late_chunking_overlap_tokens": info.late_chunking_overlap_tokens,
    })


def _built_embedding_signature() -> dict[str, Any]:
    """复制向量时依据持久化记录,不能让当前设置改写来源标签。"""
    info = read_collection_info()
    if info.available:
        return _collection_embedding_signature(info)
    return _embedding_signature(retrieval_config.embedding_collection_metadata())


def export_knowledge_package(target_zip_path: str | Path, corpus_names: list[str] | None = None) -> dict[str, Any]:
    target_path = Path(target_zip_path).resolve()
    target_path.parent.mkdir(parents=True, exist_ok=True)

    manifest = safe_load_processed_manifest()
    corpora = _selected_corpora_for_package(corpus_names)
    if not corpora:
        raise ValueError("No processed corpora are available to export.")
    if not Path(CHROMA_DB_DIR).exists():
        raise ValueError("Chroma DB directory does not exist. Build the knowledge base first.")

    vector_db = load_vector_db()
    try:
        vector_counts = _validate_vector_counts(vector_db, corpora, source_label="Current workspace")
    finally:
        close_vector_db(vector_db)

    package_manifest = {
        "package_type": PACKAGE_TYPE,
        "package_version": PACKAGE_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "app_name": "StoryRAG",
        "corpora": corpora,
        **_built_embedding_signature(),
        "chroma_collection": CHROMA_COLLECTION_NAME,
        "source_paths": {
            "docs": str(DOC_DIR),
            "processed": str(PROCESSED_DIR),
            "chroma_db": str(CHROMA_DB_DIR),
        },
        "stats": {
            "document_count": sum(int(item.get("document_count", 0) or 0) for item in corpora),
            "chunk_count": sum(int(item.get("chunk_count", 0) or 0) for item in corpora),
            "relation_count": sum(int(item.get("relation_count", 0) or 0) for item in corpora),
            "global_chunk_count": int(manifest.get("chunk_count", 0) or 0),
            "vector_count": sum(vector_counts.values()),
        },
    }

    with zipfile.ZipFile(target_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(PACKAGE_MANIFEST_NAME, json.dumps(package_manifest, ensure_ascii=False, indent=2))
        _write_selected_docs_to_zip(archive, corpora)
        _write_selected_processed_to_zip(archive, corpora)
        aliases_path = PROCESSED_DIR / "aliases.json"
        if aliases_path.exists():
            archive.write(aliases_path, "processed/aliases.json")
        _write_directory_to_zip(archive, Path(CHROMA_DB_DIR), "chroma_db")

    return {
        "path": str(target_path),
        "corpus_count": len(corpora),
        "document_count": package_manifest["stats"]["document_count"],
        "chunk_count": package_manifest["stats"]["chunk_count"],
    }


def inspect_knowledge_package(zip_path: str | Path) -> dict[str, Any]:
    path = Path(zip_path).resolve()
    payload = _read_package_manifest(path)
    corpora = payload.get("corpora", []) if isinstance(payload.get("corpora"), list) else []
    local_names = set(available_corpus_names())
    names = [str(item.get("corpus_name", "")).strip() for item in corpora if isinstance(item, dict)]
    conflicts = sorted(name for name in names if name and name in local_names)
    package_signature = _embedding_signature(payload)
    local_signature = _built_embedding_signature()
    return {
        "path": str(path),
        "manifest": payload,
        "corpora": corpora,
        "corpus_names": names,
        "conflicts": conflicts,
        **package_signature,
        "local_embedding_signature": local_signature,
        # 与本机对比时用"库里真实建库用的模型",而不是可能已经过期的配置标签
        "local_embedding_model": local_signature["embedding_model"],
        "configured_embedding_model": configured_embedding_model(),
    }


def import_knowledge_package(zip_path: str | Path, *, overwrite_corpora: bool = False) -> dict[str, Any]:
    info = inspect_knowledge_package(zip_path)
    package_model = str(info.get("embedding_model") or "").strip()
    local_model = str(info.get("local_embedding_model") or "").strip()
    if package_model and local_model and package_model != local_model:
        raise ValueError(
            f"Embedding model mismatch: package uses '{package_model}', current app uses '{local_model}'. "
            "Please use the same embedding model or rebuild the imported corpus."
        )
    package_signature = _embedding_signature(info)
    local_signature = info.get("local_embedding_signature") or _embedding_signature({
        "embedding_model": local_model,
    })
    encoding_keys = (
        "embedding_mode",
        "embedding_pooling",
        "late_chunking_window_tokens",
        "late_chunking_overlap_tokens",
    )
    mismatches = [key for key in encoding_keys if package_signature[key] != local_signature[key]]
    if mismatches:
        details = ", ".join(
            f"{key}: package={package_signature[key]!r}, local={local_signature[key]!r}"
            for key in mismatches
        )
        raise ValueError(
            f"Embedding configuration mismatch ({details}). "
            "Please use the same encoding configuration or rebuild the imported corpus."
        )
    conflicts = list(info.get("conflicts", []))
    if conflicts and not overwrite_corpora:
        raise ValueError(f"Package conflicts with existing corpora: {', '.join(conflicts)}")

    zip_path = Path(zip_path).resolve()
    with tempfile.TemporaryDirectory(prefix="storyrag_import_") as tmp:
        temp_dir = Path(tmp)
        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(temp_dir)

        corpora = [item for item in info.get("corpora", []) if isinstance(item, dict)]
        corpus_names = [str(item.get("corpus_name", "")).strip() for item in corpora if str(item.get("corpus_name", "")).strip()]
        if not corpus_names:
            raise ValueError("Package contains no valid corpora.")

        _validate_imported_artifacts(temp_dir, corpora)
        package_collection = read_collection_info(temp_dir / "chroma_db")
        if package_collection.available and _collection_embedding_signature(package_collection) != package_signature:
            raise ValueError("Package embedding metadata does not match its stored vector collection.")
        imported_payloads = _load_validated_import_payloads(temp_dir / "chroma_db", corpora)
        local_db = load_vector_db()
        rollback_dir = temp_dir / "rollback"
        rollback_dir.mkdir(parents=True, exist_ok=True)
        rollback_payloads = _snapshot_local_corpora(local_db, corpus_names, rollback_dir)
        aliases_before = load_aliases(PROCESSED_DIR)
        try:
            for corpus_name in corpus_names:
                _delete_local_corpus(local_db, corpus_name)

            _upsert_chroma_payloads(local_db, imported_payloads)
            _copy_imported_docs(temp_dir, corpus_names)
            _copy_imported_processed(temp_dir, corpora)
            _merge_imported_aliases(temp_dir, corpus_names)
            _rewrite_global_processed_manifest()
            _validate_vector_counts(local_db, corpora, source_label="Imported workspace")
        except Exception:
            logger.exception("Knowledge package import failed; rolling back local corpora.")
            _restore_local_corpora(
                local_db,
                corpus_names,
                rollback_dir,
                rollback_payloads,
                aliases_before,
            )
            raise
        finally:
            close_vector_db(local_db)

    return {"corpus_names": corpus_names, "corpus_count": len(corpus_names), "conflicts": conflicts}


def _selected_corpora_for_package(corpus_names: list[str] | None) -> list[dict[str, Any]]:
    selected = {name.strip() for name in (corpus_names or []) if str(name).strip()}
    corpora = []
    for item in safe_list_processed_corpora():
        corpus_name = str(item.get("corpus_name", "")).strip()
        if not corpus_name:
            continue
        if selected and corpus_name not in selected:
            continue
        corpora.append(dict(item))
    return corpora


def _write_selected_docs_to_zip(archive: zipfile.ZipFile, corpora: list[dict[str, Any]]) -> None:
    names = {str(item.get("corpus_name", "")).strip() for item in corpora if str(item.get("corpus_name", "")).strip()}
    for corpus_name in names:
        corpus_dir = DOC_DIR / corpus_name
        if corpus_dir.exists():
            _write_directory_to_zip(archive, corpus_dir, f"docs/{corpus_name}")
    for path in get_all_txt_files(DOC_DIR):
        try:
            relative = path.relative_to(DOC_DIR)
        except Exception:
            continue
        if relative.parts and relative.parts[0] in names:
            continue
        # Legacy root-level docs are only exported if their processed manifest names them.
        for corpus in corpora:
            for doc in corpus.get("documents", []) or []:
                if isinstance(doc, dict) and doc.get("relative_path") == str(relative).replace("\\", "/"):
                    archive.write(path, f"docs/{relative.as_posix()}")


def _write_selected_processed_to_zip(archive: zipfile.ZipFile, corpora: list[dict[str, Any]]) -> None:
    manifest_path = PROCESSED_DIR / "manifest.json"
    if manifest_path.exists():
        archive.write(manifest_path, "processed/manifest.json")
    for corpus in corpora:
        storage_name = str(corpus.get("storage_name") or sanitize_corpus_name(str(corpus.get("corpus_name", ""))))
        corpus_dir = PROCESSED_DIR / CORPORA_DIRNAME / storage_name
        if corpus_dir.exists():
            _write_directory_to_zip(archive, corpus_dir, f"processed/{CORPORA_DIRNAME}/{storage_name}")


def _write_directory_to_zip(archive: zipfile.ZipFile, source_dir: Path, prefix: str) -> None:
    source_dir = Path(source_dir)
    if not source_dir.exists():
        return
    for path in source_dir.rglob("*"):
        if path.is_file():
            archive.write(path, f"{prefix}/{path.relative_to(source_dir).as_posix()}")


def _read_package_manifest(zip_path: Path) -> dict[str, Any]:
    if not zip_path.exists():
        raise FileNotFoundError(zip_path)
    try:
        with zipfile.ZipFile(zip_path, "r") as archive:
            with archive.open(PACKAGE_MANIFEST_NAME) as handle:
                payload = json.loads(handle.read().decode("utf-8"))
    except KeyError as exc:
        raise ValueError("This is not a StoryRAG knowledge package: missing package manifest.") from exc
    except zipfile.BadZipFile as exc:
        raise ValueError("Invalid zip file.") from exc
    if not isinstance(payload, dict) or payload.get("package_type") != PACKAGE_TYPE:
        raise ValueError("This is not a StoryRAG knowledge package.")
    return payload


def _expected_chunk_count(corpus: dict[str, Any]) -> int:
    corpus_name = str(corpus.get("corpus_name", "")).strip() or "<unnamed>"
    try:
        count = int(corpus.get("chunk_count", 0) or 0)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid chunk_count for corpus '{corpus_name}'.") from exc
    if count <= 0:
        raise ValueError(f"Corpus '{corpus_name}' has no processed chunks.")
    return count


def _validate_vector_counts(vector_db, corpora: list[dict[str, Any]], *, source_label: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    mismatches: list[str] = []
    for corpus in corpora:
        corpus_name = str(corpus.get("corpus_name", "")).strip()
        if not corpus_name:
            mismatches.append("<unnamed>: missing corpus_name")
            continue
        expected = _expected_chunk_count(corpus)
        payload = vector_db._collection.get(where={"corpus_name": corpus_name}, include=[])
        actual = len(payload.get("ids", []) if isinstance(payload, dict) else [])
        counts[corpus_name] = actual
        if actual != expected:
            mismatches.append(f"{corpus_name}: processed={expected}, vectors={actual}")
    if mismatches:
        raise ValueError(f"{source_label} is incomplete: " + "; ".join(mismatches))
    return counts


def _load_validated_import_payloads(
    imported_chroma_dir: Path,
    corpora: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    if not imported_chroma_dir.exists():
        raise ValueError("Package does not contain chroma_db.")
    imported_db = load_vector_db(str(imported_chroma_dir))
    payloads: dict[str, dict[str, Any]] = {}
    try:
        _validate_vector_counts(imported_db, corpora, source_label="Knowledge package")
        for corpus in corpora:
            corpus_name = str(corpus.get("corpus_name", "")).strip()
            expected = _expected_chunk_count(corpus)
            payload = imported_db._collection.get(
                where={"corpus_name": corpus_name},
                include=["documents", "metadatas", "embeddings"],
            )
            normalized = _normalize_chroma_payload(payload)
            lengths = {
                "ids": len(normalized["ids"]),
                "documents": len(normalized["documents"]),
                "metadatas": len(normalized["metadatas"]),
                "embeddings": len(normalized["embeddings"]),
            }
            if any(count != expected for count in lengths.values()):
                details = ", ".join(f"{key}={value}" for key, value in lengths.items())
                raise ValueError(
                    f"Knowledge package corpus '{corpus_name}' is incomplete: "
                    f"expected={expected}, {details}."
                )
            payloads[corpus_name] = normalized
    finally:
        close_vector_db(imported_db)
    return payloads


def _normalize_chroma_payload(payload: dict[str, Any] | None) -> dict[str, list[Any]]:
    source = payload if isinstance(payload, dict) else {}
    embeddings = source.get("embeddings", None)
    if hasattr(embeddings, "tolist"):
        embeddings = embeddings.tolist()
    return {
        "ids": list(source.get("ids", []) or []),
        "documents": list(source.get("documents", []) or []),
        "metadatas": list(source.get("metadatas", []) or []),
        "embeddings": list(embeddings or []),
    }


def _validate_imported_artifacts(temp_dir: Path, corpora: list[dict[str, Any]]) -> None:
    imported_docs = temp_dir / "docs"
    imported_processed = temp_dir / "processed" / CORPORA_DIRNAME
    problems: list[str] = []
    for corpus in corpora:
        corpus_name = str(corpus.get("corpus_name", "")).strip()
        storage_name = str(corpus.get("storage_name") or sanitize_corpus_name(corpus_name))
        expected = _expected_chunk_count(corpus)
        corpus_dir = imported_processed / storage_name
        chunks_path = corpus_dir / "chunks.jsonl"
        if not chunks_path.is_file():
            problems.append(f"{corpus_name}: missing processed chunks.jsonl")
        else:
            with chunks_path.open("r", encoding="utf-8") as handle:
                actual_chunks = sum(1 for line in handle if line.strip())
            if actual_chunks != expected:
                problems.append(
                    f"{corpus_name}: processed manifest={expected}, chunks.jsonl={actual_chunks}"
                )
        for document in corpus.get("documents", []) or []:
            if not isinstance(document, dict):
                continue
            relative = Path(str(document.get("relative_path", "")).replace("/", os.sep))
            if not relative.parts or relative.is_absolute() or ".." in relative.parts:
                problems.append(f"{corpus_name}: invalid document path '{relative}'")
                continue
            if not (imported_docs / relative).is_file():
                problems.append(f"{corpus_name}: missing source document '{relative.as_posix()}'")
    if problems:
        raise ValueError("Knowledge package files are incomplete: " + "; ".join(problems))


def _upsert_chroma_payloads(local_db, payloads: dict[str, dict[str, list[Any]]]) -> None:
    for corpus_name, payload in payloads.items():
        if not payload["ids"]:
            raise ValueError(f"Cannot import corpus '{corpus_name}' without vectors.")
        local_db._collection.upsert(
            ids=payload["ids"],
            documents=payload["documents"],
            metadatas=payload["metadatas"],
            embeddings=payload["embeddings"],
        )


def _snapshot_local_corpora(local_db, corpus_names: list[str], rollback_dir: Path) -> dict[str, dict[str, list[Any]]]:
    payloads: dict[str, dict[str, list[Any]]] = {}
    docs_root = rollback_dir / "docs"
    processed_root = rollback_dir / "processed"
    for corpus_name in corpus_names:
        payload = local_db._collection.get(
            where={"corpus_name": corpus_name},
            include=["documents", "metadatas", "embeddings"],
        )
        payloads[corpus_name] = _normalize_chroma_payload(payload)

        source_docs = DOC_DIR / corpus_name
        if source_docs.exists():
            shutil.copytree(source_docs, docs_root / corpus_name)

        source_processed = corpus_processed_dir(corpus_name, PROCESSED_DIR)
        if source_processed.exists():
            shutil.copytree(
                source_processed,
                processed_root / sanitize_corpus_name(corpus_name),
            )
    return payloads


def _restore_local_corpora(
    local_db,
    corpus_names: list[str],
    rollback_dir: Path,
    payloads: dict[str, dict[str, list[Any]]],
    aliases_before: dict[str, Any],
) -> None:
    try:
        for corpus_name in corpus_names:
            _delete_local_corpus(local_db, corpus_name)
        _upsert_chroma_payloads(
            local_db,
            {name: payload for name, payload in payloads.items() if payload["ids"]},
        )

        docs_root = rollback_dir / "docs"
        processed_root = rollback_dir / "processed"
        for corpus_name in corpus_names:
            source_docs = docs_root / corpus_name
            if source_docs.exists():
                shutil.copytree(source_docs, DOC_DIR / corpus_name)

            storage_name = sanitize_corpus_name(corpus_name)
            source_processed = processed_root / storage_name
            if source_processed.exists():
                shutil.copytree(
                    source_processed,
                    PROCESSED_DIR / CORPORA_DIRNAME / storage_name,
                )
        save_aliases(aliases_before, PROCESSED_DIR)
        _rewrite_global_processed_manifest()
    except Exception:
        logger.critical("Knowledge package rollback failed.", exc_info=True)
        raise


def _delete_local_corpus(vector_db, corpus_name: str) -> None:
    try:
        existing = vector_db._collection.get(where={"corpus_name": corpus_name}, include=[])
        ids = existing.get("ids", []) if isinstance(existing, dict) else []
        if ids:
            vector_db.delete(ids=ids)
    except Exception:
        logger.warning("删除语料 %r 的向量记录失败,继续清理本地文件", corpus_name, exc_info=True)
    corpus_dir = DOC_DIR / corpus_name
    if corpus_dir.exists():
        shutil.rmtree(corpus_dir)
    processed_dir = corpus_processed_dir(corpus_name, PROCESSED_DIR)
    if processed_dir.exists():
        shutil.rmtree(processed_dir)


def _copy_imported_docs(temp_dir: Path, corpus_names: list[str]) -> None:
    imported_docs = temp_dir / "docs"
    if not imported_docs.exists():
        return
    ensure_doc_dir(DOC_DIR)
    for source in imported_docs.rglob("*"):
        if not source.is_file():
            continue
        relative = source.relative_to(imported_docs)
        target = DOC_DIR / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def _copy_imported_processed(temp_dir: Path, corpora: list[dict[str, Any]]) -> None:
    imported_root = temp_dir / "processed" / CORPORA_DIRNAME
    if not imported_root.exists():
        return
    target_root = PROCESSED_DIR / CORPORA_DIRNAME
    target_root.mkdir(parents=True, exist_ok=True)
    for corpus in corpora:
        corpus_name = str(corpus.get("corpus_name", "")).strip()
        storage_name = str(corpus.get("storage_name") or sanitize_corpus_name(corpus_name))
        source = imported_root / storage_name
        target = target_root / storage_name
        if source.exists():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(source, target)


def _merge_imported_aliases(temp_dir: Path, corpus_names: list[str]) -> None:
    aliases_path = temp_dir / "processed" / "aliases.json"
    if not aliases_path.exists():
        return
    try:
        imported = json.loads(aliases_path.read_text(encoding="utf-8"))
    except Exception:
        return
    if not isinstance(imported, dict):
        return
    current = load_aliases(PROCESSED_DIR)
    for corpus_name in corpus_names:
        if corpus_name in imported:
            current[corpus_name] = imported.get(corpus_name, [])
    save_aliases(current, PROCESSED_DIR)


def _rewrite_global_processed_manifest() -> None:
    from preprocessing.storage import _write_global_index

    _write_global_index(PROCESSED_DIR)


def ask_story_question(
    *,
    question: str,
    corpus_names: list[str] | None = None,
    search_scope: dict[str, Any] | None = None,
    question_history: list[dict[str, str] | str] | None = None,
    selected_contexts: list[dict] | None = None,
    model: str | None = None,
    top_k: int | None = None,
    client=None,
    vector_db=None,
) -> dict[str, Any]:
    active_model = normalize_deepseek_model(model) if model else None
    active_client = client or require_app_client()
    active_vector_db = vector_db
    opened_here = False
    if active_vector_db is None:
        active_vector_db, _ = safe_load_vector_db()
        opened_here = True
    if active_vector_db is None:
        raise RuntimeError("Vector DB is not available. Build or load a corpus first.")

    try:
        retrieval_result, validated_res = answer_with_evidence(
            client=active_client,
            vector_db=active_vector_db,
            question=question,
            corpus_names=corpus_names,
            search_scope=search_scope,
            question_history=question_history,
            selected_contexts=selected_contexts,
            model=active_model,
            top_k=normalize_top_k(top_k if top_k is not None else os.getenv("RAG_TOP_K", str(DEFAULT_TOP_K))),
        )
    finally:
        # 自己开的客户端自己关:不关就等于每次提问都把向量库锁死在进程里。
        if opened_here:
            close_vector_db(active_vector_db)
    return {
        "retrieval_result": retrieval_result,
        "validated_response": validated_res,
        "followup_context_options": build_followup_payload_options(retrieval_result),
    }
