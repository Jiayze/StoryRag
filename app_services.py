"""Desktop application service entry points."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlsplit

from core import get_logger
from core.config import (
    DEEPSEEK_PREPROCESS_ENABLED,
    DEFAULT_RERANK_ENABLED,
    DEFAULT_TOP_K as DEFAULT_TOP_K,
    EMBEDDING_MODEL_DEFAULT,
    query_enrichment_enabled,
)
from core.http_headers import EXTRA_HEADERS_SETTING
from core.settings import get_settings, get_settings_store
from env_loader import resolve_project_path
from knowledge_base.ingest_service import (
    copy_local_files_to_corpus as copy_local_files_to_corpus,
    ensure_build_runtime as ensure_build_runtime,
    preview_incremental_update as preview_incremental_update,
    preview_rebuild as preview_rebuild,
    rebuild_knowledge_base_from_local_files as rebuild_knowledge_base_from_local_files,
    rebuild_selected_corpus as rebuild_selected_corpus,
    update_corpus_incrementally as update_corpus_incrementally,
)
from knowledge_base.package_service import (
    PACKAGE_MANIFEST_NAME as PACKAGE_MANIFEST_NAME,
    PACKAGE_TYPE as PACKAGE_TYPE,
    PACKAGE_VERSION as PACKAGE_VERSION,
    export_knowledge_package as export_knowledge_package,
    import_knowledge_package as import_knowledge_package,
    inspect_knowledge_package as inspect_knowledge_package,
)
from knowledge_base.volume_service import (
    delete_file_volumes as delete_file_volumes,
    reorder_file_volumes as reorder_file_volumes,
)
from knowledge_base.workspace_service import (
    available_corpus_names as available_corpus_names,
    built_embedding_model as built_embedding_model,
    configured_embedding_model as configured_embedding_model,
    count_indexed_vectors as count_indexed_vectors,
    embedding_model_change_notice as embedding_model_change_notice,
    load_alias_entries as load_alias_entries,
    load_search_scope_catalog as load_search_scope_catalog,
    load_workspace_snapshot as load_workspace_snapshot,
    safe_list_processed_corpora as safe_list_processed_corpora,
    safe_load_processed_manifest as safe_load_processed_manifest,
    save_alias_entries as save_alias_entries,
)
from llm import list_compatible_models, normalize_deepseek_model
from preprocessing.storage import CORPORA_DIRNAME as CORPORA_DIRNAME
from providers.chat import DEFAULT_DEEPSEEK_MODEL, deepseek_api_base
from qa.service import (
    ask_story_question as ask_story_question,
    normalize_top_k as normalize_top_k,
    require_app_client as require_app_client,
    safe_load_vector_db as safe_load_vector_db,
)
from retrieval import COLLECTION_METADATA as COLLECTION_METADATA, embedding_model as embedding_model
from retrieval.config import embedding_api_base, embedding_mode, rerank_api_base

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


RUNTIME_SETTINGS_DEFAULTS = {
    "DEEPSEEK_API_KEY": "",
    "DEEPSEEK_API_BASE": "https://api.deepseek.com",
    "DEEPSEEK_MODEL": DEFAULT_DEEPSEEK_MODEL,
    "SILICONFLOW_API_KEY": "",
    "SILICONFLOW_API_BASE": "https://api.siliconflow.cn/v1",
    "RAG_EMBEDDING_MODEL": EMBEDDING_MODEL_DEFAULT,
    "RAG_EMBEDDING_MODE": "api",
    "RAG_LATE_CHUNKING_MODEL": EMBEDDING_MODEL_DEFAULT,
    "RAG_LATE_CHUNKING_WINDOW_TOKENS": "7000",
    "RAG_LATE_CHUNKING_OVERLAP_TOKENS": "500",
    "RAG_LATE_CHUNKING_CACHE_DIR": "cache/hf/hub",
    "RAG_LATE_CHUNKING_DEVICE": "cpu",
    "RAG_TOP_K": "3",
    "RAG_PREPROCESS_ALLOW_FALLBACK": "false",
    "RAG_QUERY_PREPROCESS_USE_DEEPSEEK": "true",
    "RAG_EXPAND_NEIGHBORS": "true",
    "STORYRAG_SHOW_DEBUG_PANEL": "0",
    EXTRA_HEADERS_SETTING: "",
}


def load_runtime_settings() -> dict[str, str]:
    snapshot = get_settings()
    return {key: snapshot.get(key, default) for key, default in RUNTIME_SETTINGS_DEFAULTS.items()}


def _endpoint_host(url: str) -> str:
    try:
        parsed = urlsplit(url)
        if parsed.scheme not in {"https", "http"} or not parsed.hostname:
            return "未识别地址"
        return parsed.hostname + (f":{parsed.port}" if parsed.port else "")
    except ValueError:
        return "未识别地址"


def data_flow_notice(*, building: bool = False) -> list[str]:
    """Show destinations without exposing credentials, query parameters or request headers."""
    chat = _endpoint_host(deepseek_api_base())
    embeddings = _endpoint_host(embedding_api_base())
    local = embedding_mode() == "late_chunking"
    if building:
        return [
            (f"文档预处理向 {chat} 发送章节及片段" if DEEPSEEK_PREPROCESS_ENABLED else "文档预处理使用本地规则"),
            ("向量编码在本机进行" if local else f"向量编码向 {embeddings} 发送正文分块"),
        ]
    notices = ["查询向量在本机计算" if local else f"向量检索向 {embeddings} 发送检索词"]
    if query_enrichment_enabled():
        notices.append(f"问题分析向 {chat} 发送问题及相关线索")
    if DEFAULT_RERANK_ENABLED:
        notices.append(f"重排向 {_endpoint_host(rerank_api_base())} 发送问题和候选原文")
    return [*notices, f"回答向 {chat} 发送问题、历史、固定及检索片段"]


def load_chat_model_options(
    settings: dict[str, str] | None = None,
    *,
    fetch_from_api: bool = True,
) -> dict[str, Any]:
    active_settings = dict(load_runtime_settings())
    if settings:
        active_settings.update({key: str(value).strip() for key, value in settings.items()})

    raw_configured_model = str(active_settings.get("DEEPSEEK_MODEL") or "").strip()
    configured_model = normalize_deepseek_model(raw_configured_model or DEFAULT_DEEPSEEK_MODEL)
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
    incoming = {key: str(value).strip() for key, value in settings.items() if key in RUNTIME_SETTINGS_DEFAULTS}
    if "RAG_TOP_K" in incoming:
        incoming["RAG_TOP_K"] = str(normalize_top_k(incoming["RAG_TOP_K"]))
    get_settings_store().save(incoming, env_file=resolve_project_path(None, ".env"))
