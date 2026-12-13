from __future__ import annotations

from typing import Any

from preprocessing.schema import profile_summary
from preprocessing.storage import list_corpora, load_aliases, load_manifest, sanitize_corpus_name, save_aliases
from retrieval import CHROMA_DB_DIR, PROCESSED_DIR, embedding_model, read_collection_info
from storage.artifact_store import ArtifactStore

from .service import DOC_DIR, ensure_doc_dir, get_all_txt_files, list_available_corpora
from .transactions import library_lock


def count_indexed_vectors() -> int:
    return read_collection_info(CHROMA_DB_DIR).vector_count


def safe_load_processed_manifest() -> dict[str, Any]:
    try:
        return load_manifest(PROCESSED_DIR)
    except Exception:
        return {}


def safe_list_processed_corpora() -> list[dict]:
    try:
        return list_corpora(PROCESSED_DIR)
    except Exception:
        return []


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
    with library_lock(PROCESSED_DIR):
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
    return _build_search_scope_catalog(safe_list_processed_corpora())


def _build_search_scope_catalog(corpora: list[dict]) -> dict[str, dict[str, Any]]:
    catalog: dict[str, dict[str, Any]] = {}
    for corpus in corpora:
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
    return ArtifactStore(PROCESSED_DIR).volume_catalog(safe_name)


def _with_profiles(corpus: dict) -> dict:
    """Read legacy document metadata without loading chunks or migrating the user's files."""
    if corpus.get("preprocessing_profiles"):
        return corpus
    folder = sanitize_corpus_name(corpus.get("corpus_name", ""))
    path = PROCESSED_DIR / "corpora" / folder
    try:
        version = str(ArtifactStore.read_json(path / "manifest.json").get("pipeline_version")
                      or corpus.get("pipeline_version") or "unknown")
        records = [doc.get("metadata", {}) for doc in ArtifactStore.iter_jsonl(path / "documents.jsonl")]
        return {**corpus, **profile_summary(records, version)}
    except (ValueError, OSError, TypeError, AttributeError):
        return {**corpus, "pipeline_version": "unknown", "preprocessing_profiles": []}


def load_workspace_snapshot() -> dict[str, Any]:
    manifest = safe_load_processed_manifest()
    corpora = [_with_profiles(item) for item in manifest.get("corpora", []) if isinstance(item, dict)]
    vector_chunk_count = count_indexed_vectors()
    return {
        "manifest": manifest,
        "corpora": corpora,
        "indexed_file_count": sum(int(item.get("document_count") or 0) for item in corpora),
        "source_file_count": len(get_all_txt_files(DOC_DIR)),
        "vector_chunk_count": vector_chunk_count,
        "doc_dir": str(ensure_doc_dir(DOC_DIR)),
        "scope_catalog": _build_search_scope_catalog(corpora),
    }


def configured_embedding_model() -> str:
    """当前配置里的 embedding 模型名(会随保存设置立刻变化)。"""
    return embedding_model()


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

    只有库里已有向量，且建库模型与新配置不同才提醒。查询优先使用集合记录的模型。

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
        "已有向量不会自动重算。查询会优先使用库内记录的模型，单本「强制重建」也会沿用原集合。"
        "如需切换模型，请先备份，再在独立的向量库和预处理目录中完整建库并验证。"
    )
