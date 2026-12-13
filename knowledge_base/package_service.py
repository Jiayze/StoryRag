from __future__ import annotations

import json
import os
import shutil
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from threading import Event
from typing import Any

import retrieval.config as retrieval_config
from core import get_logger, raise_if_cancelled
from core.zip_files import check_zip_member, package_path_parts, safe_extract_zip
from preprocessing.loader import quick_text_signature
from preprocessing.storage import (
    CORPORA_DIRNAME,
    corpus_processed_dir,
    load_aliases,
    sanitize_corpus_name,
    save_aliases,
)
from retrieval import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DB_DIR,
    COLLECTION_CONFIGURATION,
    PROCESSED_DIR,
    close_vector_db,
    read_collection_info,
)
from storage.artifact_store import ArtifactStore
from storage.vector_repo import ChromaRepository

from .portable import prepare_import, read_vectors, stage_package
from .service import DOC_DIR
from .transactions import (
    BookChange,
    assert_corpus_identity,
    corpus_ids,
    document_target,
    library_lock,
    library_transaction,
    relative_document,
)
from .workspace_service import (
    available_corpus_names,
    configured_embedding_model,
    safe_list_processed_corpora,
)

logger = get_logger(__name__)


PACKAGE_MANIFEST_NAME = "storyrag_package_manifest.json"
PACKAGE_TYPE = "storyrag_kb_package"
PACKAGE_VERSION = 2
MAX_PACKAGE_MANIFEST_BYTES = 16 << 20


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


def load_vector_db(path: str | None = None):
    """Package operations copy precomputed embeddings and never need an API client."""
    return ChromaRepository.open(
        Path(path or CHROMA_DB_DIR), CHROMA_COLLECTION_NAME, COLLECTION_CONFIGURATION,
        retrieval_config.embedding_collection_metadata, lambda _: None,
    )


def export_knowledge_package(
    target_zip_path: str | Path, corpus_names: list[str] | None = None, *, cancel_event: Event | None = None,
) -> dict[str, Any]:
    raise_if_cancelled(cancel_event)
    target_path = Path(target_zip_path).resolve()
    if target_path.suffix.lower() != ".zip" or any(
        target_path.is_relative_to(Path(root).resolve()) for root in (DOC_DIR, PROCESSED_DIR, CHROMA_DB_DIR)
    ):
        raise ValueError("请选择书库目录以外的 ZIP 文件。")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with library_lock(PROCESSED_DIR), tempfile.TemporaryDirectory(prefix="storyrag-export-") as tmp:
        corpora = _selected_corpora_for_package(corpus_names)
        if not corpora:
            raise ValueError("No processed corpora are available to export.")
        if not Path(CHROMA_DB_DIR).exists():
            raise ValueError("Chroma DB directory does not exist. Build the knowledge base first.")
        stage = Path(tmp)
        vector_db = load_vector_db()
        try:
            counts = _validate_vector_counts(vector_db, corpora, source_label="Current workspace")
            signature = _built_embedding_signature()
            corpora = stage_package(vector_db, corpora, signature, DOC_DIR, PROCESSED_DIR, stage, cancel_event)
        finally:
            close_vector_db(vector_db)
        stats = {field: sum(int(item.get(field) or 0) for item in corpora)
                 for field in ("document_count", "chunk_count", "relation_count")}
        stats["vector_count"] = sum(counts.values())
        package_manifest = {
            "package_type": PACKAGE_TYPE,
            "package_version": PACKAGE_VERSION,
            "created_at": datetime.now(UTC).isoformat(),
            "app_name": "StoryRAG",
            "corpora": corpora,
            **signature,
            "chroma_collection": CHROMA_COLLECTION_NAME,
            "stats": stats,
        }
        data = json.dumps(package_manifest, ensure_ascii=False, indent=2).encode()
        if len(data) > MAX_PACKAGE_MANIFEST_BYTES:
            raise ValueError("Knowledge package manifest exceeds the size limit.")
        with tempfile.NamedTemporaryFile(dir=target_path.parent, delete=False) as file:
            partial = Path(file.name)
        try:
            with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                archive.writestr(PACKAGE_MANIFEST_NAME, data)
                for path in sorted(stage.rglob("*")):
                    if path.is_file():
                        raise_if_cancelled(cancel_event)
                        with path.open("rb") as source, archive.open(
                            path.relative_to(stage).as_posix(), "w", force_zip64=True
                        ) as member:
                            while block := source.read(1 << 20):
                                raise_if_cancelled(cancel_event)
                                member.write(block)
            if _read_package_manifest(partial) != package_manifest:
                raise ValueError("导出清单复核失败。")
            raise_if_cancelled(cancel_event)
            os.replace(partial, target_path)
        finally:
            partial.unlink(missing_ok=True)
    return {"path": str(target_path), "corpus_count": len(corpora),
            "document_count": stats["document_count"], "chunk_count": stats["chunk_count"]}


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


def import_knowledge_package(
    zip_path: str | Path, *, overwrite_corpora: bool = False, cancel_event: Event | None = None,
) -> dict[str, Any]:
    raise_if_cancelled(cancel_event)
    with library_lock(PROCESSED_DIR):
        return _import_package(zip_path, overwrite_corpora=overwrite_corpora, cancel_event=cancel_event)


def _import_package(zip_path: str | Path, *, overwrite_corpora: bool, cancel_event: Event | None) -> dict[str, Any]:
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
        temp_dir = Path(tmp) / "package"
        temp_dir.mkdir()
        with zipfile.ZipFile(zip_path, "r") as archive:
            safe_extract_zip(archive, temp_dir)

        corpora = [item for item in info.get("corpora", []) if isinstance(item, dict)]
        corpus_names = [str(item.get("corpus_name", "")).strip() for item in corpora if str(item.get("corpus_name", "")).strip()]
        if not corpus_names:
            raise ValueError("Package contains no valid corpora.")

        _validate_imported_artifacts(temp_dir, corpora)
        raise_if_cancelled(cancel_event)
        if info.get("manifest", {}).get("package_version", 1) == 1:
            package_collection = read_collection_info(temp_dir / "chroma_db")
            if package_collection.available and _collection_embedding_signature(package_collection) != package_signature:
                raise ValueError("Package embedding metadata does not match its stored vector collection.")
            imported_payloads = _load_validated_import_payloads(temp_dir / "chroma_db", corpora)
        else:
            imported_payloads = read_vectors(temp_dir, corpora, package_signature, cancel_event)
        prepare_import(temp_dir, corpora, imported_payloads, DOC_DIR)
        raise_if_cancelled(cancel_event)
        for name in corpus_names:
            assert_corpus_identity(name, DOC_DIR, PROCESSED_DIR)
        replacements = {item["corpus_name"]: _replacement_files(temp_dir, item) for item in corpora}
        local_db = load_vector_db()
        try:
            changes = []
            for item in corpora:
                name = item["corpus_name"]
                original = corpus_ids(local_db, name)
                if (original or corpus_processed_dir(name, PROCESSED_DIR).exists()) and (
                    not overwrite_corpora or name not in conflicts
                ):
                    raise ValueError("本地书库与预览不一致，请重新确认覆盖范围。")
                files = replacements[name]
                changes.append(BookChange(name, original, set(imported_payloads[name]["ids"]), files))
            with library_transaction(
                local_db, changes=changes, docs=DOC_DIR, processed=PROCESSED_DIR, db_path=Path(CHROMA_DB_DIR),
                cancel_event=cancel_event,
            ):
                for change in changes:
                    raise_if_cancelled(cancel_event)
                    payload = imported_payloads[change.name]
                    for start in range(0, len(payload["ids"]), 256):
                        raise_if_cancelled(cancel_event)
                        ChromaRepository(local_db).upsert(**{k: v[start:start+256] for k, v in payload.items()})
                    stale = list(set(change.original_ids) - change.expected_ids)
                    for start in range(0, len(stale), 500):
                        raise_if_cancelled(cancel_event)
                        local_db.delete(ids=stale[start:start+500])
                    target = corpus_processed_dir(change.name, PROCESSED_DIR)
                    with ArtifactStore(PROCESSED_DIR).stage_corpus(target) as staged:
                        source = corpus_processed_dir(change.name, temp_dir / "processed")
                        shutil.copytree(source, staged, dirs_exist_ok=True)
                _merge_imported_aliases(temp_dir, corpus_names)
                _rewrite_global_processed_manifest()
        finally:
            close_vector_db(local_db)

    return {"corpus_names": corpus_names, "corpus_count": len(corpus_names), "conflicts": conflicts}


def _selected_corpora_for_package(corpus_names: list[str] | None) -> list[dict[str, Any]]:
    selected = {name.strip() for name in (corpus_names or []) if str(name).strip()}
    if corpus_names is not None and not selected:
        raise ValueError("请选择至少一本已入库的书。")
    corpora = []
    for item in safe_list_processed_corpora():
        corpus_name = str(item.get("corpus_name", "")).strip()
        if not corpus_name:
            continue
        if selected and corpus_name not in selected:
            continue
        corpora.append(dict(item))
    if selected - {item["corpus_name"] for item in corpora}:
        raise ValueError("所选书库不存在或尚未完成建库。")
    return corpora


def _read_package_manifest(zip_path: Path) -> dict[str, Any]:
    if not zip_path.exists():
        raise FileNotFoundError(zip_path)
    try:
        with zipfile.ZipFile(zip_path, "r") as archive:
            member = archive.getinfo(PACKAGE_MANIFEST_NAME)
            check_zip_member(member)
            if member.file_size > MAX_PACKAGE_MANIFEST_BYTES:
                raise ValueError("Knowledge package manifest exceeds the size limit.")
            with archive.open(member) as handle:
                payload = json.load(handle)
    except KeyError as exc:
        raise ValueError("This is not a StoryRAG knowledge package: missing package manifest.") from exc
    except zipfile.BadZipFile as exc:
        raise ValueError("Invalid zip file.") from exc
    if not isinstance(payload, dict) or payload.get("package_type") != PACKAGE_TYPE:
        raise ValueError("This is not a StoryRAG knowledge package.")
    version = payload.get("package_version", 1)
    if type(version) is not int or version not in (1, PACKAGE_VERSION):
        raise ValueError("Unsupported StoryRAG knowledge package version.")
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
        payload = ChromaRepository(vector_db).get(where={"corpus_name": corpus_name}, include=[])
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
            payload = ChromaRepository(imported_db).get(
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
    allowed_corpora: set[str] = set()
    declared_documents: set[Path] = set()
    for corpus in corpora:
        corpus_name = str(corpus.get("corpus_name", "")).strip()
        storage_name = str(corpus.get("storage_name") or sanitize_corpus_name(corpus_name))
        if len(package_path_parts(corpus_name)) != 1 or storage_name != sanitize_corpus_name(corpus_name):
            raise ValueError(f"Invalid knowledge package corpus path: {corpus_name!r}, {storage_name!r}.")
        package_path_parts(storage_name)
        if any(sanitize_corpus_name(previous).casefold() == storage_name.casefold() for previous in allowed_corpora):
            raise ValueError("Duplicate or conflicting corpus names in package.")
        allowed_corpora.add(corpus_name)
        for root, name in ((DOC_DIR, corpus_name), (PROCESSED_DIR / CORPORA_DIRNAME, storage_name)):
            if not (root / name).resolve().is_relative_to(root.resolve()):
                raise ValueError(f"Knowledge package corpus target leaves the workspace: {name!r}.")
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
            relative = Path(*package_path_parts(str(document.get("relative_path", "")).replace("\\", "/")))
            if relative in declared_documents:
                raise ValueError("Duplicate document in package manifest.")
            declared_documents.add(relative)
            if not (imported_docs / relative).is_file():
                problems.append(f"{corpus_name}: missing source document '{relative.as_posix()}'")
    for source in imported_docs.rglob("*"):
        if source.is_file():
            relative = source.relative_to(imported_docs)
            if relative not in declared_documents:
                problems.append(f"Undeclared source document '{relative.as_posix()}'")
            if not (DOC_DIR / relative).resolve().is_relative_to(DOC_DIR.resolve()):
                problems.append(f"Source document target leaves the workspace: '{relative.as_posix()}'")
    if problems:
        raise ValueError("Knowledge package files are incomplete: " + "; ".join(problems))


def _replacement_files(stage: Path, item: dict) -> dict[str, Path | None]:
    """Only previously indexed, unchanged TXT may be replaced or removed on ZIP overwrite."""
    name = item["corpus_name"]
    manifest = ArtifactStore.read_json(corpus_processed_dir(name, PROCESSED_DIR) / "manifest.json")
    files: dict[str, Path | None] = {}
    for doc in manifest.get("documents", []):
        relative = relative_document(name, doc["relative_path"])
        target = document_target(DOC_DIR, name, relative)
        if target.exists():
            if quick_text_signature(target, DOC_DIR)["normalized_sha1"] != doc.get("normalized_sha1"):
                raise ValueError(f"本地原文已变更，请先备份或更新：{relative}")
            files[relative] = None
    registered = {relative.casefold(): relative for relative in files}
    for doc in item["documents"]:
        relative = relative_document(name, doc["relative_path"])
        target = document_target(DOC_DIR, name, relative)
        if registered.get(relative.casefold(), relative) != relative or (target.exists() and relative not in files):
            raise ValueError(f"导入会覆盖未登记或大小写不同的原文：{relative}")
        files[relative] = stage / "docs" / relative
    return files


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
