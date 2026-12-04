from __future__ import annotations

import json
import shutil
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import retrieval.config as retrieval_config
from core import get_logger
from core.zip_files import check_zip_member, package_path_parts, safe_extract_zip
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
    PROCESSED_DIR,
    close_vector_db,
    load_vector_db,
    read_collection_info,
)
from storage.vector_repo import ChromaRepository

from .service import DOC_DIR, ensure_doc_dir, get_all_txt_files
from .workspace_service import (
    available_corpus_names,
    configured_embedding_model,
    safe_list_processed_corpora,
    safe_load_processed_manifest,
)

logger = get_logger(__name__)


PACKAGE_MANIFEST_NAME = "storyrag_package_manifest.json"
PACKAGE_TYPE = "storyrag_kb_package"
PACKAGE_VERSION = 1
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
        "created_at": datetime.now(UTC).isoformat(),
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
        temp_dir = Path(tmp) / "package"
        temp_dir.mkdir()
        with zipfile.ZipFile(zip_path, "r") as archive:
            safe_extract_zip(archive, temp_dir)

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
        rollback_dir = Path(tmp) / "rollback"
        rollback_payloads = None
        aliases_before = None
        try:
            rollback_dir.mkdir()
            rollback_payloads = _snapshot_local_corpora(local_db, corpus_names, rollback_dir)
            aliases_before = load_aliases(PROCESSED_DIR)
            for corpus_name in corpus_names:
                _delete_local_corpus(local_db, corpus_name)

            _upsert_chroma_payloads(local_db, imported_payloads)
            _copy_imported_docs(temp_dir, corpus_names)
            _copy_imported_processed(temp_dir, corpora)
            _merge_imported_aliases(temp_dir, corpus_names)
            _rewrite_global_processed_manifest()
            _validate_vector_counts(local_db, corpora, source_label="Imported workspace")
        except Exception:
            if rollback_payloads is not None and aliases_before is not None:
                logger.exception("Knowledge package import failed; rolling back local corpora.")
                _restore_local_corpora(local_db, corpus_names, rollback_dir, rollback_payloads, aliases_before)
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
            declared_documents.add(relative)
            if not (imported_docs / relative).is_file():
                problems.append(f"{corpus_name}: missing source document '{relative.as_posix()}'")
    for source in imported_docs.rglob("*"):
        if source.is_file():
            relative = source.relative_to(imported_docs)
            if relative.parts[0] not in allowed_corpora and relative not in declared_documents:
                problems.append(f"Undeclared source document '{relative.as_posix()}'")
            if not (DOC_DIR / relative).resolve().is_relative_to(DOC_DIR.resolve()):
                problems.append(f"Source document target leaves the workspace: '{relative.as_posix()}'")
    if problems:
        raise ValueError("Knowledge package files are incomplete: " + "; ".join(problems))


def _upsert_chroma_payloads(local_db, payloads: dict[str, dict[str, list[Any]]]) -> None:
    for corpus_name, payload in payloads.items():
        if not payload["ids"]:
            raise ValueError(f"Cannot import corpus '{corpus_name}' without vectors.")
        ChromaRepository(local_db).upsert(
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
        payload = ChromaRepository(local_db).get(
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
        existing = ChromaRepository(vector_db).get(where={"corpus_name": corpus_name}, include=[])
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
