"""Construct portable book packages from declared documents and their exact vector IDs."""

from __future__ import annotations

import shutil
from pathlib import Path
from threading import Event

from core import raise_if_cancelled
from preprocessing.loader import quick_text_signature
from preprocessing.storage import (
    list_corpora,
    load_aliases,
    load_corpus_result,
    persist_corpus_result,
    save_aliases,
)
from retrieval import CHROMA_COLLECTION_NAME, COLLECTION_CONFIGURATION, close_vector_db
from storage.vector_repo import ChromaRepository

from .transactions import assert_corpus_identity, relative_document, vector_batches


def _rewrite_paths(result, name: str, root: Path | None) -> dict[str, tuple[str, str]]:
    paths = {doc.doc_id: relative_document(name, doc.relative_path) for doc in result.documents}
    if not paths or len(paths) != len(result.documents) or len({p.casefold() for p in paths.values()}) != len(paths):
        raise ValueError(f"Missing or duplicate source records for {name!r}.")
    for doc in result.documents:
        doc.metadata["base_dir"] = str(root) if root else "."
        doc.relative_path = paths[doc.doc_id]
    for rows in (result.documents, result.chapters, result.chunks, result.relations):
        for row in rows:
            if row.corpus_name != name:
                raise ValueError("Processed records belong to a different corpus.")
            relative = paths.get(row.doc_id)
            if relative is None and row.metadata.get("is_synthetic_role_index"):
                relative = row.metadata.get("relative_path")
                if relative == f"{name}/__role_index__":
                    row.source_path = relative
                    continue
            if not isinstance(relative, str) or relative not in paths.values():
                raise ValueError("A processed record refers to an undeclared source.")
            row.source_path = str(root / relative) if root else relative
            if "relative_path" in row.metadata:
                row.metadata["relative_path"] = relative
            for key in ("source", "source_path"):
                if key in row.metadata:
                    row.metadata[key] = row.source_path
    return {row.chunk_id: (row.source_path, paths.get(row.doc_id) or row.source_path) for row in result.chunks}


def _align_vectors(payload: dict, name: str, sources: dict, texts: dict) -> None:
    for key, text, metadata in zip(payload["ids"], payload["documents"], payload["metadatas"], strict=True):
        if (
            key not in sources
            or texts.get(key) != text
            or metadata.get("corpus_name") != name
            or metadata.get("chunk_id", key) != key
        ):
            raise ValueError("Vector content does not match the processed corpus.")
        metadata["source"], metadata["relative_path"] = sources[key]
        metadata.pop("source_path", None)
        metadata.pop("base_dir", None)


def _validate_sources(result, docs: Path) -> None:
    for doc in result.documents:
        path = docs / doc.relative_path
        if not path.is_file() or quick_text_signature(path, docs)["normalized_sha1"] != doc.normalized_sha1:
            raise ValueError(f"原文与入库记录不一致，请先更新该文件：{doc.doc_name}")


def stage_package(
    source_db,
    corpora: list[dict],
    signature: dict,
    docs: Path,
    processed: Path,
    stage: Path,
    cancel_event: Event | None,
) -> list[dict]:
    """Use a fresh collection. Copying or pruning the live DB would include unrelated SQLite records."""
    target = ChromaRepository.open(
        stage / "chroma_db",
        CHROMA_COLLECTION_NAME,
        COLLECTION_CONFIGURATION,
        lambda: signature.copy(),
        lambda _: None,
    )
    repo = ChromaRepository(target)
    selected = set()
    try:
        for item in corpora:
            raise_if_cancelled(cancel_event)
            name = item["corpus_name"]
            assert_corpus_identity(name, docs, processed)
            selected.add(name)
            result = load_corpus_result(name, processed)
            if result is None or len(result.chunks) != item["chunk_count"]:
                raise ValueError(f"Missing or incomplete processed files for {name!r}.")
            sources = _rewrite_paths(result, name, None)
            texts = {row.chunk_id: row.text for row in result.chunks}
            if len(sources) != len(result.chunks):
                raise ValueError("Duplicate chunk ID.")
            for doc in result.documents:
                raise_if_cancelled(cancel_event)
                source = docs / doc.relative_path
                if source.is_symlink() or source.resolve() != docs.resolve() / doc.relative_path:
                    raise ValueError("Cannot export a linked document.")
                destination = stage / "docs" / doc.relative_path
                destination.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(source, destination)
            _validate_sources(result, stage / "docs")
            persist_corpus_result(name, result, output_dir=stage / "processed")
            for batch in vector_batches(source_db, name, list(sources), cancel_event):
                _align_vectors(batch, name, sources, texts)
                repo.upsert(**batch)
        if repo.count() != sum(int(c["chunk_count"]) for c in corpora):
            raise ValueError("Exported vector count does not match the selection.")
    finally:
        close_vector_db(target)
    aliases = load_aliases(processed)
    save_aliases({name: aliases.get(name, []) for name in sorted(selected)}, stage / "processed")
    return list_corpora(stage / "processed")


def prepare_import(stage: Path, corpora: list[dict], payloads: dict, docs: Path) -> None:
    """Rebase old and new packages to this computer, checking IDs and texts before local writes."""
    seen: set[str] = set()
    for item in corpora:
        name = item["corpus_name"]
        result = load_corpus_result(name, stage / "processed")
        if result is None:
            raise ValueError(f"Missing processed data for {name!r}.")
        sources = _rewrite_paths(result, name, docs.resolve())
        if (
            len(sources) != len(result.chunks)
            or set(sources) != set(payloads[name]["ids"])
            or seen.intersection(sources)
        ):
            raise ValueError("Imported vector IDs do not match the selected books.")
        seen.update(sources)
        declared = {relative_document(name, doc["relative_path"]) for doc in item.get("documents", [])}
        if declared != {doc.relative_path for doc in result.documents}:
            raise ValueError("Source documents do not match the package manifest.")
        _validate_sources(result, stage / "docs")
        _align_vectors(payloads[name], name, sources, {row.chunk_id: row.text for row in result.chunks})
        persist_corpus_result(name, result, output_dir=stage / "processed")
