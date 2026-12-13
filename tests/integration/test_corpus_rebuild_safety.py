from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from knowledge_base import service


class FakeVectorDB:
    def __init__(self, events: list[object]) -> None:
        self.events = events

    def delete(self, *, ids: list[str]) -> None:
        self.events.append(("delete", ids))


def _patch_corpus_build(monkeypatch, tmp_path, events: list[object], *, add_error: Exception | None = None) -> None:
    result = SimpleNamespace(documents=[], chunks=[SimpleNamespace(chunk_id="new")])
    # This small mock only exercises write order. Real rollback is covered with temporary Chroma.
    monkeypatch.setattr(service, "corpus_transaction", lambda **kwargs: nullcontext())
    document = SimpleNamespace(id="new", metadata={"chunk_id": "new"})
    vector_db = FakeVectorDB(events)

    monkeypatch.setattr(service, "DOC_DIR", tmp_path)
    monkeypatch.setattr(service, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(service, "ensure_doc_dir", lambda path: path)
    monkeypatch.setattr(service, "ensure_processed_dir", lambda path: path)
    monkeypatch.setattr(service, "preprocess_files", lambda *_args, **_kwargs: result)
    monkeypatch.setattr(service, "artifact_to_document", lambda _chunk: document)
    monkeypatch.setattr(service, "_load_or_create_vector_db", lambda *_args, **_kwargs: vector_db)
    monkeypatch.setattr(service, "_existing_corpus_document_ids", lambda *_args: ["old", "new"])

    def add_documents(_vector_db, _documents, **_kwargs) -> None:
        events.append("add")
        if add_error is not None:
            raise add_error

    monkeypatch.setattr(service, "_add_documents", add_documents)
    monkeypatch.setattr(
        service,
        "persist_preprocessing_result",
        lambda *_args, **_kwargs: events.append("persist"),
    )


def test_corpus_rebuild_writes_new_chunks_before_removing_stale_chunks(tmp_path, monkeypatch) -> None:
    events: list[object] = []
    _patch_corpus_build(monkeypatch, tmp_path, events)

    service.build_corpus_vector_db("冰与火之歌", file_paths=[tmp_path / "book.txt"])

    assert events == ["add", ("delete", ["old"]), "persist"]


def test_corpus_rebuild_keeps_old_chunks_when_new_write_fails(tmp_path, monkeypatch) -> None:
    events: list[object] = []
    _patch_corpus_build(monkeypatch, tmp_path, events, add_error=RuntimeError("embedding failed"))

    with pytest.raises(RuntimeError, match="embedding failed"):
        service.build_corpus_vector_db("冰与火之歌", file_paths=[tmp_path / "book.txt"])

    assert events == ["add"]
