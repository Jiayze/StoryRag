"""验证上下文向量接入正式建库、重新打开查询及旧库隔离。"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from langchain_chroma import Chroma
from langchain_core.documents import Document

from knowledge_base import service
from retrieval import vectorstore


class ContextEmbeddings:
    def __init__(self):
        self.calls = []

    def embed_chunks(self, chapters, chunks):
        self.calls.append((chapters, chunks))
        return [[1.0, 0.0], [0.0, 1.0]][:len(chunks)]

    def embed_documents(self, texts):
        raise AssertionError("正文必须经过章节上下文编码")

    def embed_query(self, text):
        return [1.0, 0.0]


@pytest.fixture
def late_setup(monkeypatch):
    monkeypatch.setenv("RAG_EMBEDDING_MODE", "late_chunking")
    monkeypatch.setenv("RAG_LATE_CHUNKING_MODEL", "BAAI/bge-m3")
    monkeypatch.setenv("RAG_LATE_CHUNKING_WINDOW_TOKENS", "7000")
    monkeypatch.setenv("RAG_LATE_CHUNKING_OVERLAP_TOKENS", "500")
    encoder = ContextEmbeddings()
    monkeypatch.setattr(service, "get_embedding_model", lambda **_kwargs: encoder)
    monkeypatch.setattr(vectorstore, "get_embedding_model", lambda **_kwargs: encoder)
    chunks = [SimpleNamespace(chunk_id="a", text="前文"), SimpleNamespace(chunk_id="b", text="后文")]
    result = SimpleNamespace(chapters=[SimpleNamespace(text="前文后文")], chunks=chunks)
    documents = [Document(id=c.chunk_id, page_content=c.text, metadata={"chunk_id": c.chunk_id}) for c in chunks]
    return encoder, result, documents


def test_formal_rebuild_uses_context_vectors_and_records_signature(tmp_path, late_setup):
    encoder, result, documents = late_setup
    db = service.rebuild_vector_db(documents, str(tmp_path / "trial"), preprocessing_result=result)
    try:
        assert encoder.calls == [(result.chapters, result.chunks)]
        stored = db._collection.get(ids=["a", "b"], include=["embeddings", "documents"])
        assert stored["embeddings"].tolist() == [[1.0, 0.0], [0.0, 1.0]]
        assert stored["documents"] == ["前文", "后文"]
        assert db._collection.metadata["embedding_mode"] == "late_chunking"
        assert db._collection.metadata["embedding_pooling"] == "mean"
    finally:
        vectorstore.close_vector_db(db)
    info = vectorstore.read_collection_info(tmp_path / "trial")
    assert info.embedding_mode == "late_chunking"
    assert info.late_chunking_window_tokens == 7000


def test_reopened_query_uses_persisted_mode_when_configuration_changes(tmp_path, monkeypatch, late_setup):
    encoder, result, documents = late_setup
    path = tmp_path / "trial"
    db = service.upsert_documents(documents, str(path), preprocessing_result=result)
    vectorstore.close_vector_db(db)
    monkeypatch.setenv("RAG_EMBEDDING_MODE", "api")
    captured = []

    def factory(**kwargs):
        captured.append(kwargs["collection_metadata"])
        return encoder

    monkeypatch.setattr(vectorstore, "get_embedding_model", factory)
    db = vectorstore.load_vector_db(str(path))
    try:
        vector = vectorstore.embed_query_once(db, "前文")
        hits = vectorstore.similarity_search_with_score_by_embedding(db, vector, k=1)
        assert hits[0][0].id == "a"
        assert hits[0][1] == pytest.approx(0.0)
        assert captured[0]["embedding_mode"] == "late_chunking"
        with pytest.raises(RuntimeError, match="独立目录"):
            service._add_documents(db, documents)
    finally:
        vectorstore.close_vector_db(db)


def test_incremental_write_preserves_context_for_selected_chunks(tmp_path, late_setup):
    encoder, result, documents = late_setup
    path = tmp_path / "trial"
    db = service.upsert_documents(documents, str(path), preprocessing_result=result)
    vectorstore.close_vector_db(db)
    db = service.upsert_documents(documents[1:], str(path), preprocessing_result=result)
    try:
        assert encoder.calls[-1] == (result.chapters, [result.chunks[1]])
        assert db._collection.count() == 2
    finally:
        vectorstore.close_vector_db(db)


def test_old_api_collection_rejects_late_write_even_with_same_model(tmp_path, late_setup):
    _, result, documents = late_setup
    path = tmp_path / "old"
    db = Chroma(
        collection_name=service.CHROMA_COLLECTION_NAME,
        persist_directory=str(path),
        collection_metadata={"embedding_model": "BAAI/bge-m3"},
    )
    db._collection.upsert(ids=["old"], documents=["旧正文"], embeddings=[[0.0, 1.0]])
    vectorstore.close_vector_db(db)
    with pytest.raises(RuntimeError, match="独立目录"):
        service.upsert_documents(documents, str(path), preprocessing_result=result)
    client = __import__("chromadb").PersistentClient(path=str(path))
    try:
        collection = client.get_collection(service.CHROMA_COLLECTION_NAME)
        assert collection.get(include=["documents"])["documents"] == ["旧正文"]
        assert collection.metadata == {"embedding_model": "BAAI/bge-m3"}
    finally:
        vectorstore.close_chroma_client(client)


def test_encoding_failure_precedes_rebuild_removal(tmp_path, monkeypatch, late_setup):
    encoder, result, documents = late_setup
    path = tmp_path / "old"
    path.mkdir()
    marker = path / "preserve.txt"
    marker.write_text("原库", encoding="utf-8")

    def fail(*_args):
        raise RuntimeError("模型无法加载")

    monkeypatch.setattr(encoder, "embed_chunks", fail)
    with pytest.raises(RuntimeError, match="模型无法加载"):
        service.rebuild_vector_db(documents, str(path), preprocessing_result=result)
    assert marker.read_text(encoding="utf-8") == "原库"


def test_late_rebuild_requires_chapter_context_before_removal(tmp_path, late_setup):
    _, _, documents = late_setup
    path = tmp_path / "old"
    path.mkdir()
    marker = path / "preserve.txt"
    marker.write_text("原库", encoding="utf-8")
    with pytest.raises(ValueError, match="完整章节"):
        service.rebuild_vector_db(documents, str(path))
    assert marker.exists()


def test_changed_window_configuration_cannot_be_appended(tmp_path, monkeypatch, late_setup):
    _, result, documents = late_setup
    path = tmp_path / "trial"
    db = service.upsert_documents(documents, str(path), preprocessing_result=result)
    vectorstore.close_vector_db(db)
    monkeypatch.setenv("RAG_LATE_CHUNKING_WINDOW_TOKENS", "6000")
    with pytest.raises(RuntimeError, match="窗口配置"):
        service.upsert_documents(documents, str(path), preprocessing_result=result)
