"""Chroma 客户端生命周期回归测试。

背景(为什么这些测试存在):
  Chroma 用 ``SharedSystemClient`` 按路径共享并**引用计数**底层 System。
  ``del`` / ``gc.collect()`` 都**不会**释放 SQLite / HNSW 文件句柄 ——
  只有官方的 ``Client.close()`` 会递减引用,最后一个引用关闭时才真正停掉 System。
  Windows 上只要还有客户端活着,``shutil.rmtree(chroma_db)`` 就会报
  ``PermissionError: [WinError 32]``,而"强制重建"的第一步正是删除旧库。

  所以:任何读向量库的代码路径都必须保证"自己开的客户端自己关"。
"""

from __future__ import annotations

import shutil
from threading import Event
from unittest.mock import Mock

import pytest
from chromadb.errors import InvalidArgumentError
from langchain_chroma import Chroma
from langchain_core.documents import Document

import app_services
import retrieval.config as retrieval_config
from core import OperationCancelled
from knowledge_base import ingest_service, service, workspace_service
from knowledge_base.service import _remove_directory_with_retry
from preprocessing.storage import load_corpus_result, save_aliases
from qa import decomposition, service as qa_service
from retrieval import vectorstore
from storage import vector_repo

COLLECTION = retrieval_config.CHROMA_COLLECTION_NAME


class _DummyEmbeddings:
    def embed_documents(self, texts):
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

    def embed_query(self, text):
        return [0.1, 0.2, 0.3, 0.4]


def _build_index(chroma_dir, *, close: bool = True) -> None:
    db = Chroma.from_documents(
        documents=[Document(page_content="正文", metadata={"chunk_id": "1", "corpus_name": "库"})],
        embedding=_DummyEmbeddings(),
        ids=["1"],
        collection_name=COLLECTION,
        persist_directory=str(chroma_dir),
        collection_metadata={"description": "test", "embedding_model": "model-A"},
    )
    if close:
        vectorstore.close_vector_db(db)


def _assert_removable(path) -> None:
    """能删掉整个库目录 == 没有任何客户端还持有它。"""
    shutil.rmtree(path)


def test_full_and_incremental_build_keep_the_same_role_index_and_storage(tmp_path, monkeypatch) -> None:
    corpus_name = "测试库"
    docs = tmp_path / "docs"
    processed = tmp_path / "processed"
    chroma = tmp_path / "chroma_db"
    corpus = docs / corpus_name
    corpus.mkdir(parents=True)
    first = corpus / "卷一.txt"
    second = corpus / "卷二.txt"
    first.write_bytes("第一章 初遇\r\n  老林说：Ｆ１见。\r\n\r\n".encode("gb18030"))
    second.write_text("第二章 回声\n藤原千花说：我回来了。", encoding="utf-8")
    save_aliases({corpus_name: [{"alias": "老林", "canonical": "林黛玉"}]}, processed)

    for module in (service, ingest_service):
        monkeypatch.setattr(module, "DOC_DIR", docs)
        monkeypatch.setattr(module, "PROCESSED_DIR", processed)
    for module in (service, vectorstore):
        monkeypatch.setattr(module, "get_embedding_model", lambda **_kwargs: _DummyEmbeddings())
    monkeypatch.setenv("RAG_EMBEDDING_MODE", "api")

    def read_current(db):
        try:
            state = load_corpus_result(corpus_name, processed)
            assert state is not None
            assert {chunk.chunk_id for chunk in state.chunks} == set(db.get(include=[])["ids"])
            return state
        finally:
            vectorstore.close_vector_db(db)

    def role_indexes(state):
        return {
            chunk.metadata["role_index_scope"]: (chunk.chunk_id, chunk.text, chunk.metadata["source_chunk_ids"])
            for chunk in state.chunks if chunk.metadata.get("is_synthetic_role_index")
        }

    db, _ = service.build_corpus_vector_db(corpus_name, db_path=str(chroma), use_llm_enrichment=False)
    full = read_current(db)
    assert full.pipeline_version == "heavy-preprocess-v8"
    assert set(role_indexes(full)) == {"全文", "卷一", "卷二"}
    assert "林黛玉" in role_indexes(full)["卷一"][1]
    assert app_services.preview_incremental_update([first], corpus_name=corpus_name)["skipped_files"] == 1

    db, _, stats = service.update_corpus_vector_db_incremental(
        corpus_name, file_paths=[first], db_path=str(chroma), use_llm_enrichment=False,
    )
    assert role_indexes(read_current(db)) == role_indexes(full)
    assert stats["skipped_files"] == 1

    first.write_text("第一章 初遇\n欧阳修说：城门口见。", encoding="utf-8")
    db, _, stats = service.update_corpus_vector_db_incremental(
        corpus_name, file_paths=[first], db_path=str(chroma), use_llm_enrichment=False,
    )
    incremented = read_current(db)
    assert stats["updated_files"] == 1
    assert "欧阳修" in role_indexes(incremented)["全文"][1]
    assert role_indexes(incremented)["卷二"] == role_indexes(full)["卷二"]

    db, _ = service.build_corpus_vector_db(corpus_name, db_path=str(chroma), use_llm_enrichment=False)
    assert role_indexes(read_current(db)) == role_indexes(incremented)


def test_reading_collection_info_releases_the_database(tmp_path) -> None:
    """读元数据之后必须能删除整个库(否则 Windows 上强制重建会失败)。"""
    chroma_dir = tmp_path / "chroma_db"
    _build_index(chroma_dir)

    info = vectorstore.read_collection_info(chroma_dir)
    assert info.available is True
    assert info.embedding_model == "model-A"

    _assert_removable(chroma_dir)


def test_gui_snapshot_vector_count_releases_the_database(tmp_path, monkeypatch) -> None:
    """GUI 刷新工作区时的"数一下向量条数"不能把库锁住。"""
    chroma_dir = tmp_path / "chroma_db"
    _build_index(chroma_dir)

    monkeypatch.setattr(workspace_service, "CHROMA_DB_DIR", str(chroma_dir))
    monkeypatch.delenv("SILICONFLOW_API_KEY", raising=False)

    assert app_services.count_indexed_vectors() == 1

    _assert_removable(chroma_dir)


def test_load_workspace_snapshot_does_not_lock_the_database(tmp_path, monkeypatch) -> None:
    """端到端:GUI 启动/刷新的那条路径走完之后,库仍然可以被删除。"""
    chroma_dir = tmp_path / "chroma_db"
    _build_index(chroma_dir)

    monkeypatch.setattr(workspace_service, "CHROMA_DB_DIR", str(chroma_dir))

    snapshot = app_services.load_workspace_snapshot()
    assert snapshot["vector_chunk_count"] == 1

    _assert_removable(chroma_dir)


def test_ask_path_releases_the_client_it_opened(tmp_path, monkeypatch) -> None:
    """提问路径自己开的客户端也要关(否则每次提问都把库长期锁住)。"""
    chroma_dir = tmp_path / "chroma_db"
    _build_index(chroma_dir)

    monkeypatch.setattr(
        qa_service,
        "safe_load_vector_db",
        lambda **kwargs: (vectorstore.load_vector_db(str(chroma_dir), **kwargs), 1),
    )
    monkeypatch.setattr(qa_service, "answer_with_evidence", lambda **_kwargs: ("r", "v"))
    monkeypatch.setattr(qa_service, "build_followup_payload_options", lambda _r: {})
    monkeypatch.setattr(vectorstore, "get_embedding_model", lambda **_kwargs: _DummyEmbeddings())

    app_services.ask_story_question(question="谁登场了?", client=object())

    _assert_removable(chroma_dir)


def test_ask_path_keeps_a_caller_supplied_client_open(monkeypatch) -> None:
    """调用方传进来的向量库不归我们管,不能被关掉。"""
    closed: list[object] = []
    monkeypatch.setattr(qa_service, "close_vector_db", closed.append)
    monkeypatch.setattr(qa_service, "answer_with_evidence", lambda **_kwargs: ("r", "v"))
    monkeypatch.setattr(qa_service, "build_followup_payload_options", lambda _r: {})

    app_services.ask_story_question(question="谁登场了?", client=object(), vector_db=object())

    assert closed == []


def test_ask_cancelled_during_query_analysis_closes_owned_client(tmp_path, monkeypatch) -> None:
    chroma_dir = tmp_path / "chroma_db"
    _build_index(chroma_dir)
    cancel_event = Event()

    def cancel_analysis(_question, *, cancel_event, **_kwargs):
        cancel_event.set()

    monkeypatch.setattr(qa_service, "load_vector_db", lambda **kw: vectorstore.load_vector_db(str(chroma_dir), **kw))
    monkeypatch.setattr(vectorstore, "get_embedding_model", lambda **_kwargs: _DummyEmbeddings())
    monkeypatch.setattr(decomposition, "analyze_query", cancel_analysis)
    monkeypatch.setattr(decomposition, "retrieve_context", lambda *_a, **_kw: pytest.fail("retrieval after cancellation"))

    with pytest.raises(OperationCancelled):
        app_services.ask_story_question(question="谁登场了？", client=object(), cancel_event=cancel_event)

    _assert_removable(chroma_dir)


def test_close_vector_db_uses_the_official_close() -> None:
    """必须走官方 close():它按引用计数释放 admin client + 自身引用。"""

    class _FakeClient:
        def __init__(self) -> None:
            self.close_calls = 0

        def close(self) -> None:
            self.close_calls += 1

    client = _FakeClient()
    vectorstore.close_chroma_client(client)
    vectorstore.close_chroma_client(client)
    assert client.close_calls == 2  # 幂等性由 chromadb 自己保证,这里只要求真的去调


def test_close_vector_db_falls_back_without_close_method() -> None:
    """老客户端没有 close() 时退回 stop() + _release_system()。"""

    class _FakeSystem:
        def __init__(self) -> None:
            self.stopped = 0

        def stop(self) -> None:
            self.stopped += 1

    class _LegacyClient:
        def __init__(self) -> None:
            self._system = _FakeSystem()
            self._identifier = "abc"
            self.released: list[str] = []

        def _release_system(self, identifier: str) -> None:
            self.released.append(identifier)

    client = _LegacyClient()
    vectorstore.close_chroma_client(client)
    assert client._system.stopped == 1
    assert client.released == ["abc"]


def test_close_vector_db_swallows_close_errors() -> None:
    """关闭失败不能反过来打断导出/重建主流程。"""

    class _BadClient:
        def close(self) -> None:
            raise RuntimeError("boom")

    vectorstore.close_chroma_client(_BadClient())  # 不应抛异常
    vectorstore.close_vector_db(None)
    vectorstore.close_chroma_client(None)


def test_close_vector_db_swallows_legacy_fallback_errors() -> None:
    """没有 close() 时走兜底;兜底自己抛异常也不能把原始异常顶掉(常在 finally 里)。"""

    class _HostileClient:
        @property
        def _system(self):
            raise KeyError("gone")

    vectorstore.close_chroma_client(_HostileClient())  # 不应抛异常


# --------------------------------------------------------------------------- #
# 失败 / 取消路径:开了库之后抛异常,也必须把客户端关掉
# --------------------------------------------------------------------------- #


def _stub_heavy_build(monkeypatch, chroma_dir):
    """把建库流程里"真正干活"的步骤换成打桩,只保留开库/关库的真实行为。"""
    import knowledge_base.service as service

    monkeypatch.setattr(service, "get_embedding_model", lambda **_kwargs: _DummyEmbeddings())
    monkeypatch.setattr(service, "ensure_doc_dir", lambda _dir: chroma_dir)
    monkeypatch.setattr(service, "load_corpus_result", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(service, "preprocess_files", lambda *_args, **_kwargs: _FakePreprocessResult())
    monkeypatch.setattr(service, "_existing_corpus_document_ids", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(service, "ensure_processed_dir", lambda _dir: None)
    monkeypatch.setattr(service, "persist_preprocessing_result", lambda *_args, **_kwargs: None)
    return service


class _FakeChunk:
    def __init__(self) -> None:
        self.chunk_id = "1"
        self.doc_id = "1"
        self.metadata: dict = {}

    def model_dump(self, **_kwargs):
        return {"chunk_id": "1", "doc_id": "1", "metadata": {}, "text": "正文", "relative_path": "a.txt"}


class _FakePreprocessResult:
    def __init__(self) -> None:
        self.chunks = [_FakeChunk()]
        self.documents: list = []


def test_build_corpus_db_closes_everything_when_writing_fails(tmp_path, monkeypatch) -> None:
    """``_add_documents`` 失败(磁盘/权限/取消)后不能把客户端留下。"""
    chroma_dir = tmp_path / "chroma_db"
    service = _stub_heavy_build(monkeypatch, chroma_dir)
    monkeypatch.setattr(service, "artifact_to_document", lambda _chunk: Document(page_content="正文", metadata={}))

    def boom(*_args, **_kwargs):
        raise RuntimeError("write failed")

    monkeypatch.setattr(service, "_add_documents", boom)

    with pytest.raises(RuntimeError, match="write failed"):
        service.build_corpus_vector_db("测试库", file_paths=[tmp_path / "a.txt"], db_path=str(chroma_dir))

    _assert_removable(chroma_dir)


def test_build_corpus_db_closes_everything_when_cancelled_after_opening(tmp_path, monkeypatch) -> None:
    """开库之后再收到取消信号,同样不能把客户端留下。"""
    chroma_dir = tmp_path / "chroma_db"
    service = _stub_heavy_build(monkeypatch, chroma_dir)
    monkeypatch.setattr(service, "artifact_to_document", lambda _chunk: Document(page_content="正文", metadata={}))

    # 精确构造"库已经打开之后才取消":开库前 is_set() 必须为 False,
    # 一旦 _existing_corpus_document_ids 被调用(说明库已经开了)就转为 True。
    state = {"opened": False}
    monkeypatch.setattr(
        service,
        "_existing_corpus_document_ids",
        lambda *_args, **_kwargs: state.__setitem__("opened", True) or [],
    )

    class _CancelAfterOpening:
        def is_set(self) -> bool:
            return bool(state["opened"])

    with pytest.raises(OperationCancelled):
        service.build_corpus_vector_db(
            "测试库",
            file_paths=[tmp_path / "a.txt"],
            db_path=str(chroma_dir),
            cancel_event=_CancelAfterOpening(),
        )

    assert chroma_dir.exists(), "场景无效:取消发生在开库之前,库目录都没建起来"
    _assert_removable(chroma_dir)


def test_incremental_update_closes_everything_when_preprocessing_fails(tmp_path, monkeypatch) -> None:
    """增量更新在预处理阶段失败(LLM 报错/取消)时不能把客户端留下。"""
    chroma_dir = tmp_path / "chroma_db"
    _build_index(chroma_dir)
    service = _stub_heavy_build(monkeypatch, chroma_dir)
    # 打开已有库时会按库元数据选编码器;这里用假 embedding,避免依赖 SILICONFLOW_API_KEY。
    monkeypatch.setattr(vectorstore, "get_embedding_model", lambda **_kwargs: _DummyEmbeddings())
    monkeypatch.setattr(service, "_quick_load_text", lambda path, _dir: {"relative_path": "a.txt", "normalized_sha1": "x"})

    def boom(*_args, **_kwargs):
        raise RuntimeError("preprocess failed")

    monkeypatch.setattr(service, "preprocess_files", boom)

    with pytest.raises(RuntimeError, match="preprocess failed"):
        service.update_corpus_vector_db_incremental(
            "测试库", file_paths=[tmp_path / "a.txt"], db_path=str(chroma_dir)
        )

    _assert_removable(chroma_dir)


def test_load_vector_db_closes_the_client_when_collection_creation_fails(tmp_path, monkeypatch) -> None:
    """``Chroma(...)`` 构造失败(如非法集合名)时,内部已建好的 client 不能泄漏。"""
    chroma_dir = tmp_path / "chroma_db"
    chroma_dir.mkdir()
    monkeypatch.setattr(vectorstore, "get_embedding_model", lambda **_kwargs: _DummyEmbeddings())
    # chroma 不接受的集合名 → get_or_create_collection 抛错
    monkeypatch.setattr(vectorstore, "CHROMA_COLLECTION_NAME", "bad/name/with/slashes")
    monkeypatch.setattr(vectorstore, "COLLECTION_METADATA", {"description": "x", "embedding_model": "m"})
    close = Mock(wraps=vector_repo.close_chroma_client)
    monkeypatch.setattr(vector_repo, "close_chroma_client", close)

    with pytest.raises(InvalidArgumentError):
        vectorstore.load_vector_db(str(chroma_dir))

    close.assert_called_once()
    # Allow transient Windows locks within the same bounds as a normal rebuild.
    _remove_directory_with_retry(chroma_dir)
    assert not chroma_dir.exists()


def test_read_collection_info_warns_when_metadata_is_unreadable_but_db_exists(tmp_path, caplog) -> None:
    """目录确实是个 Chroma 库却读不到元数据时,必须留 warning(否则等于静默退回标签)。"""
    chroma_dir = tmp_path / "chroma_db"
    chroma_dir.mkdir()
    (chroma_dir / "chroma.sqlite3").write_bytes(b"not a real sqlite db")

    with caplog.at_level("WARNING"):
        info = vectorstore.read_collection_info(chroma_dir)

    assert info.available is False
    assert any("falling back to the configured embedding model" in record.message for record in caplog.records)


def test_read_collection_info_is_quiet_when_there_is_no_database(tmp_path, caplog) -> None:
    """"还没有建库"是正常状态,不该刷 warning。"""
    with caplog.at_level("WARNING"):
        info = vectorstore.read_collection_info(tmp_path / "nope")

    assert info.available is False
    assert caplog.records == []


def test_missing_collection_warns_only_if_the_directory_is_a_database(tmp_path, caplog) -> None:
    """库存在但没有目标集合(比如换了集合名)也算"读不到",要能被看见。"""
    chroma_dir = tmp_path / "chroma_db"
    _build_index(chroma_dir)

    with caplog.at_level("WARNING"):
        info = vectorstore.read_collection_info(chroma_dir, collection_name="some-other-collection")

    assert info.available is False
    assert any("falling back to the configured embedding model" in record.message for record in caplog.records)


def test_remove_directory_with_retry_retries_transient_permission_error(tmp_path, monkeypatch) -> None:
    """Windows 句柄释放有延迟:瞬时 PermissionError 必须重试,成功后不再抛。"""
    target = tmp_path / "chroma_db"
    target.mkdir()
    (target / "chroma.sqlite3").write_text("x", encoding="utf-8")

    attempts: list[int] = []
    real_rmtree = shutil.rmtree

    def flaky_rmtree(path, *args, **kwargs):
        attempts.append(1)
        if len(attempts) < 3:
            raise PermissionError(32, "The process cannot access the file")
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr("knowledge_base.service.shutil.rmtree", flaky_rmtree)
    monkeypatch.setattr("knowledge_base.service.time.sleep", lambda _seconds: None)

    _remove_directory_with_retry(target)

    assert len(attempts) == 3
    assert not target.exists()


def test_remove_directory_with_retry_raises_when_the_lock_is_permanent(tmp_path, monkeypatch) -> None:
    """真的长期占用时要抛出原异常,不能假装删成功了。"""
    target = tmp_path / "chroma_db"
    target.mkdir()

    def always_locked(*_args, **_kwargs):
        raise PermissionError(32, "The process cannot access the file")

    monkeypatch.setattr("knowledge_base.service.shutil.rmtree", always_locked)
    monkeypatch.setattr("knowledge_base.service.time.sleep", lambda _seconds: None)

    with pytest.raises(PermissionError):
        _remove_directory_with_retry(target, attempts=3)
