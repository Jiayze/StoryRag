from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document

from core import get_logger

logger = get_logger(__name__)

@dataclass(frozen=True)
class CollectionInfo:
    """向量库里真实记录的信息,来源是建库时写入的集合元数据。"""

    embedding_model: str = ""
    vector_count: int = 0
    available: bool = False
    embedding_mode: str = "api"
    embedding_pooling: str = "provider"
    late_chunking_window_tokens: int = 0
    late_chunking_overlap_tokens: int = 0


@dataclass(slots=True)
class ChromaRepository:
    db: Chroma

    @staticmethod
    def inspect_collection(path: Path, collection_name: str) -> CollectionInfo:
        return _inspect_collection(path, collection_name)

    @staticmethod
    def corpus_id_sets(path: Path, collection_name: str, names: list[str]) -> dict[str, set[str]]:
        """Read only identifiers, without creating a missing collection or loading an embedding model."""
        if not names or not _looks_like_chroma_db(path):
            return {}
        client = chromadb.PersistentClient(path=str(path))
        try:
            collection = client.get_collection(collection_name, embedding_function=None)
            return {name: set(collection.get(where={"corpus_name": name}, include=[])["ids"]) for name in names}
        except chromadb.errors.NotFoundError:
            return {}
        finally:
            close_chroma_client(client)

    @staticmethod
    def open(
        path: Path,
        collection_name: str,
        configuration: dict,
        collection_metadata: Callable[[], dict],
        embedding_factory: Callable[[dict], Any],
    ) -> Chroma:
        client = chromadb.PersistentClient(path=str(path))
        try:
            try:
                collection = client.get_collection(collection_name, embedding_function=None)
            except chromadb.errors.NotFoundError:
                metadata = collection_metadata()
            else:
                metadata = collection.metadata or {}
            return Chroma(
                client=client,
                collection_name=collection_name,
                embedding_function=embedding_factory(metadata),
                collection_metadata=metadata,
                collection_configuration=configuration,
            )
        except BaseException:
            close_chroma_client(client)
            raise

    def count(self) -> int:
        return int(self.db._collection.count())

    def get(self, **kwargs: Any) -> Any:
        return self.db._collection.get(**kwargs)

    def query(self, **kwargs: Any) -> Any:
        return self.db._collection.query(**kwargs)

    def update(self, **kwargs: Any) -> None:
        self.db._collection.update(**kwargs)

    def upsert(self, *, ids: list, documents: list, metadatas: list, embeddings: list) -> None:
        client = getattr(self.db, "_client", None)
        batch_size = client.get_max_batch_size() if client is not None else max(1, len(ids))
        for start in range(0, len(ids), batch_size):
            batch = slice(start, start + batch_size)
            self.db._collection.upsert(
                ids=ids[batch], documents=documents[batch], metadatas=metadatas[batch], embeddings=embeddings[batch]
            )

    @property
    def max_batch_size(self) -> int:
        return self.db._client.get_max_batch_size()

    @property
    def embedding_function(self):
        return getattr(self.db, "_embedding_function", None)

    @embedding_function.setter
    def embedding_function(self, replacement) -> None:
        self.db._embedding_function = replacement

    @property
    def collection_type(self) -> type:
        return type(self.db._collection)

    def validate_embedding_configuration(self, expected: dict[str, object]) -> None:
        actual = self.db._collection.metadata or {}
        actual_mode = actual.get("embedding_mode", "api")
        if "late_chunking" not in (actual_mode, expected["embedding_mode"]):
            return
        keys = ("embedding_model", "embedding_mode", "embedding_pooling",
                "late_chunking_window_tokens", "late_chunking_overlap_tokens")
        defaults = {"embedding_mode": "api", "embedding_pooling": "provider",
                    "late_chunking_window_tokens": 0, "late_chunking_overlap_tokens": 0}
        if any(actual.get(key, defaults.get(key, "")) != expected.get(key, defaults.get(key, "")) for key in keys):
            raise RuntimeError("向量库的编码模式、模型或池化/窗口配置与当前设置不同，请使用独立目录或完整重建向量库。")


def close_chroma_client(client: object | None) -> None:
    """关闭 chromadb 客户端,释放它对底层共享 System 的引用。

    **必须**走官方的 ``Client.close()``:Chroma 用引用计数管理共享 System,
    ``close()`` 会先释放内部 admin client 的引用、再释放自身引用,只有**最后一个**
    引用关闭时才真正停掉 System。裸 ``del`` / ``gc.collect()`` 都不会释放
    SQLite / HNSW 文件句柄(Windows 上表现为后续 ``rmtree`` 报 WinError 32)。

    仅在客户端没有 ``close()`` 时才退回旧的 ``stop()`` + ``_release_system()`` 写法。
    """
    if client is None:
        return

    close = getattr(client, "close", None)
    if callable(close):
        try:
            close()
            return
        except Exception:  # noqa: BLE001 — 关闭失败不应影响主流程
            logger.debug("Failed to close Chroma client cleanly.", exc_info=True)

    # 兜底路径整体包一层:``getattr(client, "_system", None)`` 自己就可能抛
    # (属性是 property 时),而本函数经常在 ``finally`` 里调用 —— 一旦抛出就会用
    # 新异常覆盖掉真正的原始异常。
    try:
        system = getattr(client, "_system", None)
        if system is not None:
            system.stop()
        identifier = getattr(client, "_identifier", None)
        release_system = getattr(client, "_release_system", None)
        if identifier is not None and callable(release_system):
            release_system(identifier)
    except Exception:  # noqa: BLE001
        logger.debug("Failed to release Chroma client via the legacy path.", exc_info=True)


def close_vector_db(vector_db: object | None) -> None:
    """关闭 langchain ``Chroma`` 包装对象(或裸 chromadb 客户端)。

    只用于"自己打开的"对象;调用方通过参数传进来的向量库不归这里管
    (目前没有这样的生产调用点)。
    """
    if vector_db is None:
        return
    client = getattr(vector_db, "_client", None)
    close_chroma_client(client if client is not None else vector_db)


def _looks_like_chroma_db(path: Path) -> bool:
    """目录里是否有 Chroma 的持久化数据库文件。"""
    try:
        return (path / "chroma.sqlite3").is_file()
    except OSError:  # pragma: no cover — 目录不可访问时按"不是库"处理
        return False


def _inspect_collection(path: Path, name: str) -> CollectionInfo:
    """只读读取持久化的集合元数据(不调用 embedding、不需要 API key、不抛异常)。

    这是"库里的向量到底是哪个模型算出来的"唯一可信来源:
    - 代码侧的 ``COLLECTION_METADATA`` 只是**配置标签**,保存设置就会变;
    - Chroma 只在集合**创建**那一刻写入 metadata,之后传入的新值会被忽略,
      所以标签可能与向量不一致。

    读不到时调用方会回退到配置标签(等于重新引入"标签当事实"),因此:
    - 目录确实是个 Chroma 库却读失败 → ``warning`` 并说明将回退;
    - 目录不存在 / 不是库 → ``debug``(正常的"还没有库")。

    客户端**总会**被关闭:Chroma 的共享 System 会一直持有文件句柄,不关会让
    Windows 上的强制重建(``shutil.rmtree``)报 WinError 32。
    """
    if not _looks_like_chroma_db(path):
        return CollectionInfo()

    client = None
    try:
        client = chromadb.PersistentClient(path=str(path))
        collection = client.get_collection(name, embedding_function=None)
        metadata = getattr(collection, "metadata", None)
        model = ""
        if isinstance(metadata, dict):
            model = str(metadata.get("embedding_model", "") or "").strip()
        try:
            vector_count = int(collection.count())
        except Exception:  # noqa: BLE001 — 元数据读到了就先返回,计数失败不算致命
            vector_count = 0
        metadata = metadata if isinstance(metadata, dict) else {}
        return CollectionInfo(
            embedding_model=model,
            vector_count=vector_count,
            available=True,
            embedding_mode=str(metadata.get("embedding_mode", "api")),
            embedding_pooling=str(metadata.get("embedding_pooling", "provider")),
            late_chunking_window_tokens=int(metadata.get("late_chunking_window_tokens", 0)),
            late_chunking_overlap_tokens=int(metadata.get("late_chunking_overlap_tokens", 0)),
        )
    except Exception as exc:  # noqa: BLE001 — 读不到就当作"未知",不能影响导出/导入主流程
        if _looks_like_chroma_db(path):
            logger.warning(
                "Vector collection metadata is unreadable (%s: %s); "
                "falling back to the configured embedding model label.",
                type(exc).__name__,
                exc,
            )
        else:
            logger.debug("No readable vector collection at %s: %s", path, exc)
        return CollectionInfo()
    finally:
        close_chroma_client(client)


def embed_query_once(db: Chroma, query: str) -> list[float]:
    embedding_function = ChromaRepository(db).embedding_function
    if embedding_function is None:
        raise RuntimeError("Vector DB has no embedding function configured.")
    if hasattr(embedding_function, "embed_query"):
        return embedding_function.embed_query(query)
    if hasattr(embedding_function, "embed_documents"):
        return embedding_function.embed_documents([query])[0]
    raise RuntimeError("Embedding function does not support query embedding.")


def similarity_search_with_score_by_embedding(
    db: Chroma,
    embedding: list[float],
    *,
    k: int,
    filter: dict | None = None,
    where_document: dict | None = None,
) -> list[tuple[Document, float]]:
    return db.similarity_search_by_vector_with_relevance_scores(
        embedding,
        k=k,
        filter=filter,
        where_document=where_document,
    )


def similarity_search_by_embedding(
    db: Chroma,
    embedding: list[float],
    *,
    k: int,
    filter: dict | None = None,
    where_document: dict | None = None,
) -> list[Document]:
    return db.similarity_search_by_vector(
        embedding,
        k=k,
        filter=filter,
        where_document=where_document,
    )
