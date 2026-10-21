from __future__ import annotations

import time
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Event

from openai import OpenAI

from core import OperationCancelled, get_logger, raise_if_cancelled
from core.http_headers import provider_headers

from .config import (
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_CONCURRENCY,
    EMBEDDING_MAX_RETRIES,
    EMBEDDING_REQUEST_TIMEOUT,
    embedding_api_base,
    embedding_api_key,
    embedding_model,
    embedding_collection_metadata,
    LATE_CHUNKING_DEVICE,
    LATE_CHUNKING_CACHE_DIR,
)
from .pacing import RequestPacer as _RequestPacer
from .pacing import backoff_seconds as _backoff_seconds
from .pacing import is_rate_limit_error as _is_rate_limit_error

logger = get_logger(__name__)

# 心跳最小间隔(秒):建库批次很多时,避免日志刷屏
_HEARTBEAT_INTERVAL = 30.0


class CompatibleOpenAIEmbeddings:
    def __init__(
        self,
        *,
        model: str,
        openai_api_key: str,
        openai_api_base: str,
        chunk_size: int,
        timeout: float = EMBEDDING_REQUEST_TIMEOUT,
        concurrency: int = EMBEDDING_CONCURRENCY,
        max_retries: int = EMBEDDING_MAX_RETRIES,
        cancel_event: Event | None = None,
    ) -> None:
        self.model = model
        self.chunk_size = chunk_size
        # openai 客户端底层 httpx 连接池线程安全,可被多线程共享
        # default_headers:opencode 地址自动带上会话标识,其余地址附加用户自定义请求头
        self.client = OpenAI(
            api_key=openai_api_key,
            base_url=openai_api_base,
            timeout=timeout,
            default_headers=provider_headers(openai_api_base),
        )
        self.concurrency = max(1, int(concurrency))
        self.max_retries = max(1, int(max_retries))
        self.cancel_event = cancel_event
        # 同一次 embed_documents 内所有线程共享;跨调用不共享(每次建库独立摸水位)
        self._pacer = _RequestPacer()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise_if_cancelled(self.cancel_event)
        if not texts:
            return []

        batches = [texts[start : start + self.chunk_size] for start in range(0, len(texts), self.chunk_size)]
        total = len(texts)
        n_batches = len(batches)
        workers = max(1, min(self.concurrency, n_batches))
        logger.info(
            "Embedding %d chunks in %d batches (model=%s, batch_size=%d, concurrency=%d).",
            total, n_batches, self.model, self.chunk_size, workers,
        )

        # 按批次索引回填,保证拼接顺序与输入一致(并发完成顺序是乱的)
        results: list[list[list[float]] | None] = [None] * n_batches
        completed_chunks = 0
        last_heartbeat = time.monotonic()

        def _record(batch_index: int, vectors: list[list[float]]) -> None:
            nonlocal completed_chunks, last_heartbeat
            results[batch_index] = vectors
            completed_chunks += len(vectors)
            now = time.monotonic()
            if now - last_heartbeat >= _HEARTBEAT_INTERVAL:
                last_heartbeat = now
                logger.info("Embedding heartbeat: %d / %d chunks done.", completed_chunks, total)

        if workers == 1:
            for batch_index, batch in enumerate(batches):
                _record(batch_index, self._embed_batch_with_retry(batch, batch_index, n_batches))
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                future_to_index = {
                    pool.submit(self._embed_batch_with_retry, batch, batch_index, n_batches): batch_index
                    for batch_index, batch in enumerate(batches)
                }
                # fut.result() 会把批次内重试耗尽后的异常重新抛出,让建库整体失败
                # 而非静默产出不完整向量(embedding 的完整性比"尽量跑完"更重要)。
                try:
                    for fut in as_completed(future_to_index):
                        batch_index = future_to_index[fut]
                        _record(batch_index, fut.result())
                except Exception:
                    if self.cancel_event is not None:
                        self.cancel_event.set()
                    for future in future_to_index:
                        future.cancel()
                    raise

        raise_if_cancelled(self.cancel_event)
        logger.info("Embedding completed for %d chunks.", total)
        embeddings: list[list[float]] = []
        for vectors in results:
            embeddings.extend(vectors or [])
        return embeddings

    def embed_query(self, text: str) -> list[float]:
        raise_if_cancelled(self.cancel_event)
        # 查询热路径:单批、不打建库日志,避免每次提问刷屏
        return self._embed_batch_with_retry([text], 0, 1, quiet=True)[0]

    def _embed_batch_with_retry(
        self,
        batch: list[str],
        batch_index: int,
        n_batches: int,
        *,
        quiet: bool = False,
    ) -> list[list[float]]:
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            raise_if_cancelled(self.cancel_event)
            # 占一个发送时间片:并发数只决定排队长度,实际速率由自适应间隔控制
            self._pacer.acquire(self.cancel_event)
            try:
                response = self.client.embeddings.create(model=self.model, input=batch)
                vectors = [item.embedding for item in response.data]
                if len(vectors) != len(batch):
                    raise RuntimeError(
                        f"embedding count mismatch: got {len(vectors)} for {len(batch)} inputs"
                    )
                self._pacer.on_success()
                return vectors
            except OperationCancelled:
                raise
            except Exception as exc:  # noqa: BLE001 — 需要对任意网络/解析异常重试
                last_exc = exc
                rate_limited = _is_rate_limit_error(exc)
                if attempt < self.max_retries:
                    sleep_s = _backoff_seconds(attempt, rate_limited)
                    if rate_limited:
                        # 关键:让**所有**线程一起冷到窗口打开,而不是各自睡各自的;
                        # 同时把自身间隔翻倍,下一轮就不至于再打满
                        self._pacer.on_rate_limit(sleep_s)
                    logger.warning(
                        "Embedding batch %d/%d failed (attempt %d/%d): %s; retrying in %.1fs.",
                        batch_index + 1, n_batches, attempt, self.max_retries, exc, sleep_s,
                    )
                    if self.cancel_event is not None:
                        if self.cancel_event.wait(sleep_s):
                            raise_if_cancelled(self.cancel_event)
                    else:
                        time.sleep(sleep_s)
                elif not quiet:
                    logger.error(
                        "Embedding batch %d/%d failed after %d attempts: %s",
                        batch_index + 1, n_batches, self.max_retries, exc,
                    )
        assert last_exc is not None
        raise last_exc


def get_embedding_model(*, cancel_event: Event | None = None, collection_metadata: dict | None = None):
    metadata = collection_metadata if collection_metadata is not None else embedding_collection_metadata()
    mode = metadata.get("embedding_mode", "api")
    if mode == "late_chunking":
        from .late_chunking import LateChunkingEmbeddings

        if metadata.get("embedding_pooling") != "mean":
            raise RuntimeError("当前 late chunking 实现只支持 mean pooling，请重新建库。")
        return LateChunkingEmbeddings(
            model=str(metadata["embedding_model"]),
            window_tokens=int(metadata["late_chunking_window_tokens"]),
            overlap_tokens=int(metadata["late_chunking_overlap_tokens"]),
            device=os.getenv("RAG_LATE_CHUNKING_DEVICE", LATE_CHUNKING_DEVICE),
            cache_dir=os.getenv("RAG_LATE_CHUNKING_CACHE_DIR", str(LATE_CHUNKING_CACHE_DIR)),
            cancel_event=cancel_event,
        )
    if mode != "api":
        raise RuntimeError(f"无法识别向量库编码模式：{mode}")
    api_key = embedding_api_key()
    if not api_key:
        raise RuntimeError("Missing SILICONFLOW_API_KEY, cannot create embedding model.")
    return CompatibleOpenAIEmbeddings(
        model=str(metadata.get("embedding_model") or embedding_model()),
        openai_api_key=api_key,
        openai_api_base=embedding_api_base(),
        chunk_size=EMBEDDING_BATCH_SIZE,
        cancel_event=cancel_event,
    )
