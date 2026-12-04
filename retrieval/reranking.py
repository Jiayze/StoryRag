"""第 6 路排序信号:cross-encoder 重排(SiliconFlow ``/v1/rerank``)。

定位
----
现有 :mod:`retrieval.ranking` 是**手写多特征线性融合**(dense / lexical /
metadata / summary / relation / position + 若干确定性 bonus)。它擅长"确定性
证据"(别名词表命中、人物词频、卷章位置、相邻块链接、role index、LLM 抽出的
关系),但**不理解句意** —— 同义改写、指代、隐含因果都抓不住。

cross-encoder 恰好相反:它把 (query, chunk) 拼在一起过一遍注意力,语义相关性
判断强得多,但没有任何"结构化先验"。所以两者是互补的:本模块**不替换**融合,
而是级联在融合分之上,作为一个可调权重的信号参与最终排序。

设计要点
--------
1. **默认关闭**:``RAG_RERANK_ENABLED=false`` 时 :func:`rerank_documents` 根本
   不会被调,检索行为与历史评测逐位一致。
2. **只重排 top-N**:cross-encoder 是 O(N) 前向,候选可能是多路并集的上千条。
   调用方按融合分截取前 N 名(``RAG_RERANK_TOP_N``)再送进来。
3. **失败降级**:任何网络/鉴权/余额问题都退化为"该位置得 None",由调用方决定
   不加分。**重排挂了不能把检索整条拖死**。
4. **结果缓存**:按 ``(model, query, document)`` 三级哈希落盘。重排分是
   (query, doc) **逐对独立**的(不像 BM25 依赖全库统计量),所以单条缓存可复用;
   这让"固定候选集、只扫 weight/fusion"的调参循环近乎零成本。
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

import httpx

from core import get_logger, raise_if_cancelled
from core.config import (
    DEFAULT_RERANK_BATCH,
    DEFAULT_RERANK_CACHE,
    DEFAULT_RERANK_MAX_RETRIES,
    DEFAULT_RERANK_MODEL,
    DEFAULT_RERANK_TIMEOUT,
    RERANK_CACHE_DIR,
)
from core.http_headers import provider_headers
from providers.pacing import RequestPacer, backoff_seconds, is_rate_limit_error, is_retriable_status, sleep

from .config import rerank_api_base, rerank_api_key

logger = get_logger(__name__)


class RerankUnavailable(RuntimeError):
    """重排服务不可用(缺 key / 网络失败 / 余额不足)。仅内部使用,不外抛。"""


_CLIENT_LOCK = threading.Lock()
_CLIENT: httpx.Client | None = None

# 重排同样是 TPM 限流的(``BAAI/bge-reranker-v2-m3`` 免费档额度很小)。
# 评测时几十上百个 query 连发很容易打满,所以也走自适应限速。
# 单条 rerank 请求 ≈ query + 40 段候选,起手间隔就取小一点。
_PACER = RequestPacer(initial_interval=0.15, min_interval=0.05, max_interval=15.0)

# 失败计数:重排是**静默降级**的(拿到 None 就不加分),如果不记账,
# 一次 429 风暴会让整批评测结果悄悄变差而看不出来。评测脚本靠它判断数据是否可信。
_STATS_LOCK = threading.Lock()
_STATS = {"requests": 0, "retries": 0, "failed_batches": 0, "missing_scores": 0}


def stats() -> dict[str, int]:
    """返回累计计数快照(requests / retries / failed_batches / missing_scores)。"""
    with _STATS_LOCK:
        return dict(_STATS)


def reset_stats() -> None:
    with _STATS_LOCK:
        for key in _STATS:
            _STATS[key] = 0


def _bump(key: str, delta: int = 1) -> None:
    with _STATS_LOCK:
        _STATS[key] = _STATS.get(key, 0) + delta


def _client() -> httpx.Client:
    """进程内复用单个 httpx.Client(连接池复用,避免每题重开 TCP)。"""
    global _CLIENT
    with _CLIENT_LOCK:
        if _CLIENT is None:
            # 超时按请求传,便于单次调用覆盖;信任环境代理(http_proxy)。
            _CLIENT = httpx.Client()
        return _CLIENT


def close_client() -> None:
    """释放连接池(测试/长驻脚本退出前调用)。"""
    global _CLIENT
    with _CLIENT_LOCK:
        if _CLIENT is not None:
            try:
                _CLIENT.close()
            except Exception:  # noqa: BLE001
                logger.debug("Failed to close rerank client cleanly.", exc_info=True)
            _CLIENT = None


# --------------------------------------------------------------------------- #
# 结果缓存                                                                      #
# --------------------------------------------------------------------------- #
def _digest(model: str, query: str, document: str) -> str:
    serialized = json.dumps(
        {"model": model, "query": query, "document": document},
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha1(serialized.encode("utf-8")).hexdigest()


def _cache_path(model: str, query: str, document: str) -> Path:
    return RERANK_CACHE_DIR / f"{_digest(model, query, document)}.json"


def _read_cache(path: Path) -> float | None:
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except FileNotFoundError:
        return None
    except Exception:  # noqa: BLE001 — 缓存损坏当未命中
        logger.debug("Failed to read rerank cache %s", path, exc_info=True)
        return None
    score = payload.get("score")
    if isinstance(score, (int, float)):
        return float(score)
    return None


def _write_cache(path: Path, score: float) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump({"score": score}, handle, ensure_ascii=False)
        tmp.replace(path)
    except Exception:  # noqa: BLE001 — 写缓存失败不影响主流程
        logger.debug("Failed to write rerank cache %s", path, exc_info=True)


# --------------------------------------------------------------------------- #
# 单批请求                                                                      #
# --------------------------------------------------------------------------- #
def _request_batch(
    query: str,
    documents: list[str],
    *,
    model: str,
    timeout: float,
    max_retries: int = DEFAULT_RERANK_MAX_RETRIES,
    cancel_event: threading.Event | None = None,
) -> list[float | None]:
    """一次 HTTP 调用(带重试);彻底失败返回全 None(不抛)。

    重试只针对**值得重试**的错误(429 / 5xx / 网络层);401/403/余额不足这类
    重试多少次都一样,直接放弃。
    """
    url = rerank_api_base().rstrip("/") + "/rerank"
    key = rerank_api_key()
    if not key:
        logger.warning("未配置 SILICONFLOW_API_KEY,重排跳过")
        return [None] * len(documents)

    body = {
        "model": model,
        "query": query,
        "documents": documents,
        # 显式给足 top_n:部分实现默认只返回前若干条,会静默截断我们的候选。
        "top_n": len(documents),
        "return_documents": False,
    }
    headers = {
        **provider_headers(url),
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "User-Agent": "storyrag/0.1.0",
    }

    for attempt in range(1, max(1, max_retries) + 1):
        raise_if_cancelled(cancel_event)
        _PACER.acquire(cancel_event)
        raise_if_cancelled(cancel_event)
        _bump("requests")
        response: httpx.Response | None = None
        failure: str | None = None
        try:
            response = _client().post(url, json=body, headers=headers, timeout=timeout)
        except Exception as exc:  # noqa: BLE001 — 网络层任何问题都降级
            raise_if_cancelled(cancel_event)
            failure = f"{exc.__class__.__name__}"
            rate_limited = is_rate_limit_error(exc)
        else:
            raise_if_cancelled(cancel_event)
            if response.status_code == 200:
                _PACER.on_success()
                try:
                    payload = response.json()
                except Exception:  # noqa: BLE001
                    logger.warning("重排响应不是合法 JSON,本轮不加分")
                    _bump("failed_batches")
                    return [None] * len(documents)
                return _parse_scores(payload, len(documents))
            failure = f"HTTP {response.status_code}: {(response.text or '')[:160]}"
            rate_limited = is_rate_limit_error(
                Exception(f"HTTP {response.status_code}: {response.text or ''}")
            )
            if not is_retriable_status(response.status_code):
                logger.warning("重排不可重试的失败(%s),本轮不加分", failure)
                _bump("failed_batches")
                return [None] * len(documents)

        if attempt >= max(1, max_retries):
            logger.warning("重排请求重试 %d 次仍失败(%s),本轮不加分", attempt, failure)
            _bump("failed_batches")
            return [None] * len(documents)

        wait_s = backoff_seconds(attempt, rate_limited, base=0.8, cap=30.0)
        if rate_limited:
            _PACER.on_rate_limit(wait_s)
        _bump("retries")
        logger.warning("重排请求失败(第 %d/%d 次):%s;%.1fs 后重试",
                       attempt, max_retries, failure, wait_s)
        sleep(wait_s, cancel_event)

    return [None] * len(documents)


def _parse_scores(payload: dict, expected: int) -> list[float | None]:
    scores: list[float | None] = [None] * expected
    for item in payload.get("results") or []:
        try:
            index = int(item["index"])
            score = float(item["relevance_score"])
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= index < expected:
            scores[index] = score
    missing = sum(1 for score in scores if score is None)
    if missing:
        _bump("missing_scores", missing)
        if missing == expected:
            logger.warning("重排响应里没有可用结果,本轮不加分")
    return scores


# --------------------------------------------------------------------------- #
# 对外入口                                                                      #
# --------------------------------------------------------------------------- #
def rerank_documents(
    query: str,
    documents: list[str],
    *,
    model: str | None = None,
    timeout: float | None = None,
    batch_size: int | None = None,
    use_cache: bool | None = None,
    cancel_event: threading.Event | None = None,
) -> list[float | None]:
    """给 ``documents`` 里每条按与 ``query`` 的相关性打分。

    返回与输入**等长**的列表,元素是 [0,1] 的分数或 None(该条没拿到分)。
    重排请求失败时降级，调用方取消时抛出 OperationCancelled。
    """
    raise_if_cancelled(cancel_event)
    if not documents:
        return []

    model = model or DEFAULT_RERANK_MODEL
    timeout = DEFAULT_RERANK_TIMEOUT if timeout is None else timeout
    batch_size = DEFAULT_RERANK_BATCH if batch_size is None else max(1, int(batch_size))
    use_cache = DEFAULT_RERANK_CACHE if use_cache is None else use_cache

    scores: list[float | None] = [None] * len(documents)
    pending: list[int] = []
    for index, text in enumerate(documents):
        if use_cache:
            cached = _read_cache(_cache_path(model, query, text))
            if cached is not None:
                scores[index] = cached
                continue
        pending.append(index)

    for start in range(0, len(pending), batch_size):
        chunk_indexes = pending[start : start + batch_size]
        texts = [documents[index] for index in chunk_indexes]
        batch_scores = _request_batch(query, texts, model=model, timeout=timeout, cancel_event=cancel_event)
        for offset, index in enumerate(chunk_indexes):
            score = batch_scores[offset]
            scores[index] = score
            if score is not None and use_cache:
                _write_cache(_cache_path(model, query, documents[index]), score)

    raise_if_cancelled(cancel_event)
    return scores


def healthcheck(*, model: str | None = None, timeout: float | None = None) -> bool:
    """发一条极小请求确认重排可用(探针/建库前自检用)。"""
    scores = rerank_documents(
        "测试",
        ["这是一段用于连通性自检的文本。"],
        model=model,
        timeout=timeout,
        use_cache=False,
    )
    return bool(scores) and scores[0] is not None
