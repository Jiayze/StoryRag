"""共享的请求节流与重试工具。

为什么单独抽一个模块
--------------------
免费档的限流不是"偶发错误",而是**常态约束**:

* embedding(``BAAI/bge-m3``)和 rerank(``BAAI/bge-reranker-v2-m3``)**都有 TPM
  (每分钟 token)限流**,而且额度很小 —— 一次请求动辄上万 token,几个线程并发
  几秒内就能把一分钟的配额打光。
* 一旦打光,秒级退避(1/2/4s)完全没用:窗口是 **60 秒**,窗口没到发一次撞一次。
  实测 3 并发跑 3801 块,10 秒内刷出 40+ 条 429。
* 更糟的是"各退各的":一个线程撞限流,其它线程继续发请求把窗口继续顶满,
  于是全体进入重试风暴。

所以需要的不是"重试",而是**主动限速 + 集体冷却**。两个模块用的是同一套逻辑
(见 :mod:`retrieval.embedding` 与 :mod:`retrieval.reranking`),抽到这里以免
各写一份慢慢走样。
"""

from __future__ import annotations

import random
import threading
import time
from threading import Event

from core import raise_if_cancelled

# 普通错误(网络抖动 / 5xx)退避:第 n 次失败后等 base * 2**(n-1),上限 cap
DEFAULT_BACKOFF_BASE = 1.0
DEFAULT_BACKOFF_CAP = 30.0
# 限流专用退避:TPM 的统计窗口是 60 秒,退避必须跟窗口同量级才有意义
RATE_LIMIT_BACKOFF_BASE = 20.0
RATE_LIMIT_BACKOFF_CAP = 90.0


def backoff_seconds(
    attempt: int,
    rate_limited: bool,
    *,
    base: float = DEFAULT_BACKOFF_BASE,
    cap: float = DEFAULT_BACKOFF_CAP,
) -> float:
    """算第 ``attempt`` 次失败后的等待时长;限流走一套更长的曲线。

    末尾加 0~30% 抖动:多线程同时退避会把请求又挤成一堆(wave),抖动打散它们。
    """
    if rate_limited:
        base, cap = RATE_LIMIT_BACKOFF_BASE, RATE_LIMIT_BACKOFF_CAP
    delay = min(cap, base * (2 ** (attempt - 1)))
    return delay * (1.0 + random.random() * 0.3)


def is_rate_limit_error(exc: Exception) -> bool:
    """429 / TPM 限流判定。openai SDK 的 ``RateLimitError`` 带 ``status_code``。"""
    if getattr(exc, "status_code", None) == 429:
        return True
    text = str(exc)
    return "429" in text or "TPM limit" in text or "rate limit" in text.lower()


def is_retriable_status(status_code: int) -> bool:
    """429 与 5xx 值得重试;其余(401/403/400/余额不足)重试无意义。"""
    return status_code == 429 or status_code >= 500


def sleep(seconds: float, cancel_event: Event | None = None) -> None:
    """可取消的休眠。"""
    if seconds <= 0:
        return
    if cancel_event is not None:
        if cancel_event.wait(seconds):
            raise_if_cancelled(cancel_event)
    else:
        time.sleep(seconds)


class RequestPacer:
    """自适应请求限速器 —— 不预设账号配额,自己摸。

    它怎么工作
    ----------
    1. **预留式排队**:每个线程发请求前先"占一个发送时刻"(``_next_at``),发送
       间隔就是当前 ``_interval``。并发数只决定队列长度,不再等于实际压力。
    2. **AIMD 自适应**:成功一次就把间隔乘 0.9(小幅加快);撞一次 429 就把间隔
       翻倍(大幅放慢)并让**所有线程**冷到窗口打开。两者夹逼几轮后,间隔会稳定
       在"刚好不撞限流"的水位 —— 不需要事先知道 TPM 配额,也不怕免费/付费档
       配额不同。

    实例**不跨调用共享**:一次建库、一次评测各自摸自己的水位。
    """

    def __init__(
        self,
        *,
        initial_interval: float = 0.4,
        min_interval: float = 0.05,
        max_interval: float = 12.0,
    ) -> None:
        self._lock = threading.Lock()
        self._interval = initial_interval
        self._min_interval = min_interval
        self._max_interval = max_interval
        self._next_at = 0.0
        self._cooldown_until = 0.0

    def acquire(self, cancel_event: Event | None = None) -> None:
        """取一个发送许可(可能阻塞到自己的时间片)。

        注意只**占一次**时间片就睡到那一刻 —— 不能写成"循环里不断重占",
        那样 ``_next_at`` 每轮都被再推后一个 ``_interval``,而 ``now`` 永远追不上,
        会变成死循环。
        """
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next_at, self._cooldown_until)
            self._next_at = start + self._interval
            delay = start - now
        sleep(delay, cancel_event)

    def on_success(self) -> None:
        with self._lock:
            self._interval = max(self._min_interval, self._interval * 0.9)

    def on_rate_limit(self, cooldown: float) -> None:
        """撞限流:放慢自身节奏,并让全体线程一起冷到窗口打开。"""
        with self._lock:
            self._interval = min(self._max_interval, max(self._interval * 2.0, self._min_interval))
            self._cooldown_until = max(self._cooldown_until, time.monotonic() + cooldown)

    @property
    def interval(self) -> float:
        with self._lock:
            return self._interval
