"""Bounded, in-memory jobs for one local Chroma owner."""

from __future__ import annotations

import logging
import secrets
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, RLock
from time import monotonic
from uuid import uuid4

from fastapi import HTTPException

from core import OperationCancelled
from llm.answering import AnswerGenerationError
from qa.evidence import EvidenceBudgetError

from . import library
from .contracts import Request, Scope

logger = logging.getLogger(__name__)
ACTIVE = {"queued", "running", "cancelling"}


@dataclass
class Job:
    kind: str
    request: Request
    id: str = field(default_factory=lambda: str(uuid4()))
    status: str = "queued"
    phase: str = "等待执行"
    percent: int | None = None
    error: str | None = None
    result: dict | None = None
    cancel: Event = field(default_factory=Event)
    download: Path | None = None

    def update(self, percent: int, phase: str) -> None:
        if not self.cancel.is_set():
            self.percent = min(percent, 99)
            self.phase = phase

    def view(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "phase": self.phase,
            "percent": self.percent,
            "error": self.error,
            "question": getattr(self.request, "question", None),
            "result": self.result,
        }


@dataclass
class Session:
    directory: Path
    expires: float
    scope: Scope | None = None
    turns: OrderedDict = field(default_factory=OrderedDict)
    jobs: OrderedDict[str, Job] = field(default_factory=OrderedDict)
    previews: dict = field(default_factory=dict)
    current: Job | None = None

    def set_scope(self, scope: Scope | None) -> None:
        if self.scope != scope:
            self.clear()
            self.scope = scope

    def clear(self) -> None:
        self.turns.clear()
        for job in list(self.jobs.values()):
            if job.kind == "question":
                job.cancel.set()
                del self.jobs[job.id]
        if self.current and self.current.kind == "question":
            self.current = None

    def turn(self, answer_id: str):
        if answer_id not in self.turns:
            raise HTTPException(404, "回答不存在或已超出当前阅读范围。")
        return self.turns[answer_id]

    def evidence(self, answer_id: str, evidence_id: str) -> dict:
        evidence = self.turn(answer_id)[1].get(evidence_id)
        if evidence is None:
            raise HTTPException(404, "引用已失效，请重新提问。")
        return evidence

    def job(self, job_id: str) -> Job:
        if job_id not in self.jobs:
            raise HTTPException(404, "未找到该会话的任务。")
        return self.jobs[job_id]


class Runtime:
    def __init__(self) -> None:
        self.lock = RLock()
        self.directory = TemporaryDirectory(prefix="storyrag-web-")
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="storyrag")
        self.codes: dict[str, float] = {}
        self.sessions: dict[str, Session] = {}
        self.pending = 0
        self.writing = False
        self.closed = False
        self._library: dict | None = None

    def invite(self) -> str:
        with self.lock:
            self.codes = {key: expiry for key, expiry in self.codes.items() if expiry > monotonic()}
            if len(self.codes) >= 8:
                raise HTTPException(429, "未使用的启动链接过多。")
            code = secrets.token_urlsafe(32)
            self.codes[code] = monotonic() + 300
            return code

    def exchange(self, code: str) -> str:
        with self.lock:
            if self.codes.pop(code, 0) <= monotonic():
                raise HTTPException(401, "启动链接已过期或已使用，请从启动器打开。")
            self.sessions = {key: session for key, session in self.sessions.items() if session.expires > monotonic()}
            if len(self.sessions) >= 12:
                raise HTTPException(429, "已达到会话上限。")
            key = secrets.token_urlsafe(32)
            path = Path(self.directory.name) / uuid4().hex
            path.mkdir()
            self.sessions[key] = Session(path, monotonic() + 8 * 3600)
            return key

    def authenticate(self, token: str) -> Session:
        with self.lock:
            session = self.sessions.get(token)
            if session is None or session.expires <= monotonic() or self.closed:
                raise HTTPException(401, "当前会话无效，请从启动器打开。")
            return session

    def catalog(self, *, allow_cached: bool = False) -> dict:
        with self.lock:
            if self.writing:
                if allow_cached and self._library is not None:
                    return self._library
                raise HTTPException(409, "书库正在写入，请稍后再试。")
            if self._library is None or self._library["version"] != library.revision():
                self._library = library.load_library()
                for session in self.sessions.values():
                    session.clear()
                    if session.scope:
                        try:
                            library.validate_scope(self._library, session.scope)
                        except HTTPException:
                            session.scope = None
            return self._library

    def idle(self) -> None:
        if self.pending:
            raise HTTPException(409, "有任务正在使用书库，请完成或取消后再试。")

    def submit(self, session: Session, kind: str, request: Request, prepare: Callable) -> dict:
        with self.lock:
            for previous in session.jobs.values():
                if previous.request.request_id == request.request_id:
                    if request != previous.request or previous.kind != kind:
                        raise HTTPException(409, "请求编号已用于其他操作。")
                    return previous.view()
            if self.closed or self.writing or self.pending >= 4:
                raise HTTPException(409, "书库忙，请稍后重试。")
            if session.current and session.current.status in ACTIVE:
                raise HTTPException(409, "本页已有任务进行中。")
            if kind != "question":
                self.idle()
            if self.catalog()["version"] != request.version:
                raise HTTPException(409, "书库已更新，请刷新后重试。")
            job = Job(kind, request)
            work = prepare(job)
            session.jobs[job.id] = job
            session.current = job
            while len(session.jobs) > 48:
                _, expired = session.jobs.popitem(last=False)
                if expired.download:
                    expired.download.unlink(missing_ok=True)
            self.pending += 1
            self.writing = kind == "import"
            self.executor.submit(self._execute, session, job, work)
            return job.view()

    def _finish_locked(self, job: Job, status: str, phase: str) -> None:
        # A poller seeing the terminal state must also see the updated catalog and queue.
        self.pending -= 1
        if job.kind == "import":
            self.writing = False
            if status == "succeeded":
                self._library = None
        job.status, job.phase = status, phase

    def _execute(self, session: Session, job: Job, work: Callable) -> None:
        try:
            with self.lock:
                if job.cancel.is_set():
                    raise OperationCancelled("cancelled")
                job.status = "running"
                job.phase = "正在处理"
            result = work()
            with self.lock:
                if job.kind == "question":
                    if job.cancel.is_set() or session.current is not job:
                        raise OperationCancelled("cancelled")
                    if library.revision() != job.request.version:
                        raise RuntimeError("library changed")
                    session.turns[job.id] = result
                    while len(session.turns) > 24:
                        session.turns.popitem(last=False)
                    job.result = {"answer_id": job.id}
                else:
                    job.result = result
                job.percent = 100
                self._finish_locked(job, "succeeded", "已完成")
        except OperationCancelled:
            with self.lock:
                self._finish_locked(job, "cancelled", "已取消")
        except BaseException as exc:
            # API errors never contain user text, filesystem paths, provider bodies or credentials.
            logger.warning("Local %s job failed (%s)", job.kind, type(exc).__name__)
            with self.lock:
                if job.cancel.is_set() and job.kind == "question":
                    self._finish_locked(job, "cancelled", "已取消")
                else:
                    self._finish_locked(job, "failed", "处理失败")
                    job.error = (
                        str(exc)
                        if isinstance(exc, (AnswerGenerationError, EvidenceBudgetError))
                        else {
                            "question": "问答失败，请检查模型配置和书库状态后重试。",
                            "import": "导入失败，请检查文件、模型配置和书库状态。",
                            "export": "导出失败，请确认原文与索引一致并检查可用空间。",
                        }[job.kind]
                    )
            if not isinstance(exc, Exception):
                raise

    def cancel_job(self, job: Job) -> dict:
        with self.lock:
            if job.status in ACTIVE:
                job.cancel.set()
                if job.kind == "question":
                    job.status, job.phase = "cancelled", "已取消"
                else:
                    job.status, job.phase = "cancelling", "正在取消"
            return job.view()

    def close(self) -> None:
        with self.lock:
            self.closed = True
            for session in self.sessions.values():
                for job in session.jobs.values():
                    if job.status in ACTIVE:
                        job.cancel.set()
        self.executor.shutdown(wait=True, cancel_futures=True)
        self.directory.cleanup()
