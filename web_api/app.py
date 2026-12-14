"""Local web API. Only the launcher can mint the first short-lived sign-in code."""

from __future__ import annotations

from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from typing import Annotated
from uuid import UUID

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

import app_services as services

from . import library
from .contracts import Aliases, Export, Import, Launch, Preferences, Question, Scope
from .operations import prepare_export, prepare_import, prepare_question, preview_upload
from .runtime import ACTIVE, Runtime

STATIC = Path(__file__).parent / "static"


def create_app(port: int, *, runtime: Runtime | None = None, shutdown=None) -> FastAPI:
    runtime = runtime or Runtime()
    host = f"127.0.0.1:{port}"
    origin = f"http://{host}"

    @asynccontextmanager
    async def lifespan(_app):
        try:
            yield
        finally:
            runtime.close()

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    @app.middleware("http")
    async def boundary(request: Request, call_next):
        headers = request.headers
        try:
            if headers.getlist("host") != [host] or headers.get("sec-fetch-site") == "cross-site":
                raise HTTPException(403, "只接受本机页面请求。")
            if request.method not in {"GET", "HEAD"}:
                if headers.getlist("origin") != [origin]:
                    raise HTTPException(403, "请求来源不匹配。")
                size = headers.get("content-length", "")
                limit = 128 << 20 if request.url.path == "/api/imports/preview" else 128 << 10
                if not size.isdigit() or len(size) > 12 or int(size) > limit or "transfer-encoding" in headers:
                    raise HTTPException(413, "请求过大或未提供文件长度。")
            if request.url.path.startswith("/api/") and request.url.path != "/api/launch":
                auth = headers.get("authorization", "")
                request.state.session = runtime.authenticate(auth[7:] if auth.startswith("Bearer ") else "")
            response = await call_next(request)
        except HTTPException as exc:
            response = JSONResponse({"detail": exc.detail}, status_code=exc.status_code)
        except Exception:
            response = JSONResponse({"detail": "本机服务暂时无法完成操作。"}, status_code=500)
        response.headers.update(
            {
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
                "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; "
                "object-src 'none'; base-uri 'none'; form-action 'self'",
                "Cross-Origin-Resource-Policy": "same-origin",
            }
        )
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request, _exc):
        return JSONResponse({"detail": "输入格式不正确，请检查后重试。"}, status_code=422)

    @app.post("/api/launch")
    def launch(body: Launch):
        return {"token": runtime.exchange(body.code)}

    @app.post("/api/tabs")
    def new_tab():
        return {"code": runtime.invite()}

    @app.get("/api/library")
    def catalog():
        data = runtime.catalog(allow_cached=True)
        return {**data, "books": [{k: v for k, v in book.items() if k != "_documents"} for book in data["books"]]}

    @app.get("/api/session")
    def state(request: Request):
        session = request.state.session
        with runtime.lock:
            if not runtime.writing:
                runtime.catalog()
            return {
                "scope": session.scope,
                "turns": [turn for turn, _ in session.turns.values()],
                "current": session.current.view() if session.current else None,
            }

    @app.put("/api/scope")
    def choose_scope(request: Request, scope: Scope):
        session = request.state.session
        with runtime.lock:
            library.validate_scope(runtime.catalog(allow_cached=True), scope)
            if session.current and session.current.status in ACTIVE:
                raise HTTPException(409, "请先停止当前任务。")
            session.set_scope(scope)
        return scope

    @app.delete("/api/history")
    def clear(request: Request):
        with runtime.lock:
            request.state.session.clear()
        return {"cleared": True}

    @app.post("/api/questions", status_code=202)
    def question(request: Request, body: Question):
        session = request.state.session
        return runtime.submit(session, "question", body, partial(prepare_question, runtime, session, body))

    @app.get("/api/jobs/{job_id}")
    def job_status(request: Request, job_id: UUID):
        with runtime.lock:
            return request.state.session.job(str(job_id)).view()

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(request: Request, job_id: UUID):
        return runtime.cancel_job(request.state.session.job(str(job_id)))

    @app.get("/api/answers/{answer_id}/evidence/{evidence_id}")
    def evidence(request: Request, answer_id: UUID, evidence_id: str):
        session = request.state.session
        with runtime.lock:
            runtime.catalog()
            item = session.evidence(str(answer_id), evidence_id)
            turn, _ = session.turn(str(answer_id))
            return {
                "text": item["page_content"],
                "id": evidence_id,
                "quotes": [c for c in turn["citations"] if c["evidence_id"] == evidence_id],
            }

    @app.get("/api/settings")
    def get_settings():
        return library.settings_view()

    @app.put("/api/settings")
    def preferences(body: Preferences):
        with runtime.lock:
            runtime.idle()
            services.save_runtime_settings(
                {
                    "RAG_TOP_K": str(body.top_k),
                    "DEEPSEEK_MODEL": body.model,
                    "RAG_EXPAND_NEIGHBORS": str(body.expand_neighbors).lower(),
                    "RAG_QUERY_PREPROCESS_USE_DEEPSEEK": str(body.analyze_query).lower(),
                }
            )
            return library.settings_view()

    @app.get("/api/aliases")
    def get_aliases(request: Request, book: str):
        with runtime.lock:
            library.require_book(runtime.catalog(), book)
            scope = request.state.session.scope
            if scope and scope.through and book == scope.book:
                raise HTTPException(409, "阅读受限时不展示全书别名。")
            entries = services.load_alias_entries(book)
            if not isinstance(entries, list):
                raise HTTPException(409, "无法读取这本书的别名记录。")
            return [{"alias": e["alias"], "canonical": e["canonical"], "note": e.get("note", "")} for e in entries]

    @app.put("/api/aliases")
    def aliases(request: Request, body: Aliases):
        with runtime.lock:
            runtime.idle()
            get_aliases(request, body.book)
            return services.save_alias_entries(body.book, [item.model_dump() for item in body.entries])

    @app.post("/api/imports/preview")
    def preview(request: Request, files: Annotated[list[UploadFile], File()], book: Annotated[str, Form()] = ""):
        return preview_upload(runtime, request.state.session, book, files)

    @app.post("/api/imports", status_code=202)
    def import_files(request: Request, body: Import):
        session = request.state.session
        return runtime.submit(session, "import", body, partial(prepare_import, session, body))

    @app.post("/api/exports", status_code=202)
    def export_book(request: Request, body: Export):
        session = request.state.session
        return runtime.submit(session, "export", body, partial(prepare_export, runtime, session, body))

    @app.get("/api/jobs/{job_id}/download")
    def download(request: Request, job_id: UUID):
        job = request.state.session.job(str(job_id))
        if job.status != "succeeded" or job.kind != "export" or not job.download:
            raise HTTPException(404, "没有可下载的导出文件。")
        return FileResponse(job.download, media_type="application/zip", filename="storyrag.zip")

    @app.post("/api/shutdown")
    def stop():
        with runtime.lock:
            runtime.idle()
            if shutdown:
                shutdown()
        return {"stopping": True}

    if (STATIC / "index.html").is_file():
        app.mount("/", StaticFiles(directory=STATIC, html=True), name="reader")
    return app
