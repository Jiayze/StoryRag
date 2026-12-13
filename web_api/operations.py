from __future__ import annotations

import shutil
from time import monotonic
from uuid import uuid4

from fastapi import HTTPException, UploadFile

import app_services as services
from core import raise_if_cancelled
from knowledge_base.transactions import validate_name
from retrieval.reading import in_scope, scope_tag

from . import library
from .contracts import Export, Import, Question
from .runtime import Job, Runtime, Session


def prepare_question(runtime: Runtime, session: Session, request: Question, job: Job):
    scope = library.validate_scope(runtime.catalog(), request.scope)
    if request.scope != session.scope:
        raise HTTPException(409, "阅读范围已变化，请刷新页面。")
    text = request.question.strip()
    if not text:
        raise HTTPException(422, "请先输入问题。")
    pins = []
    for ref in request.pins:
        item = session.evidence(str(ref.answer_id), ref.evidence_id)
        if not in_scope(item["metadata"], scope):
            raise HTTPException(409, "固定原文已超出本次范围。")
        pins.append(item)
    history = []
    for turn, _ in list(session.turns.values())[-3:]:
        history.append({"role": "user", "content": turn["question"], "scope": scope_tag(scope)})
        if not turn["blocked"]:
            history.append({"role": "assistant", "content": turn["answer"], "scope": scope_tag(scope)})

    def run():
        payload = services.ask_story_question(
            question=text,
            search_scope=scope,
            question_history=history,
            selected_contexts=pins,
            cancel_event=job.cancel,
            progress_callback=job.update,
        )
        raise_if_cancelled(job.cancel)
        return library.build_turn(job.id, text, scope, payload)

    return run


def prepare_export(runtime: Runtime, session: Session, request: Export, job: Job):
    library.require_book(runtime.catalog(), request.book)
    path = session.directory / f"{job.id}.zip"

    def run():
        job.update(10, "正在核对原文并复制所选书的向量")
        info = services.export_knowledge_package(path, [request.book], cancel_event=job.cancel)
        job.download = path
        return {"book": request.book, "chunks": info["chunk_count"]}

    return run


def preview_upload(runtime: Runtime, session: Session, book: str, files: list[UploadFile]) -> dict:
    if not 1 <= len(files) <= 60:
        raise HTTPException(422, "一次请选择 1 至 60 份 TXT，或一个建库包。")
    with runtime.lock:
        runtime.idle()
        version = runtime.catalog()["version"]
        key = str(uuid4())
        stage = session.directory / key
        stage.mkdir()
        paths = []
        try:
            for upload in files:
                name = validate_name(upload.filename or "")
                path = stage / name
                if path.suffix.lower() not in {".txt", ".zip"} or any(
                    p.name.casefold() == name.casefold() for p in paths
                ):
                    raise ValueError("invalid file")
                with path.open("xb") as file:
                    shutil.copyfileobj(upload.file, file, length=1 << 20)
                paths.append(path)
            if len(paths) == 1 and paths[0].suffix.lower() == ".zip":
                info = services.inspect_knowledge_package(paths[0])
                names = [validate_name(n) for n in info["corpus_names"]]
                if not names:
                    raise ValueError("empty package")
                preview = {"kind": "zip", "books": names, "conflicts": info["conflicts"]}
            else:
                name = validate_name(book.strip())
                stats = services.preview_incremental_update(paths, corpus_name=name)
                preview = {"kind": "txt", "books": [name], "conflicts": [], **stats}
        except (ValueError, OSError, KeyError) as exc:
            shutil.rmtree(stage, ignore_errors=True)
            raise HTTPException(422, "无法预览，请检查书名、格式、内容及重复的文件名。") from exc
        for old in session.previews.values():
            shutil.rmtree(old["stage"], ignore_errors=True)
        session.previews = {
            key: {"stage": stage, "paths": paths, "preview": preview, "version": version, "expires": monotonic() + 900}
        }
        return {"id": key, "version": version, **preview}


def prepare_import(session: Session, request: Import, job: Job):
    key = str(request.preview_id)
    upload = session.previews.get(key)
    if not upload or upload["expires"] < monotonic() or upload["version"] != request.version:
        raise HTTPException(409, "预览已失效，请重新选择文件。")
    preview = upload["preview"]
    if (preview["conflicts"] or preview.get("updated_files")) and not request.overwrite:
        raise HTTPException(409, "请确认覆盖已有内容。")
    session.previews.pop(key)

    def run():
        try:
            raise_if_cancelled(job.cancel)
            if preview["kind"] == "zip":
                job.update(15, "正在校验建库包")
                services.import_knowledge_package(
                    upload["paths"][0], overwrite_corpora=request.overwrite, cancel_event=job.cancel
                )
            else:
                name = preview["books"][0]
                if services.preview_incremental_update(upload["paths"], corpus_name=name)["files"] != preview["files"]:
                    raise RuntimeError("source files changed")
                services.update_corpus_incrementally(
                    upload["paths"],
                    corpus_name=name,
                    cancel_event=job.cancel,
                    progress_callback=lambda n, _: job.update(n, "正在预处理原文" if n < 85 else "正在写入并核对索引"),
                )
            return {"books": preview["books"]}
        finally:
            shutil.rmtree(upload["stage"], ignore_errors=True)

    return run
