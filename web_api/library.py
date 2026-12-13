"""Small, explicit projections of the library data model. Never return runtime settings or raw metadata."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

from fastapi import HTTPException

import app_services as services
from core.config import CHROMA_DB_DIR, PROCESSED_DIR
from knowledge_base.reading_catalog import inspect_books
from knowledge_base.transactions import pending_imports
from retrieval.reading import in_scope

from .contracts import Scope


@lru_cache(maxsize=8)
def _file_digest(path: Path, version: tuple[int, int, int]) -> bytes:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").digest()


def revision() -> str:
    if pending_imports(PROCESSED_DIR):
        raise HTTPException(409, "书库正在更新或等待恢复。")
    versions = []
    for path in (PROCESSED_DIR / "manifest.json", PROCESSED_DIR / "aliases.json"):
        try:
            stat = path.stat()
            versions.append(_file_digest(path, (stat.st_ino, stat.st_size, stat.st_mtime_ns)))
        except FileNotFoundError:
            versions.append(None)
    return hashlib.sha256(repr(versions).encode()).hexdigest()[:24]


def _label(value, fallback: str = "") -> str:
    return str(value or fallback).replace("\\", "/").rsplit("/", 1)[-1][:180]


def _book(item: dict, catalog: dict, order: list[dict]) -> dict:
    name = item["corpus_name"]
    volumes = []
    for volume in catalog.get(name, {}).get("volumes", []):
        if volume.get("volume_index") is None:
            continue
        index = int(volume["volume_index"])
        volumes.append(
            {
                "index": index,
                "label": _label(volume.get("volume_label"), f"第 {index} 卷"),
                "chunks": int(volume.get("chunk_count") or 0),
            }
        )
    return {
        "name": name,
        "volumes": sorted(volumes, key=lambda row: row["index"]),
        "reading": [
            {"index": row["index"], "label": _label(row["label"]), "chapters": row["chapters"]} for row in order
        ],
        "_documents": [row["doc_id"] for row in order],
        "documents": int(item["document_count"]),
        "chunks": int(item["chunk_count"]),
        "chapters": int(item.get("chapter_count") or 0),
        "profiles": [
            {
                "version": _label(p.get("pipeline_version"), "未知"),
                "size": p.get("chunk_size"),
                "overlap": p.get("chunk_overlap"),
                "documents": p.get("document_count"),
            }
            for p in item.get("preprocessing_profiles") or []
            if isinstance(p, dict)
        ],
    }


def load_library() -> dict:
    version = revision()
    snapshot = services.load_workspace_snapshot()
    orders = inspect_books(PROCESSED_DIR, Path(CHROMA_DB_DIR), snapshot["corpora"])
    books = [
        _book(item, snapshot["scope_catalog"], orders[item["corpus_name"]])
        for item in snapshot["corpora"]
        if item.get("corpus_name") in orders
    ]
    return {
        "version": version,
        "books": books,
        "indexed": sum(book["documents"] for book in books),
        "unavailable": [
            item["corpus_name"]
            for item in snapshot["corpora"]
            if item.get("corpus_name") and item["corpus_name"] not in orders
        ],
        "discovered": snapshot["source_file_count"],
        "vectors": snapshot["vector_chunk_count"],
    }


def require_book(library: dict, name: str) -> dict:
    for book in library["books"]:
        if book["name"] == name:
            return book
    raise HTTPException(404, "书籍不存在或还没有完成建库。")


def validate_scope(library: dict, scope: Scope) -> dict:
    book = require_book(library, scope.book)
    resolved = scope.search_scope()
    volumes = {v["index"]: v for v in book["volumes"]}
    if set(scope.volumes).difference(volumes):
        raise HTTPException(422, "请选择本书中存在的分卷。")
    if scope.through:
        end = scope.through
        order = {v["index"]: v for v in book["reading"]}
        volume = order.get(end.volume_index)
        if scope.volumes or not volume or end.chapter_index >= volume["chapters"]:
            raise HTTPException(422, "阅读上限无效，请重新选择卷和章节。")
        resolved["through"]["documents"] = book["_documents"][: list(order).index(end.volume_index) + 1]
    return resolved


def settings_view() -> dict:
    settings = services.load_runtime_settings()
    model = str(settings.get("DEEPSEEK_MODEL") or "")
    if Path(model).is_absolute() or "://" in model or "\\" in model:
        model = ""
    return {
        "top_k": services.normalize_top_k(settings["RAG_TOP_K"]),
        "model": model,
        "expand_neighbors": settings["RAG_EXPAND_NEIGHBORS"].lower() == "true",
        "analyze_query": settings["RAG_QUERY_PREPROCESS_USE_DEEPSEEK"].lower() == "true",
        "chat_ready": bool(settings["DEEPSEEK_API_KEY"]),
        "embedding_ready": bool(settings["SILICONFLOW_API_KEY"]) or settings["RAG_EMBEDDING_MODE"] == "late_chunking",
        "ask_flow": services.data_flow_notice(),
        "build_flow": services.data_flow_notice(building=True),
    }


def build_turn(key: str, question: str, scope: dict, payload: dict) -> tuple[dict, dict]:
    response = payload["validated_response"]
    ranked = payload["retrieval_result"]
    evidence = {}
    refs = []
    for item in payload["followup_context_options"]:
        metadata = item["metadata"]
        if not in_scope(metadata, scope):
            raise ValueError("Out-of-scope evidence")
        identifier = item["evidence_id"]
        evidence[identifier] = item
        refs.append(
            {
                "id": identifier,
                "source": _label(metadata.get("doc_name"), scope["corpora"][0]),
                "volume": _label(metadata.get("volume_label")),
                "chapter": _label(metadata.get("chapter")),
                "score": round(item["score"], 3),
                "expanded": bool(item["has_expanded_context"]),
                "synthetic": bool(metadata.get("is_synthetic_role_index")),
            }
        )
    return {
        "id": key,
        "question": question,
        "answer": response.answer,
        "blocked": response.is_blocked,
        "mode": response.answer_mode,
        "evidence": refs,
        "citations": [c.model_dump() for c in response.citations] if not response.is_blocked else [],
        "routes": ranked.route_evidence,
        "characters": sum(len(e["page_content"]) for e in evidence.values()),
    }, evidence
