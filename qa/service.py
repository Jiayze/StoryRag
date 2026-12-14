from __future__ import annotations

from threading import Event
from typing import Any

from core import get_logger, raise_if_cancelled
from core.config import DEFAULT_TOP_K
from core.settings import get_settings
from llm import create_deepseek_client, normalize_deepseek_model
from retrieval import close_vector_db, load_vector_db
from retrieval.reading import reading_limit, scope_tag
from storage.vector_repo import ChromaRepository

from .context import build_followup_context_options
from .decomposition import answer_with_decomposition

logger = get_logger(__name__)


def answer_with_evidence(
    *,
    client,
    vector_db,
    question: str,
    corpus_names: list[str] | None = None,
    search_scope: dict[str, Any] | None = None,
    question_history: list[dict[str, str] | str] | None = None,
    selected_contexts: list[dict[str, Any] | object] | None = None,
    model: str | None = None,
    top_k: int | None = None,
    cancel_event: Event | None = None,
    progress_callback=None,
):
    raise_if_cancelled(cancel_event)
    logger.info(f"QA started for question: {question[:120]}")
    result = answer_with_decomposition(
        client=client,
        vector_db=vector_db,
        question=question,
        corpus_names=corpus_names,
        search_scope=search_scope,
        question_history=question_history,
        selected_contexts=selected_contexts,
        model=model,
        top_k=top_k,
        cancel_event=cancel_event,
        progress_callback=progress_callback,
    )
    logger.info("QA finished.")
    return result


def build_followup_payload_options(retrieval_result) -> list[dict[str, Any]]:
    if getattr(retrieval_result, "prompt_chunks", None) is not None:
        return build_followup_context_options(retrieval_result.prompt_chunks, merge=False)
    return build_followup_context_options(retrieval_result.chunks)


MIN_TOP_K = 1
MAX_TOP_K = 10


def normalize_top_k(value: Any) -> int:
    try:
        parsed = int(str(value).strip())
    except (TypeError, ValueError):
        return DEFAULT_TOP_K
    return max(MIN_TOP_K, min(MAX_TOP_K, parsed))


def require_app_client():
    return create_deepseek_client()


def safe_load_vector_db(*, cancel_event: Event | None = None):
    vector_db = None
    try:
        raise_if_cancelled(cancel_event)
        vector_db = load_vector_db(cancel_event=cancel_event)
        return vector_db, ChromaRepository(vector_db).count()
    except Exception:
        close_vector_db(vector_db)
        raise_if_cancelled(cancel_event)
        return None, 0


def ask_story_question(
    *,
    question: str,
    corpus_names: list[str] | None = None,
    search_scope: dict[str, Any] | None = None,
    question_history: list[dict[str, str] | str] | None = None,
    selected_contexts: list[dict] | None = None,
    model: str | None = None,
    top_k: int | None = None,
    client=None,
    vector_db=None,
    cancel_event: Event | None = None,
    progress_callback=None,
) -> dict[str, Any]:
    raise_if_cancelled(cancel_event)
    active_model = normalize_deepseek_model(model) if model else None
    if progress_callback:
        progress_callback(5, "正在打开书库")
    active_client = client or require_app_client()
    active_vector_db = vector_db
    opened_here = False
    if active_vector_db is None:
        active_vector_db, _ = safe_load_vector_db(cancel_event=cancel_event)
        opened_here = True
    if active_vector_db is None:
        raise RuntimeError("Vector DB is not available. Build or load a corpus first.")

    try:
        retrieval_result, validated_res = answer_with_evidence(
            client=active_client,
            vector_db=active_vector_db,
            question=question,
            corpus_names=corpus_names,
            search_scope=search_scope,
            question_history=question_history,
            selected_contexts=selected_contexts,
            model=active_model,
            top_k=normalize_top_k(top_k if top_k is not None else get_settings().get("RAG_TOP_K", str(DEFAULT_TOP_K))),
            cancel_event=cancel_event,
            progress_callback=progress_callback,
        )
    finally:
        # 自己开的客户端自己关:不关就等于每次提问都把向量库锁死在进程里。
        if opened_here:
            close_vector_db(active_vector_db)
    raise_if_cancelled(cancel_event)
    options = build_followup_payload_options(retrieval_result)
    if search_scope and reading_limit(search_scope):
        for option in options:
            option["scope"] = scope_tag(search_scope)
    return {
        "retrieval_result": retrieval_result,
        "validated_response": validated_res,
        "followup_context_options": options,
    }
