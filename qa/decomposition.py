from __future__ import annotations

import re
from dataclasses import dataclass
from threading import Event
from typing import Any

from core import get_logger, raise_if_cancelled
from llm import build_answer_messages, get_validated_response, normalize_deepseek_model
from llm.client import deepseek_model
from retrieval import QueryPlan, QuerySubQuestion, RetrievalResult, analyze_query, retrieve_context
from retrieval.aliases import relevant_alias_entries
from retrieval.formatting import format_context, ranked_evidence_text

from .context import normalize_selected_contexts

logger = get_logger(__name__)


@dataclass(slots=True)
class DecompositionPlan:
    subject: str
    original_question: str
    intent: str
    should_decompose: bool
    sub_questions: list[QuerySubQuestion]


def answer_with_decomposition(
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
):
    raise_if_cancelled(cancel_event)
    active_model = normalize_deepseek_model(model or deepseek_model())
    logger.info(f"Decomposition QA started for question: {question[:120]}")
    scope_corpora = _scope_corpus_names(search_scope) or (corpus_names or [])
    alias_hints = relevant_alias_entries(question, scope_corpora)
    query_plan = analyze_query(
        question,
        model=active_model,
        corpus_names=scope_corpora,
        cancel_event=cancel_event,
    )
    raise_if_cancelled(cancel_event)
    if not query_plan.should_decompose or len(query_plan.sub_questions) <= 1:
        logger.info("Unified query plan selected single retrieval.")
        return _answer_single_query(
            client=client,
            vector_db=vector_db,
            question=question,
            corpus_names=corpus_names,
            search_scope=search_scope,
            question_history=question_history,
            selected_contexts=selected_contexts,
            active_model=active_model,
            alias_hints=alias_hints,
            query_plan=query_plan,
            top_k=top_k,
            cancel_event=cancel_event,
        )

    plan = DecompositionPlan(
        subject=_fallback_subject(question),
        original_question=question,
        intent="unified_query_plan",
        should_decompose=True,
        sub_questions=query_plan.sub_questions,
    )
    logger.info(f"Decomposition produced {len(plan.sub_questions)} sub-questions.")
    evidence_sections: list[str] = []
    sub_results: list[tuple[QuerySubQuestion, RetrievalResult]] = []
    pinned = normalize_selected_contexts(selected_contexts)
    evidence_texts = [ranked_evidence_text(chunk) for chunk in pinned]

    # The final answer call is intentionally held until every local retrieval is complete.
    for sub_question in plan.sub_questions:
        raise_if_cancelled(cancel_event)
        logger.info(f"Retrieving sub-question: {sub_question.question[:120]}")
        route_top_k = min(top_k or 4, 4)
        retrieval_result = retrieve_context(
            vector_db,
            _sub_retrieval_query(question, sub_question),
            corpus_names=corpus_names,
            search_scope=search_scope,
            top_k=route_top_k,
            model=active_model,
            use_llm_enrichment=False,
            cancel_event=cancel_event,
        )
        sub_results.append((sub_question, retrieval_result))
        evidence_texts.extend(ranked_evidence_text(chunk) for chunk in retrieval_result.chunks)
        evidence_sections.append(
            _render_sub_result_block(
                sub_question=sub_question,
                retrieval_result=retrieval_result,
            )
        )

    merged_retrieval_result = _merge_retrieval_results(
        question=question,
        sub_results=sub_results,
        query_plan=query_plan,
    )
    synthesis_question = _build_synthesis_question(plan, sub_results)
    logger.info("Decomposition synthesis answer generation started.")
    api_messages = build_answer_messages(
        context_text="\n\n".join(section for section in evidence_sections if section.strip()),
        selected_context_text=format_context(pinned),
        evidence_texts=evidence_texts,
        question=synthesis_question,
        core_question=question,
        retrieval_focus="Multi-query RAG verification: answer each sub-question, then synthesize.",
        premise_claims=[question],
        question_history=question_history,
        alias_hints=alias_hints,
    )
    validated_res = get_validated_response(client, api_messages, model=active_model, cancel_event=cancel_event)
    if merged_retrieval_result.chunks and validated_res.is_blocked:
        validated_res.is_related = True
    logger.info("Decomposition QA finished.")
    return merged_retrieval_result, validated_res


def _answer_single_query(
    *,
    client,
    vector_db,
    question: str,
    corpus_names: list[str] | None,
    search_scope: dict[str, Any] | None,
    question_history: list[dict[str, str] | str] | None,
    selected_contexts: list[dict[str, Any] | object] | None,
    active_model: str,
    alias_hints: list[dict[str, str]],
    query_plan: QueryPlan,
    top_k: int | None,
    cancel_event: Event | None,
):
    logger.info("Single-query retrieval started.")
    retrieval_result = retrieve_context(
        vector_db,
        question,
        corpus_names=corpus_names,
        search_scope=search_scope,
        model=active_model,
        query_plan=query_plan,
        top_k=top_k,
        cancel_event=cancel_event,
    )
    raise_if_cancelled(cancel_event)
    logger.info(f"Single-query retrieval completed with {len(retrieval_result.chunks)} ranked chunks.")
    pinned = normalize_selected_contexts(selected_contexts)
    api_messages = build_answer_messages(
        context_text=retrieval_result.context_text,
        selected_context_text=format_context(pinned),
        evidence_texts=[ranked_evidence_text(chunk) for chunk in (*pinned, *retrieval_result.chunks)],
        question=question,
        core_question=retrieval_result.query_plan.core_question,
        retrieval_focus=retrieval_result.query_plan.retrieval_focus,
        premise_claims=retrieval_result.query_plan.premise_claims,
        question_history=question_history,
        alias_hints=alias_hints,
    )
    allow_open_ended = "open_ended" in set(retrieval_result.query_plan.query_modes)
    validated_res = get_validated_response(
        client,
        api_messages,
        allow_open_ended=allow_open_ended,
        model=active_model,
        cancel_event=cancel_event,
    )
    if retrieval_result.chunks and validated_res.is_blocked:
        validated_res.is_related = True
    logger.info("Single-query QA finished.")
    return retrieval_result, validated_res


def _render_sub_result_block(
    *,
    sub_question: QuerySubQuestion,
    retrieval_result: RetrievalResult,
) -> str:
    lines = [
        f"[Sub-question Label] {sub_question.label}",
        f"[Sub-question] {sub_question.question}",
    ]
    if sub_question.expected_target:
        lines.append(f"[Expected Target] {sub_question.expected_target}")
    lines.append("[Retrieved Evidence]")
    lines.append(retrieval_result.context_text or "No usable chunks found.")
    return "\n".join(lines)


def _sub_retrieval_query(original_question: str, sub_question: QuerySubQuestion) -> str:
    # 摘取的问句可能含指代；保留原题上下文，不猜测替换人物。
    return f"{original_question}\n本次检索关注：{sub_question.question}"


def _build_synthesis_question(
    plan: DecompositionPlan,
    sub_results: list[tuple[QuerySubQuestion, RetrievalResult]],
) -> str:
    targets = "、".join(
        sub_question.expected_target or sub_question.label
        for sub_question, _ in sub_results
        if (sub_question.expected_target or sub_question.label)
    )
    return (
        f"{plan.original_question}\n\n"
        "请基于上面的分项检索证据逐项回答。"
        f"需要核对的对象包括：{targets or '见各子问题'}。\n"
        "要求：只回答原始问题实际询问的事项，不能把分项标签当成新增问题。"
        "先给核心结论，再逐项说明证据；原题要求排他或比较判断时才给出相应判断。"
        "如果某一项证据不足，要明确写证据不足，不能把没有搜到当作否定事实。"
    )


def _merge_retrieval_results(
    *,
    question: str,
    sub_results: list[tuple[QuerySubQuestion, RetrievalResult]],
    query_plan: QueryPlan,
) -> RetrievalResult:
    if not sub_results:
        return RetrievalResult(
            query=question,
            retrieval_query=question,
            keywords=[],
            query_plan=query_plan,
            chunks=[],
        )

    merged_chunks = []
    seen_keywords: set[str] = set()
    seen_chunks: set[str] = set()
    merged_keywords: list[str] = []
    for _, result in sub_results:
        for keyword in result.keywords:
            if keyword not in seen_keywords:
                seen_keywords.add(keyword)
                merged_keywords.append(keyword)
        for chunk in result.chunks:
            chunk_id = str(chunk.document.metadata.get("chunk_id", ""))
            dedupe_key = chunk_id or chunk.document.page_content[:80]
            if dedupe_key in seen_chunks:
                continue
            seen_chunks.add(dedupe_key)
            merged_chunks.append(chunk)

    return RetrievalResult(
        query=question,
        retrieval_query=question,
        keywords=merged_keywords,
        query_plan=query_plan,
        chunks=merged_chunks,
    )


def _scope_corpus_names(search_scope: dict[str, Any] | None) -> list[str]:
    if not isinstance(search_scope, dict):
        return []
    return [str(name).strip() for name in search_scope.get("corpora", []) or [] if str(name).strip()]


def _fallback_subject(question: str) -> str:
    compact = re.sub(r"\s+", "", question or "")
    match = re.match(r"(.+?)(是不是|是否|有没有|有无|只有)", compact)
    if match:
        return match.group(1)
    return compact[:8] or "该对象"
