from __future__ import annotations

from dataclasses import dataclass, field

from llm.schemas import ServiceResponse
from qa import decomposition
from qa.service import answer_with_evidence
from retrieval.models import QueryPlan, QuerySubQuestion, RetrievalResult
from retrieval.query_enrichment import _normalize_query_enrichment


def _query_plan(
    query: str,
    *,
    should_decompose: bool = False,
    sub_questions: list[QuerySubQuestion] | None = None,
) -> QueryPlan:
    return QueryPlan(
        original_query=query,
        core_question=query,
        retrieval_focus=query,
        premise_claims=[],
        retrieval_query=query,
        keywords=[],
        persons=[],
        locations=[],
        events=[],
        objects=[],
        aliases=[],
        query_modes=("fact",),
        relation_intents=(),
        target_roles=[],
        target_volume=None,
        target_volume_index=None,
        used_llm_enrichment=True,
        should_decompose=should_decompose,
        sub_questions=sub_questions or [],
    )


def _retrieval_result(query: str, *, plan: QueryPlan | None = None) -> RetrievalResult:
    return RetrievalResult(
        query=query,
        retrieval_query=query,
        keywords=[],
        query_plan=plan or _query_plan(query),
        chunks=[],
    )


def _service_response() -> ServiceResponse:
    return ServiceResponse(
        is_related=True,
        answer="ok",
        reason="test",
        evidence_quotes=[],
        premise_status="supported",
        premise_correction="",
        answer_mode="direct",
        is_blocked=False,
    )


@dataclass
class CallRecorder:
    events: list[str] = field(default_factory=list)
    retrieval_kwargs: list[dict] = field(default_factory=list)
    answer_models: list[str | None] = field(default_factory=list)


def _patch_dependencies(monkeypatch, calls: CallRecorder, plan: QueryPlan) -> None:
    def fake_analyze_query(query, **_kwargs):
        calls.events.append("plan")
        assert query == plan.original_query
        return plan

    def fake_retrieve_context(_vector_db, query, **kwargs):
        calls.events.append(f"retrieve:{query}")
        calls.retrieval_kwargs.append(kwargs)
        return _retrieval_result(query, plan=kwargs.get("query_plan"))

    def fake_get_validated_response(_client, _messages, *, allow_open_ended=False, model=None, cancel_event=None):
        calls.events.append("answer")
        calls.answer_models.append(model)
        return _service_response()

    monkeypatch.setattr(decomposition, "analyze_query", fake_analyze_query)
    monkeypatch.setattr(decomposition, "retrieve_context", fake_retrieve_context)
    monkeypatch.setattr(decomposition, "get_validated_response", fake_get_validated_response)
    monkeypatch.setattr(decomposition, "relevant_alias_entries", lambda *_args, **_kwargs: [])


def test_unified_query_plan_ignores_legacy_marker_when_model_selects_single_retrieval(monkeypatch) -> None:
    question = "分别有哪些证据"
    calls = CallRecorder()
    _patch_dependencies(monkeypatch, calls, _query_plan(question, should_decompose=False))

    retrieval_result, response = decomposition.answer_with_decomposition(
        client=object(),
        vector_db=object(),
        question=question,
        model="dsv4flash",
    )

    assert retrieval_result.query == question
    assert response.answer == "ok"
    assert calls.events == ["plan", f"retrieve:{question}", "answer"]
    assert calls.retrieval_kwargs[0]["query_plan"].should_decompose is False
    assert calls.answer_models == ["deepseek-v4-flash"]


def test_multi_retrieval_waits_for_all_sub_questions_before_one_answer_call(monkeypatch) -> None:
    question = "温水分别欠谁钱，原因是什么？"
    sub_questions = [
        QuerySubQuestion(label="欠款对象", question="谁欠温水钱？"),
        QuerySubQuestion(label="欠款原因", question="温水被欠钱的原因是什么？"),
    ]
    calls = CallRecorder()
    _patch_dependencies(monkeypatch, calls, _query_plan(question, should_decompose=True, sub_questions=sub_questions))

    retrieval_result, response = decomposition.answer_with_decomposition(
        client=object(),
        vector_db=object(),
        question=question,
        model="dsv4flash",
    )

    assert retrieval_result.query == question
    assert response.answer == "ok"
    assert calls.events == ["plan", f"retrieve:{question}\n本次检索关注：谁欠温水钱？",
                            f"retrieve:{question}\n本次检索关注：温水被欠钱的原因是什么？", "answer"]
    assert [item["use_llm_enrichment"] for item in calls.retrieval_kwargs] == [False, False]
    assert calls.answer_models == ["deepseek-v4-flash"]


def test_query_enrichment_normalizes_multi_retrieval_plan() -> None:
    enrichment = _normalize_query_enrichment(
        {
            "rewritten_query": "温水 欠款",
            "should_decompose": True,
            "sub_questions": [
                {"label": "对象", "question": "谁欠温水钱？", "expected_target": "欠款人"},
                {"label": "原因", "question": "为什么欠温水钱？"},
            ],
        }
    )

    assert enrichment.used_llm is True
    assert enrichment.should_decompose is True
    assert [item["question"] for item in enrichment.sub_questions] == ["谁欠温水钱？", "为什么欠温水钱？"]


def test_query_enrichment_rejects_single_sub_question_as_decomposition() -> None:
    enrichment = _normalize_query_enrichment(
        {
            "should_decompose": True,
            "sub_questions": [{"label": "单项", "question": "谁欠温水钱？"}],
        }
    )

    assert enrichment.should_decompose is False
    assert enrichment.sub_questions == []


def test_answer_with_evidence_delegates_to_unified_query_flow(monkeypatch) -> None:
    sentinel = (_retrieval_result("问题"), _service_response())
    captured = {}

    def fake_answer_with_decomposition(**kwargs):
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr("qa.service.answer_with_decomposition", fake_answer_with_decomposition)

    result = answer_with_evidence(
        client="client",
        vector_db="db",
        question="问题",
        corpus_names=["语料"],
        search_scope={"corpora": ["语料"]},
        question_history=[{"role": "user", "content": "上一问"}],
        selected_contexts=[],
        model="dsv4flash",
    )

    assert result is sentinel
    assert captured["client"] == "client"
    assert captured["vector_db"] == "db"
    assert captured["question"] == "问题"
    assert captured["model"] == "dsv4flash"
