from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from llm.schemas import ServiceResponse
from qa import decomposition
from qa.context import build_followup_context_options
from qa.evidence import EvidenceBudgetError, prepare_evidence, unique_chunks
from qa.service import answer_with_evidence, ask_story_question
from retrieval.models import QueryPlan, QuerySubQuestion, RankedChunk, RetrievalResult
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

    def fake_get_validated_response(_client, _messages, *, allow_open_ended=False, model=None, cancel_event=None, raise_on_error=False):
        assert raise_on_error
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


def _chunk(text, key, **meta):
    return RankedChunk(
        Document(page_content=text, metadata={"chunk_id": key, "corpus_name": "书", **meta}),
        None, 0, 0, 0, 0, 0, 0, 1,
    )


def test_two_routes_share_one_prompt_passage_and_keep_both_references(monkeypatch):
    plan = _query_plan("谁给了谁什么？", should_decompose=True, sub_questions=[
        QuerySubQuestion(label="人物", question="交给了谁？"),
        QuerySubQuestion(label="物品", question="交出了什么？"),
    ])
    marker = "林岚把钥匙交给了周明。"
    result = _retrieval_result("提问", plan=plan)
    result.chunks = [_chunk(marker, "shared")]
    monkeypatch.setattr(decomposition, "analyze_query", lambda *a, **kw: plan)
    monkeypatch.setattr(decomposition, "retrieve_context", lambda *a, **kw: result)
    monkeypatch.setattr(decomposition, "relevant_alias_entries", lambda *a: [])
    sent = []

    def create(**kwargs):
        sent.append(kwargs["messages"])
        answer = ServiceResponse(is_related=True, answer=marker, reason="原文", evidence_quotes=[marker])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=answer.model_dump_json()))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    for selected in ([], result.chunks):
        payload = ask_story_question(question=plan.original_query, client=client, vector_db=object(), selected_contexts=selected)
        prompt = sent[-1][-1]["content"]
        assert prompt.count(marker) == 1
        assert sent[-1].evidence_texts == (marker,)
        assert prompt.count("[Evidence IDs] E1") == 2
        assert payload["retrieval_result"].route_evidence == [["E1"], ["E1"]]
        assert [item["option_id"] for item in payload["followup_context_options"]] == ["shared"]
    assert len(sent) == 2


def test_legacy_chunks_and_distinct_books_with_shared_prefix_are_not_collapsed():
    shared = "双胞胎" * 40
    left = _chunk(shared + "左", "")
    right = _chunk(shared + "右", "")
    assert unique_chunks([left, right, left]) == [left, right]
    first = _chunk(shared, "one")
    other_book = _chunk(shared, "one", corpus_name="另一部")
    assert unique_chunks([first, other_book]) == [first, other_book]


def test_overlap_requires_matching_coordinates_chapter_and_characters():
    def part(text, key, start, chapter="第一章"):
        return _chunk(text, key, doc_id="doc", chapter_id=chapter, char_start=start, char_end=start+len(text))

    a = part("青铜钟响了", "a", 0)
    b = part("响了两次。", "b", 3)
    c = part("响了两次。", "c", 3, chapter="第二章")
    mismatch = part("安静下来。", "d", 3)
    evidence = prepare_evidence([], [b, c, a])
    assert evidence.texts() == ["青铜钟响了两次。", "响了两次。"]
    assert evidence.refs_for([a, b, c]) == ["E1", "E2"]
    assert len(prepare_evidence([], [a, mismatch]).current) == 2
    assert b.document.page_content == "响了两次。"


def test_duplicate_routes_keep_distinct_neighbors_without_mutating_original():
    prev = _chunk("主段", "shared", expanded_context_text="前段\n主段", expanded_prev_chunk_id="prev")
    after = _chunk("主段", "shared", expanded_context_text="主段\n后段", expanded_next_chunk_id="next")
    evidence = prepare_evidence([], [prev, after])
    assert evidence.texts() == ["前段\n主段\n后段"]
    assert prev.document.metadata["expanded_context_text"] == "前段\n主段"


def test_followup_displays_the_exact_body_used_for_citation_offsets():
    item = _chunk("\n  🔑 引文。  ", "source")
    option, = build_followup_context_options([item], merge=False)
    assert option["page_content"] == prepare_evidence([], [item]).texts()[0] == "🔑 引文。"
    assert option["original_page_content"] == item.document.page_content


def test_followup_uses_only_prior_user_intent():
    history = [{"role": "user", "content": "林岚去哪了？"},
               {"role": "assistant", "content": "假设的错误回答。"}, {"role": "user", "content": "他为何离开？"}]
    resolved = decomposition._followup_question("他为何离开？", history)
    assert "林岚" in resolved and "假设的错误回答" not in resolved
    assert decomposition._followup_question("商人在卖什么？", history) == "商人在卖什么？"


def test_budget_counts_pins_and_reserves_first_anchors_before_neighbors():
    pin = _chunk("固定", "p")
    a = _chunk("甲卷", "a", expanded_context_text="很长的邻段甲卷")
    b = _chunk("乙卷", "b")
    c = _chunk("补充", "c")
    routes = [[a, c], [b]]
    evidence = prepare_evidence([pin], [a, c, b], routes=routes, char_budget=6)
    assert evidence.texts() == ["固定", "甲卷", "乙卷"]
    assert [evidence.refs_for(r) for r in routes] == [["E2"], ["E3"]]
    assert a.document.metadata.get("expanded_context_text") == "很长的邻段甲卷"
    assert "expanded_context_text" not in evidence.current[0].document.metadata
    with pytest.raises(EvidenceBudgetError, match="预算"):
        prepare_evidence([pin], [a, c, b], routes=routes, char_budget=5)


def test_budget_deduplicates_pins_and_route_references_even_after_filtering():
    a, b, c = _chunk("固定原句", "a"), _chunk("第二卷", "b"), _chunk("另一项补充", "c")
    routes = [[a, c], [a], [b]]
    evidence = prepare_evidence([a, a], [a, b, c], routes=routes, char_budget=7)
    assert evidence.texts() == ["固定原句", "第二卷"]
    assert [evidence.refs_for(r) for r in routes] == [["E1"], ["E1"], ["E2"]]
    assert prepare_evidence([], [a,b,c], char_budget=0).texts() == ["固定原句","第二卷","另一项补充"]


def test_budget_failure_never_sends_the_final_request(monkeypatch):
    result = _retrieval_result("问题")
    result.chunks = [_chunk("一段较长原文", "a")]
    monkeypatch.setattr(decomposition, "EVIDENCE_CHAR_BUDGET", 1)
    monkeypatch.setattr(decomposition, "analyze_query", lambda *a, **kw: result.query_plan)
    monkeypatch.setattr(decomposition, "retrieve_context", lambda *a, **kw: result)
    monkeypatch.setattr(decomposition, "relevant_alias_entries", lambda *a: [])
    monkeypatch.setattr(decomposition, "get_validated_response", lambda *a, **kw: pytest.fail("over budget"))
    with pytest.raises(EvidenceBudgetError):
        ask_story_question(question="问题", client=object(), vector_db=object())
