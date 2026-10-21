"""查询拆分必须保留原题对象和实际询问范围。"""

from types import SimpleNamespace

from retrieval import query
from retrieval.query_enrichment import QueryEnrichment
from qa.decomposition import _sub_retrieval_query


def _analyze(monkeypatch, question, sub_questions):
    enrichment = QueryEnrichment(used_llm=True, should_decompose=True,
                                 sub_questions=[{"question": q} for q in sub_questions])
    monkeypatch.setattr(query, "load_known_person_names", lambda *_: ["星期三", "影子", "邓布利多"])
    monkeypatch.setattr(query, "relevant_alias_entries", lambda *_: [])
    monkeypatch.setattr(query, "build_query_enricher", lambda **_: SimpleNamespace(enrich_query=lambda **_: enrichment))
    return query.analyze_query(question)


def test_decomposition_rejects_changed_referent(monkeypatch):
    question = "星期三告诉影子，他的真名是什么？朋友们怎么称呼他？"
    plan = _analyze(monkeypatch, question, ["星期三告诉影子，他的真名是什么？", "朋友们怎么称呼影子？"])
    assert not plan.should_decompose
    assert plan.sub_questions == []


def test_decomposition_rejects_extra_question_not_asked(monkeypatch):
    question = "除了向海格借走路威，邓布利多还请了哪些老师为保护魔法石施加魔法？"
    plan = _analyze(monkeypatch, question, ["邓布利多还请了哪些老师为保护魔法石施加魔法？",
                                          "每位老师为保护魔法石分别施加了什么魔法？"])
    assert not plan.should_decompose
    assert plan.sub_questions == []


def test_decomposition_with_pronouns_uses_complete_question(monkeypatch):
    question = "星期三告诉影子，他的真名是什么？朋友们怎么称呼他？"
    parts = ["星期三告诉影子，他的真名是什么？", "朋友们怎么称呼他？"]
    plan = _analyze(monkeypatch, question, parts)
    assert not plan.should_decompose
    assert plan.sub_questions == []


def test_decomposition_keeps_two_explicit_original_question_clauses(monkeypatch):
    question = "星期三喜欢什么？影子喜欢什么？"
    parts = ["星期三喜欢什么？", "影子喜欢什么？"]
    plan = _analyze(monkeypatch, question, parts)
    assert plan.should_decompose
    assert [q.question for q in plan.sub_questions] == parts
    assert _sub_retrieval_query(question, plan.sub_questions[1]) == f"{question}\n本次检索关注：影子喜欢什么？"


def test_decomposition_rejects_empty_punctuation_clause(monkeypatch):
    question = "星期三的真名是什么？朋友们怎么称呼他？"
    plan = _analyze(monkeypatch, question, ["星期三的真名是什么？", "？"])
    assert not plan.should_decompose
