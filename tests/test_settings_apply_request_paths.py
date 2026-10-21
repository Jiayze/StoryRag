"""回归测试:设置面板保存新的 API 凭证/模型后,每个请求路径都必须立刻用新值。

这些用例专门钉住 ask/answer、查询增强、上下文扩展、问题拆分的调用点,防止它们
回退成"导入期快照"式的旧模型名(即用户报告的"显示保存并应用了,但请求还是用旧值")。
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import app_services

NEW_MODEL = "new-chat-model"


def _save_model(tmp_path, monkeypatch, model: str = NEW_MODEL) -> None:
    """模拟设置面板保存:先写入旧模型,再保存新模型。"""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "new-deepseek-key")
    monkeypatch.setenv("DEEPSEEK_MODEL", "old-chat-model")
    monkeypatch.setattr(app_services, "resolve_project_path", lambda _value, _default: tmp_path / ".env")
    app_services.save_runtime_settings({"DEEPSEEK_MODEL": model})


class _RecordingCompletions:
    """记录每次请求实际发出的 model 名。"""

    def __init__(self, content: str) -> None:
        self.models: list[str] = []
        self._content = content

    def create(self, **kwargs):
        self.models.append(str(kwargs.get("model")))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self._content))])


def _fake_client(completions: _RecordingCompletions) -> SimpleNamespace:
    return SimpleNamespace(chat=SimpleNamespace(completions=completions))


def test_saved_model_reaches_answer_generation(tmp_path, monkeypatch) -> None:
    from llm.answering import get_validated_response

    _save_model(tmp_path, monkeypatch)
    payload = {
        "is_related": False,
        "answer": "ok",
        "reason": "test",
        "evidence_quotes": [],
        "premise_status": "unsupported",
        "answer_mode": "insufficient",
    }
    completions = _RecordingCompletions(json.dumps(payload))

    get_validated_response(_fake_client(completions), [], model=None)

    assert completions.models, "answer generation must call the model"
    assert set(completions.models) == {NEW_MODEL}, completions.models


def test_saved_model_reaches_query_enrichment(tmp_path, monkeypatch) -> None:
    from retrieval.query_enrichment import DeepSeekQueryEnricher, build_query_enricher

    _save_model(tmp_path, monkeypatch)

    assert DeepSeekQueryEnricher(model=None).model == NEW_MODEL
    assert build_query_enricher(model=None).model == NEW_MODEL
    # 显式传入的模型名仍然优先
    assert build_query_enricher(model="explicit-model").model == "explicit-model"


def test_saved_model_reaches_context_expansion(tmp_path, monkeypatch) -> None:
    from retrieval import context_expansion

    _save_model(tmp_path, monkeypatch)
    completions = _RecordingCompletions(json.dumps({"decisions": []}))
    monkeypatch.setattr(context_expansion, "create_deepseek_client", lambda: _fake_client(completions))

    context_expansion.decide_chunk_expansions(
        question="谁欠了谁的钱?",
        candidates=[{"chunk_id": "c1", "chapter": "第一章", "text": "正文"}],
        model=None,
    )

    assert completions.models == [NEW_MODEL]


def test_saved_model_reaches_decomposition_answer_path(tmp_path, monkeypatch) -> None:
    from llm.schemas import ServiceResponse
    from qa import decomposition
    from retrieval.models import QueryPlan, RetrievalResult

    _save_model(tmp_path, monkeypatch)
    plan = QueryPlan(
        original_query="q",
        core_question="q",
        retrieval_focus="q",
        premise_claims=[],
        retrieval_query="q",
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
        should_decompose=False,
    )
    answer_models: list[str | None] = []

    def fake_answer(_client, _messages, *, allow_open_ended=False, model=None):
        answer_models.append(model)
        return ServiceResponse(is_related=True, answer="ok", reason="test")

    monkeypatch.setattr(decomposition, "analyze_query", lambda _query, **_kwargs: plan)
    monkeypatch.setattr(decomposition, "relevant_alias_entries", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(
        decomposition,
        "retrieve_context",
        lambda *_args, **_kwargs: RetrievalResult(
            query="q", retrieval_query="q", keywords=[], query_plan=plan, chunks=[]
        ),
    )
    monkeypatch.setattr(decomposition, "get_validated_response", fake_answer)

    decomposition.answer_with_decomposition(client=object(), vector_db=object(), question="q", model=None)

    assert answer_models, "decomposition must call the answer model"
    assert set(answer_models) == {NEW_MODEL}, answer_models
