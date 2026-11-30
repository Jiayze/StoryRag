"""结构化失败只进行有限纠错，不修补或放行无效 JSON。"""

import json
from threading import Event
from types import SimpleNamespace

import pytest

from core import OperationCancelled
from llm.answering import get_validated_response
from llm.prompts import build_answer_messages


def test_answer_preserves_the_serial_number_in_novel_evidence():
    text = "货箱的序列号是13800138000。"
    content = json.dumps(dict(is_related=True, answer=text, reason="原文支持。", evidence_quotes=[text]))
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: response)))

    result = get_validated_response(client, build_answer_messages(context_text=text, question="货箱的序列号是什么？"))

    assert result.answer == text
    assert result.evidence_quotes == [text]


def test_json_retry_explains_format_error_and_preserves_original_evidence():
    messages = build_answer_messages(context_text="哈利梦见摩托车会飞。", question="哈利梦见什么？")
    original = [dict(m) for m in messages]
    calls = []
    valid = json.dumps(dict(is_related=True, answer="摩托车会飞。", reason="原文直接说明。",
                           evidence_quotes=["哈利梦见摩托车会飞。"]), ensure_ascii=False)
    responses = iter(['{"is_related":true,"answer":"他说"车会飞""}', valid])

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=next(responses)))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    response = get_validated_response(client, messages, retries=1)
    assert not response.is_blocked
    assert len(calls) == 2
    assert calls[1]["messages"][:2] == original
    assert "JSON" in calls[1]["messages"][-1]["content"]
    assert calls[1]["messages"][-1] not in original
    assert messages == original


def test_invalid_json_without_retry_stays_blocked():
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"answer":"破损"引文"}'))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    response = get_validated_response(client, build_answer_messages(context_text="原文。", question="问题？"), retries=0)
    assert response.is_blocked
    assert len(calls) == 1


def test_answer_cancellation_during_a_model_call_skips_retry():
    cancel_event = Event()
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        cancel_event.set()
        raise RuntimeError("request failed after cancellation")

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    with pytest.raises(OperationCancelled):
        get_validated_response(client, [], cancel_event=cancel_event)

    assert len(calls) == 1


def test_quote_retry_recopies_literal_evidence_without_relaxing_validation():
    calls = []
    responses = iter(["我叫詹姆斯，朋友叫我詹米。", "我叫詹姆斯，星期三说，朋友叫我詹米。"])

    def create(**kwargs):
        calls.append(kwargs)
        content = json.dumps(dict(is_related=True, answer="詹姆斯，昵称詹米。", reason="原文支持。",
                                  evidence_quotes=[next(responses)]), ensure_ascii=False)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    result = get_validated_response(client, build_answer_messages(
        context_text="我叫詹姆斯，星期三说，朋友叫我詹米。", question="他的名字和昵称？"), retries=1)
    assert not result.is_blocked
    assert len(calls) == 2
    assert "evidence_quotes" in calls[1]["messages"][-1]["content"]


def test_repeated_unsupported_quote_stays_blocked_after_one_retry():
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        content = json.dumps(dict(is_related=True, answer="詹米。", reason="原文支持。",
                                  evidence_quotes=["删改过的引文"]), ensure_ascii=False)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    result = get_validated_response(client, build_answer_messages(context_text="原始引文。", question="问题？"), retries=1)
    assert result.is_blocked
    assert len(calls) == 2
