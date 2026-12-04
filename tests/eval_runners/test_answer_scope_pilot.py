"""预实验须保护冻结输入、连续证据、调用范围和配对上下文。"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval" / "runners"))
import evaluate_answer_scope_pilot as pilot


def _item():
    return {"id": "pilot-01", "corpus": "甲", "question": "阿甲交给谁？", "required_facts": ["交给乙"],
            "evidence": [{"chapter_id": "c", "quote": "阿甲交给乙。"}]}


def _chapters():
    return {"c": {"chapter_id": "c", "doc_id": "d", "title": "第一章", "char_start": 100,
                  "text": "开头。阿甲交给乙。后文。"}}


def test_evidence_must_be_unique_and_continuous():
    item, chapters = _item(), _chapters()
    assert pilot.locate_evidence(item, chapters)[0]["start"] == 3
    item["evidence"][0]["quote"] = "阿甲给乙。"
    with pytest.raises(ValueError, match="不能唯一定位"):
        pilot.locate_evidence(item, chapters)
    item["evidence"][0]["quote"] = "阿甲交给乙。"
    chapters["c"]["text"] *= 2
    with pytest.raises(ValueError, match="不能唯一定位"):
        pilot.locate_evidence(item, chapters)


def test_annotation_requires_answer_facts_before_generation():
    item = _item() | {"required_facts": []}
    with pytest.raises(ValueError, match="先标必要事实"):
        pilot.locate_evidence(item, _chapters())


def test_fixed_context_preserves_source_evidence_and_distractors():
    payload = {"ids": ["x"], "documents": ["另一章阿甲没有交东西。"],
               "metadatas": [{"chapter_id": "other", "chapter": "第二章", "char_start": 200, "char_end": 213}]}
    result = pilot.context_for(_item(), _chapters(), payload)
    assert "阿甲交给乙。" in result["context_text"]
    assert "另一章阿甲没有交东西。" in result["context_text"]
    assert result == pilot.context_for(_item(), _chapters(), payload)
    assert result["context_sha256"] == pilot.sha(result["context_text"])


def test_gold_answers_are_never_sent_and_only_prompt_changes():
    record = {"question": "问题？", "context_text": "原文。", "required_facts": ["绝不能发送的答案标签"]}
    prompts = {"baseline": "基线", "candidate": "候选"}
    baseline, candidate = [pilot.make_messages(record, v, prompts) for v in prompts]
    assert baseline[1:] == candidate[1:]
    assert baseline[0]["content"] != candidate[0]["content"]
    assert "绝不能发送的答案标签" not in json.dumps([baseline, candidate], ensure_ascii=False)


def test_changed_frozen_inputs_are_rejected(monkeypatch):
    data = {"questions": [], "development": [], "prompts": {}, "input_sha256": "incorrect"}
    monkeypatch.setattr(pilot, "read", lambda _: data)
    with pytest.raises(ValueError, match="冻结输入被修改"):
        pilot.verify_frozen()


def test_service_requires_matching_new_question_authorization(monkeypatch):
    monkeypatch.setattr(pilot, "verify_frozen", lambda: {"input_sha256": "frozen"})
    monkeypatch.setattr(pilot, "read", lambda _: {"input_sha256": "other", "max_answer_calls": 100})
    with pytest.raises(ValueError, match="尚未获得匹配授权"):
        pilot.answers()


def test_incomplete_pair_cannot_be_exported_for_review(monkeypatch):
    data = {"questions": [{"id": "q"}], "prompts": {"baseline": "b", "candidate": "c"}}
    monkeypatch.setattr(pilot, "verify_frozen", lambda: data)
    monkeypatch.setattr(pilot, "read", lambda _: {"baseline:q": {}})
    with pytest.raises(ValueError, match="未完整返回"):
        pilot.export_blind()


def test_pair_with_wrong_context_is_rejected(monkeypatch):
    data = {"questions": [{"id": "q", "context_sha256": "correct"}],
            "prompts": {"baseline": "b", "candidate": "c"}}
    monkeypatch.setattr(pilot, "verify_frozen", lambda: data)
    monkeypatch.setattr(pilot, "read", lambda _: {"baseline:q": {"context_sha256": "wrong"},
                                               "candidate:q": {"context_sha256": "wrong"}})
    with pytest.raises(ValueError, match="上下文不一致"):
        pilot.export_blind()


def test_total_budget_cannot_be_reset_by_switching_phase(monkeypatch, tmp_path):
    monkeypatch.setattr(pilot, "OUT", tmp_path)
    (tmp_path / "development_attempts.json").write_text("[]", encoding="utf-8")
    monkeypatch.setattr(pilot, "verify_frozen", lambda: {"input_sha256": "frozen"})
    monkeypatch.setattr(pilot, "deepseek_model", lambda: "model")
    payloads = {"service_authorization.json": {"approved": True, "input_sha256": "frozen", "max_answer_calls": 100},
                "service_plan.json": {"model": "model"}, "development_attempts.json": [{"status": "complete"}] * 101}
    monkeypatch.setattr(pilot, "read", lambda name: payloads[name])
    with pytest.raises(ValueError, match="整轮调用账本已超过上限"):
        pilot.answers()


def test_development_preserves_baseline_open_ended_policy(monkeypatch, tmp_path):
    monkeypatch.setattr(pilot, "OUT", tmp_path)
    monkeypatch.setattr(pilot.experiment, "OUT", tmp_path)
    records = [{"id": str(flag), "baseline_messages": [{"role": "system", "content": "基线"}],
                "context_sha256": "context", "allow_open_ended": flag} for flag in (True, False)]
    monkeypatch.setattr(pilot, "verify_frozen", lambda: {"input_sha256": "frozen", "development": records})
    monkeypatch.setattr(pilot, "read", lambda name: {"approved": True, "input_sha256": "frozen", "max_answer_calls": 100}
                        if name == "service_authorization.json" else {"model": "model"})
    monkeypatch.setattr(pilot, "deepseek_model", lambda: "model")
    client = SimpleNamespace(model="model", records=[], client=SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(pilot.experiment, "RecordedClient", lambda *_: client)
    policies = []

    def respond(*_args, **kwargs):
        policies.append(kwargs["allow_open_ended"])
        return SimpleNamespace(model_dump=lambda: {"answer": "答复"})

    monkeypatch.setattr(pilot, "get_validated_response", respond)
    monkeypatch.setattr(pilot, "write_json", lambda *_: None)
    pilot.answers(development=True)
    assert policies == [True, False]
    assert records[0]["baseline_messages"][0]["content"] == "基线"
