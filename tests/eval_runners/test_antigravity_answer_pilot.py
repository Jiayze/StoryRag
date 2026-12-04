"""真实调用前用离线反例验证缓存、失败停止和事件守卫。"""
import json
from types import SimpleNamespace

import pytest

from eval.runners import run_antigravity_answer_pilot as pilot


def output(model=pilot.MODEL, extra=None):
    events = [{"event": "init", "init": {"model": model}},
              {"event": "result", "result": {"status": "SUCCESS", "response": '{"items": []}'}}]
    if extra:
        events.insert(1, extra)
    return SimpleNamespace(returncode=0, stdout="\n".join(map(json.dumps, events)), stderr="")


def test_success_cache_reused(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(pilot.subprocess, "run", lambda *a, **k: calls.append(a) or output())
    run = pilot.Pilot([], {}, tmp_path)
    run.request("synthetic", "score")
    run.request("synthetic", "score")
    assert len(calls) == 1


def test_failure_blocks_retry(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(pilot.subprocess, "run", lambda *a, **k: calls.append(a) or SimpleNamespace(returncode=3, stdout="", stderr="failed"))
    run = pilot.Pilot([], {}, tmp_path)
    with pytest.raises(RuntimeError):
        run.request("synthetic", "score")
    with pytest.raises(RuntimeError, match="不自动重试"):
        pilot.Pilot([], {}, tmp_path).request("synthetic", "score")
    assert len(calls) == 1


@pytest.mark.parametrize("result", [output(model="wrong-model"), output(extra={"event": "tool_call"})])
def test_bad_execution_not_accepted(tmp_path, monkeypatch, result):
    monkeypatch.setattr(pilot.subprocess, "run", lambda *a, **k: result)
    run = pilot.Pilot([], {}, tmp_path)
    with pytest.raises(ValueError):
        run.request("synthetic", "score")
    assert list(run.ledger.values())[0]["status"] == "failed"


def test_incomplete_answers_cannot_score(tmp_path, monkeypatch):
    run = pilot.Pilot([{}], {}, tmp_path)
    monkeypatch.setattr(run, "request", lambda *a: pytest.fail("不能补发请求"))
    with pytest.raises(RuntimeError, match="回答不完整"):
        run.score()


def test_single_answer_array_only_unwraps_transport():
    events = [{"event": "init", "init": {"model": pilot.MODEL}},
              {"event": "result", "result": {"status": "SUCCESS", "response": '[{"answer":"原始答案"}]'}}]
    text = "\n".join(map(json.dumps, events))
    value, result = pilot.decode(text, answer=True)
    assert value == {"answer": "原始答案"}
    assert result["response"] == '[{"answer":"原始答案"}]'
    events[-1]["result"]["response"] = '[{},{}]'
    with pytest.raises(ValueError, match="仅含一个"):
        pilot.decode("\n".join(map(json.dumps, events)), answer=True)


def test_explicit_full_limits_allow_more_than_pilot(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(pilot.subprocess, "run", lambda *a, **k: calls.append(a) or output())
    run = pilot.Pilot([], {}, tmp_path, limits={"answer": 20, "score": 13})
    for i in range(13):
        run.request(str(i), "score")
    with pytest.raises(RuntimeError, match="次数上限"):
        run.request("over-cap", "score")
    assert len(calls) == 13


def test_full_report_keeps_uncertainty_without_root_review(tmp_path):
    from eval.runners.run_antigravity_full_self_eval import FullRun
    run = FullRun([{}], {}, tmp_path)
    run.answers = [{"id": "synthetic", "config": "baseline8k", "review": {}, "needs_review": True,
                    "primary": None, "source_locations_valid": False, "qa_f1": 0.0}]
    run.report()
    result = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert result["root_content_reviews"] == 0
    assert result["groups"]["baseline8k"]["uncertain"] == 1
    assert result["groups"]["baseline8k"]["correct_and_supported"] == 0


def test_provider_input_refusal_is_not_success():
    result = output()
    events = [json.loads(line) for line in result.stdout.splitlines()]
    events[-1]["result"]["response"] = "The prompt could not be submitted. The prompt contains sensitive words."
    with pytest.raises(RuntimeError, match="拒绝提交输入"):
        pilot.decode("\n".join(map(json.dumps, events)))


def test_sonnet_profile_and_cache_are_separate(tmp_path, monkeypatch):
    from eval.runners.run_antigravity_full_self_eval import SONNET, model_settings
    out, cli = model_settings(SONNET)
    assert "sonnet" in out.name and "--effort" not in cli
    assert json.loads(cli[cli.index("--json-schema")+1]) == {"type": "object"}
    result = output(model=SONNET)
    events = [json.loads(line) for line in result.stdout.splitlines()]
    events[-1]["result"].update(structured_output={"items": []}, json_schema=pilot.output_schema("score"))
    result.stdout = "\n".join(map(json.dumps, events))
    monkeypatch.setattr(pilot.subprocess, "run", lambda *a, **k: result)
    run = pilot.Pilot([], {}, tmp_path, model=SONNET, cli=cli)
    run.request("synthetic", "score")
    record = json.loads(next((tmp_path / "cache").iterdir()).read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="模型不符"):
        pilot.decode(record["stdout"])


def test_structured_finish_uses_canonical_client_output():
    events = [{"event": "init", "init": {"model": pilot.MODEL}},
              {"event": "step_update", "step_update": {"step_type": "finish", "state": "DONE"}},
              {"event": "result", "result": {"status": "SUCCESS", "response": '{"items":[]}',
               "structured_output": {"items": []}, "json_schema": {"type": "object"}}}]
    value, _ = pilot.decode("\n".join(map(json.dumps, events)), structured=True)
    assert value == {"items": []}
    with pytest.raises(ValueError):
        pilot.decode("\n".join(map(json.dumps, events)))
    events[-1]["result"]["structured_output"] = {"items": ["changed"]}
    events[-1]["result"]["response"] += '\n{"toolAction":"Finishing the task"}'
    value, _ = pilot.decode("\n".join(map(json.dumps, events)), structured=True)
    assert value == {"items": ["changed"]}
    with pytest.raises(ValueError, match="schema不符"):
        pilot.decode("\n".join(map(json.dumps, events)), structured=True, expected_schema={"type": "array"})


def test_structured_finish_cannot_hide_operational_tool():
    events = [{"event": "init", "init": {"model": pilot.MODEL}},
              {"event": "step_update", "step_update": {"step_type": "finish", "state": "DONE", "tool_name": "run_command"}},
              {"event": "result", "result": {"status": "SUCCESS", "response": '{}',
               "structured_output": {}, "json_schema": {"type": "object"}}}]
    with pytest.raises(ValueError):
        pilot.decode("\n".join(map(json.dumps, events)), structured=True)


def test_structured_active_finish_is_only_format_submission():
    events = [{"event": "init", "init": {"model": pilot.MODEL}},
              {"event": "step_update", "step_update": {"step_type": "tool", "state": "ACTIVE", "tool_name": "finish",
               "tool_info": {"name": "finish", "parameters": {}}}},
              {"event": "result", "result": {"status": "SUCCESS", "response": '{}',
               "structured_output": {}, "json_schema": {"type": "object"}}}]
    assert pilot.decode("\n".join(map(json.dumps, events)), structured=True)[0] == {}
    events[1]["step_update"]["tool_name"] = "run_command"
    with pytest.raises(ValueError):
        pilot.decode("\n".join(map(json.dumps, events)), structured=True)
