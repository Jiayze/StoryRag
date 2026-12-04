"""校准输出守卫的实质反例；不会调用Antigravity或其他服务。"""

import copy
import hashlib
import json

import pytest

from eval.runners.calibrate_antigravity_scoring import MODEL, assess, audit, checked_response, prepare, synthetic_cases


def valid_payload():
    _, expected = synthetic_cases()
    return {"items": [{"blind_id": key, "review": {**labels, "notes": ["原文证据与判定对应。"]},
                       "needs_review": False} for key, labels in expected.items()]}, expected


def test_expected_labels_and_no_real_accuracy_claim():
    payload, expected = valid_payload()
    result = assess(payload, expected)
    assert result["calibration_passed"]
    assert result["matching_labels"] == result["labels"] == 72
    assert not result["real_answer_accuracy_established"]


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "integer_label", "empty_notes", "extra_field"])
def test_invalid_scores_rejected(mutation):
    payload, expected = valid_payload()
    if mutation == "missing":
        payload["items"].pop()
    elif mutation == "duplicate":
        payload["items"][-1] = copy.deepcopy(payload["items"][0])
    elif mutation == "integer_label":
        payload["items"][0]["review"]["core_correct"] = 1
    elif mutation == "empty_notes":
        payload["items"][0]["review"]["notes"] = []
    else:
        payload["items"][0]["unexpected"] = True
    with pytest.raises(ValueError):
        assess(payload, expected)


def test_wrong_core_or_uncertainty_fails_calibration():
    payload, expected = valid_payload()
    payload["items"][0]["review"]["core_supported"] = False
    payload["items"][1]["needs_review"] = True
    result = assess(payload, expected)
    assert not result["calibration_passed"]
    assert result["matching_labels"] == 71
    assert result["differences"] == [{"blind_id": "synthetic-01", "field": "core_supported",
                                      "expected": True, "actual": False}]
    assert result["needs_review"] == ["synthetic-02"]


def valid_events():
    return [{"event": "init", "init": {"model": MODEL}},
            {"event": "step_update", "step_update": {"step_type": "agent_response"}},
            {"event": "result", "result": {"status": "SUCCESS", "response": json.dumps({"items": []})}}]


def test_valid_model_event_trace():
    payload, result = checked_response(valid_events())
    assert payload == {"items": []}
    assert result["status"] == "SUCCESS"


def test_explicit_sonnet_model_separate_calibration(tmp_path):
    manifest = prepare(tmp_path, model="claude-sonnet-4-6")
    assert manifest["model"] == "claude-sonnet-4-6"
    events = valid_events()
    events[0]["init"]["model"] = manifest["model"]
    checked_response(events, manifest["model"])
    with pytest.raises(ValueError, match="实际模型不符"):
        checked_response(events)
    with pytest.raises(ValueError, match="支持范围"):
        prepare(tmp_path, model="unverified-model")


def test_service_failure_recorded_without_fabricating_score(tmp_path):
    manifest = prepare(tmp_path)
    assert hashlib.sha256((tmp_path / "prompt.txt").read_bytes()).hexdigest() == manifest["prompt_sha256"]
    events = valid_events()
    events[1]["step_update"]["step_type"] = "error_message"
    events[-1]["result"].update(status="ERROR", error="User location is not supported for the API use.",
                                response="", usage={"input_tokens": 0, "output_tokens": 0})
    (tmp_path / "events.ndjson").write_text("\n".join(json.dumps(event) for event in events), encoding="utf-8")
    with pytest.raises(ValueError, match="User location"):
        audit(tmp_path)
    result = json.loads((tmp_path / "audit.json").read_text(encoding="utf-8"))
    assert result["status"] == "ERROR"
    assert result["calibration_passed"] is None
    assert not result["calibration_completed"]
    assert not (tmp_path / "scores.json").exists()
    with pytest.raises(ValueError, match="模型任务未成功完成"):
        checked_response(events)


@pytest.mark.parametrize("mutation", ["model", "failure", "tool_event", "tool_step", "missing_result"])
def test_wrong_model_or_unwanted_execution_rejected(mutation):
    events = valid_events()
    if mutation == "model":
        events[0]["init"]["model"] = "gemini-3.8-flash-high"
    elif mutation == "failure":
        events[-1]["result"]["status"] = "ERROR"
    elif mutation == "tool_event":
        events.insert(1, {"event": "tool_call"})
    elif mutation == "tool_step":
        events[1]["step_update"]["step_type"] = "run_command"
    else:
        events.pop()
    with pytest.raises(ValueError):
        checked_response(events)
