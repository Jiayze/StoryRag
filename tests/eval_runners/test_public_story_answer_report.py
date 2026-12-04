"""完整回答及独立盲审的报告边界；人工语料、模拟API，不读取正式实验缓存。"""

from __future__ import annotations

import copy
import json

import pytest
from test_public_story_answers import (
    answer_fixture as answer_fixture,
    disable_project_env_loading as disable_project_env_loading,
    freeze_run,
    mock_answer_service,
)

from eval.runners import report_public_story_answers as reporter, run_public_story_answers as runner


@pytest.fixture
def completed_reviews(answer_fixture, monkeypatch):
    """复用两题人工fixture生成真实缓存和盲审导出，避免镜像导出实现。"""
    context_path, _, _, contexts = answer_fixture
    # 效果差异fixture必须有不同输入，不能给同一缓存回答打相反核心标签。
    for row in contexts["rows"]:
        extra = {8000: 1, 12000: 2, 16000: 3}[row["budget"]] if row["config"] != "raw800" else 0
        row["actual_body_chars"] = 8 + extra
        row["segments"][0]["char_end"] = 8 + extra
    reporter.write_json(context_path, contexts)
    run = freeze_run(answer_fixture, approved=True)
    calls, _ = mock_answer_service(monkeypatch)
    assert run.answers()["complete"] is True
    assert len(calls) == run.manifest["unique_payloads"] == 8
    run.export()
    payload = json.loads((run.out / "blind_review.json").read_text(encoding="utf-8"))
    blind_key = json.loads((run.out / "blind_key.json").read_text(encoding="utf-8"))
    for item in payload["items"]:
        item["review"].update({field: True for field in reporter.REVIEW_FIELDS})
    reporter.write_json(run.out / "blind_review.json", payload)
    # 报告边界测试不替代官方F1兼容测试，这里只固定无关的次指标。
    monkeypatch.setattr(reporter, "qa_f1_zh_score", lambda prediction, reference: float(prediction == reference))
    return run, payload, blind_key, calls


def assert_no_final_report(run):
    assert not (run.out / "final_report.json").exists()
    assert not (run.out / "final_report.md").exists()


def test_incomplete_answer_cache_cannot_produce_effect_report_or_send_requests(completed_reviews, monkeypatch):
    run, _, _, calls = completed_reviews
    (run.cache / (run.rows[0]["cache_key"] + ".json")).unlink()
    monkeypatch.setattr(runner.AnswerRun, "request", lambda *args: pytest.fail("报告阶段补发回答API"))

    with pytest.raises(RuntimeError, match="尚未完整"):
        reporter.report(run.out)

    assert len(calls) == run.manifest["unique_payloads"]
    assert_no_final_report(run)


@pytest.mark.parametrize("defect", ["missing_item", "unset_review", "string_boolean"])
def test_partial_or_unfilled_blind_reviews_cannot_produce_effect_conclusion(completed_reviews, defect):
    run, payload, _, _ = completed_reviews
    if defect == "missing_item":
        payload["items"].pop()
    elif defect == "unset_review":
        payload["items"][0]["review"]["core_supported"] = None
    else:
        payload["items"][0]["review"]["core_correct"] = "true"
    reporter.write_json(run.out / "blind_review.json", payload)

    with pytest.raises(ValueError):
        reporter.report(run.out)
    assert_no_final_report(run)


@pytest.mark.parametrize("defect", ["duplicate_blind_id", "wrong_identity_map"])
def test_blind_ids_and_frozen_identity_mapping_are_unique_and_exact(completed_reviews, defect):
    run, payload, blind_key, _ = completed_reviews
    if defect == "duplicate_blind_id":
        payload["items"][-1]["blind_id"] = payload["items"][0]["blind_id"]
        reporter.write_json(run.out / "blind_review.json", payload)
    else:
        keys = list(blind_key)
        blind_key[keys[-1]] = copy.deepcopy(blind_key[keys[0]])
        reporter.write_json(run.out / "blind_key.json", blind_key)

    with pytest.raises(ValueError):
        reporter.report(run.out)
    assert_no_final_report(run)


def test_reviewers_cannot_edit_delivered_answer_or_reference_evidence(completed_reviews):
    run, payload, _, _ = completed_reviews
    payload["items"][0]["response"]["answer"] = "替换后的正确答案"
    payload["items"][0]["reference_evidence"] = "替换后的证据"
    reporter.write_json(run.out / "blind_review.json", payload)

    with pytest.raises(ValueError, match="只能填写review"):
        reporter.report(run.out)
    assert_no_final_report(run)


def test_source_validity_review_cannot_override_failed_coordinate_audit(completed_reviews):
    run, payload, blind_key, _ = completed_reviews
    answers = run.complete_answers()
    answers["rows"][0]["source_locations_valid"] = False

    with pytest.raises(ValueError, match="坐标校验矛盾"):
        reporter.reviewed_rows(run, answers, payload, blind_key)


def test_primary_requires_core_correct_and_supported_not_just_valid_quotes(completed_reviews):
    run, payload, blind_key, calls = completed_reviews
    for item in payload["items"]:
        identity = blind_key[item["blind_id"]]
        if identity["config"] == "candidate8k" and identity["id"] == "q-0":
            item["review"]["core_supported"] = False
    reporter.write_json(run.out / "blind_review.json", payload)

    result = reporter.report(run.out)

    assert result["complete"] is True
    assert result["usage"]["new_requests"] == 0
    assert len(calls) == run.manifest["unique_payloads"]
    assert result["primary"]["groups"]["candidate8k"]["primary"]["micro"] == 0.5
    assert result["primary"]["groups"]["candidate8k"]["review_counts"]["source_locations_valid"] == 2
    assert result["primary"]["groups"]["baseline8k"]["primary"]["micro"] == 1.0
    assert (run.out / "final_report.json").exists()
    assert (run.out / "final_report.md").exists()


def test_primary_pairing_resamples_200_contexts_and_corrects_three_comparisons(monkeypatch):
    base = [{"id": f"q-{index:03d}", "story_id": f"story-{index:03d}",
             "length_bucket": ("small", "medium", "large")[index % 3], "primary": index != 0}
            for index in range(200)]
    base.append(dict(base[0], id="q-200"))
    variant = [dict(row, primary=True) for row in reversed(base)]
    actual_comparison = reporter.paired_comparison
    family_arguments = []

    def record_comparison(*args, **kwargs):
        family_arguments.append(kwargs["family_comparisons"])
        return actual_comparison(*args, **kwargs)

    monkeypatch.setattr(reporter, "paired_comparison", record_comparison)

    result = reporter.primary_comparison(base, variant)

    assert result["questions"] == 201
    assert result["contexts"] == 200
    assert result["micro_delta"] == pytest.approx(2 / 201)
    assert result["macro_delta"] == pytest.approx(1 / 200)
    assert family_arguments == [3]
    assert result["family_endpoint"] == "core_correct_and_supported context macro"
    assert result["macro_ci_family95"][0] <= result["macro_ci95"][0]
    assert result["macro_ci_family95"][1] >= result["macro_ci95"][1]
    variant.pop()
    with pytest.raises(ValueError):
        reporter.primary_comparison(base, variant)


def test_longer_context_reports_both_saved_and_harmed_questions_even_when_average_is_equal(completed_reviews):
    run, payload, blind_key, calls = completed_reviews
    for item in payload["items"]:
        identity = blind_key[item["blind_id"]]
        if (identity["config"], identity["id"]) in {("candidate8k", "q-1"), ("candidate16k", "q-0")}:
            item["review"]["core_correct"] = False
    reporter.write_json(run.out / "blind_review.json", payload)

    result = reporter.report(run.out)

    assert len(calls) == run.manifest["unique_payloads"]
    groups = result["primary"]["groups"]
    assert groups["candidate8k"]["primary"]["micro"] == groups["candidate16k"]["primary"]["micro"] == 0.5
    diagnostic = result["long_context_diagnostic"]
    assert diagnostic["comparison"] == "candidate8k_to_candidate16k"
    assert diagnostic["counts"] == {"both_correct": 0, "both_wrong": 0,
                                    "baseline_correct_variant_wrong": 1, "baseline_wrong_variant_correct": 1}
    assert [row["id"] for row in diagnostic["became_wrong"]] == ["q-0"]
    assert [row["id"] for row in diagnostic["became_correct"]] == ["q-1"]
    assert result["method"]["family_comparisons"] == 3


@pytest.mark.parametrize("defect", ["duplicate_question", "wrong_story"])
def test_transition_diagnostics_reject_duplicate_or_misaligned_pairing(defect):
    base = [{"id": "q1", "story_id": "story", "length_bucket": "small", "primary": True}]
    variant = copy.deepcopy(base)
    if defect == "duplicate_question":
        variant.append(copy.deepcopy(variant[0]))
    else:
        variant[0]["story_id"] = "another-story"

    with pytest.raises(ValueError):
        reporter.paired_transitions(base, variant)


def test_same_question_and_payload_require_consistent_core_review_but_allow_local_source_fields(answer_fixture, monkeypatch):
    run = freeze_run(answer_fixture, approved=True)
    calls, _ = mock_answer_service(monkeypatch)
    answers = run.answers()
    run.export()
    payload = json.loads((run.out / "blind_review.json").read_text(encoding="utf-8"))
    blind_key = json.loads((run.out / "blind_key.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(reporter, "qa_f1_zh_score", lambda prediction, reference: float(prediction == reference))
    for item in payload["items"]:
        item["review"].update({field: True for field in reporter.REVIEW_FIELDS})
    target = next(item for item in payload["items"]
                  if (blind_key[item["blind_id"]]["id"], blind_key[item["blind_id"]]["config"]) == ("q-0", "candidate16k"))
    # 仅变更局部引用和来源评价不应制造核心判定冲突。
    target["review"]["quote_supports_answer"] = False
    target["review"]["source_locations_valid"] = False
    assert len(reporter.reviewed_rows(run, answers, payload, blind_key)) == 8
    for field in ("core_correct", "core_supported"):
        target["review"][field] = False
        with pytest.raises(ValueError, match="核心盲审判定不一致"):
            reporter.reviewed_rows(run, answers, payload, blind_key)
        target["review"][field] = True

    assert len(reporter.reviewed_rows(run, answers, payload, blind_key)) == 8
    assert len(calls) == run.manifest["unique_payloads"] == 2
