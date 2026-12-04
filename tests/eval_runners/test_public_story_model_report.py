"""报告的离线数据一致性与部分执行边界；不调用任何服务。"""

from __future__ import annotations

import json

import pytest

from eval.runners import report_public_story_models as report


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


@pytest.fixture
def frozen(tmp_path):
    queries = [{"id": "q1", "story_id": "story", "length_bucket": "small", "question": "问题"}]
    chunks = {str(size): [{"id": f"{size}-one", "story_id": "story", "text": "甲乙丙丁戊己庚辛壬癸",
                           "char_start": 0, "char_end": 10}] for size in (500, 800, 1200)}
    inputs = {"queries": queries, "chunks": chunks}
    gold = {"questions": [queries[0] | {"gold_evidence_sets": [[{"char_start": 2, "char_end": 8}]]}]}
    write(tmp_path / "inputs.json", inputs)
    write(tmp_path / "gold.json", gold)
    manifest = {"questions": 1, "contexts": 1, "fetch_k": 56, "answer_model_requests": 0,
                "inputs_sha256": report.sha256(tmp_path / "inputs.json"),
                "gold_sha256": report.sha256(tmp_path / "gold.json"),
                "scope_budgets": {"raw-light": {"embedding_requests": 16, "rerank_requests": 4, "generation_requests": 0}}}
    write(tmp_path / "manifest.json", manifest)
    manifest_sha = report.sha256(tmp_path / "manifest.json")
    rows, comparisons = [], {}
    for config in report.CONFIGS:
        size = config.removeprefix("raw") if config.startswith("raw") else "800"
        measure = {"chunk_ids": [f"{size}-one"], "body_chars": 10, "coverage": 1.0, "any": True, "full": True}
        rows.append({key: queries[0][key] for key in ("id", "story_id", "length_bucket")} |
                    {"config": config, "stages": {stage: dict(measure) for stage in report.STAGES}})
        if config != "raw800":
            comparisons[config] = [{"metric": "body8k_coverage", "questions": 1, "family_comparisons": 4,
                                    "micro_delta": 0.0, "macro_delta": 0.0,
                                    "micro_ci_family95": [0.0, 0.0], "macro_ci_family95": [0.0, 0.0]}]
    result = {"manifest_sha256": manifest_sha, "rows": rows, "comparisons": comparisons}
    ledger = {"manifest_sha256": manifest_sha, "attempts": []}
    write(tmp_path / "attempts.json", ledger)
    return tmp_path, result, ledger


def test_complete_report_checks_real_gold_and_marks_no_heavy(frozen):
    directory, result, _ = frozen
    write(directory / "results.json", result)

    outcome = report.make_report(directory)
    text = (directory / "report.md").read_text(encoding="utf-8")

    assert outcome["status"] == "complete"
    assert "四组完整冻结题集" in text
    assert "主判定事先固定为8K字符覆盖的上下文宏平均" in text
    assert "重度预处理未运行" in text
    assert "文档生成实际请求 **0**" in text
    assert "不是回答准确率" in text
    assert "10.0/10.0" in text
    assert "本次输入没有超过56块" in text
    assert "原有证据→无证据" in text


def test_missing_config_question_does_not_publish_effect(frozen):
    directory, result, _ = frozen
    result["rows"].pop()
    write(directory / "results.json", result)

    with pytest.raises(ValueError, match="完整冻结题集"):
        report.make_report(directory)
    assert not (directory / "report.md").exists()


def test_sha_mismatch_and_unfrozen_input_do_not_publish_effect(frozen):
    directory, result, _ = frozen
    result["manifest_sha256"] = "wrong"
    write(directory / "results.json", result)
    with pytest.raises(ValueError, match="SHA"):
        report.make_report(directory)
    result["manifest_sha256"] = report.sha256(directory / "manifest.json")
    write(directory / "results.json", result)
    (directory / "inputs.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA"):
        report.make_report(directory)
    assert not (directory / "report.md").exists()


def test_pending_reports_progress_without_reading_large_input(frozen):
    directory, _, ledger = frozen
    ledger["attempts"] = [{"kind": "embedding", "status": "pending", "cache_key": "batch",
                           "units": 16, "input_chars": 8000}]
    write(directory / "attempts.json", ledger)
    # 仅进度读取小清单与账本，不需反复读整份大输入；效果报告仍严格核验 SHA。
    (directory / "inputs.json").unlink()

    outcome = report.make_report(directory)
    text = (directory / "report.md").read_text(encoding="utf-8")

    assert outcome["status"] == "progress"
    assert "尚未完成" in text
    assert "不包含有效效果结论" in text
    assert "主指标：8K" not in text
    assert outcome["usage"]["embedding"]["pending"] == 1
    assert outcome["usage"]["embedding"]["chars"] == 8000


def test_traceback_reports_failed_stop_without_effect(frozen):
    directory, _, _ = frozen
    (directory / "model_run.log").write_text(
        "Traceback (most recent call last):\nPermissionError: private local details", encoding="utf-8")

    outcome = report.make_report(directory)
    text = (directory / "report.md").read_text(encoding="utf-8")

    assert outcome["status"] == "failed"
    assert "执行异常停止，尚无有效模型效果结果" in text
    assert "模型请求失败" not in text
    assert "private local details" not in text
    assert "主指标：8K" not in text


def test_failed_api_ledger_is_distinguished_from_local_traceback(frozen):
    directory, _, ledger = frozen
    ledger["attempts"] = [{"kind": "embedding", "status": "failed", "cache_key": "failed-batch",
                           "units": 16, "input_chars": 8000, "error_type": "APIStatusError"}]
    write(directory / "attempts.json", ledger)

    outcome = report.make_report(directory)
    text = (directory / "report.md").read_text(encoding="utf-8")

    assert outcome["status"] == "failed"
    assert "模型请求失败，执行已停止" in text
    assert "执行异常停止" not in text
    assert "主指标：8K" not in text


def test_invalid_stage_and_double_counted_ledger_are_rejected(frozen):
    directory, result, ledger = frozen
    result["rows"][0]["stages"]["body8k"]["coverage"] = float("nan")
    write(directory / "results.json", result)
    with pytest.raises(ValueError, match="覆盖比例无效"):
        report.make_report(directory)
    attempt = {"kind": "embedding", "status": "complete", "cache_key": "one", "units": 16, "input_chars": 80,
               "seconds": 2.0, "usage": {"prompt_tokens": 10, "completion_tokens": 0, "total_tokens": 10}}
    ledger["attempts"] = [attempt]
    summary = report.ledger_summary(ledger, ledger["manifest_sha256"])
    assert summary["embedding"]["total_tokens"] == 10
    assert summary["embedding"]["requests"] == 1
    assert summary["embedding"]["seconds"] == 2.0
    ledger["attempts"].append(attempt)
    with pytest.raises(ValueError, match="重复缓存键"):
        report.ledger_summary(ledger, ledger["manifest_sha256"])
