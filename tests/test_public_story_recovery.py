"""一次显式超时恢复的费用、授权和失败边界；全部使用人工文本与模拟请求。"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from scripts import recover_public_story_rerank as recovery
from scripts import run_public_story_models as runner
from scripts.report_public_story_models import ledger_summary


@pytest.fixture
def recovery_run(tmp_path):
    cache = tmp_path / "cache"
    key = "original-timeout"
    row = {"kind": "rerank", "cache_key": key, "units": 1, "input_chars": 4,
           "cache_path": str(cache / "rerank" / (key + ".json")),
           "status": "failed", "error_type": "ReadTimeout", "seconds": 90.0}
    ledger = runner.Ledger(tmp_path / "attempts.json", "manifest", {
        "rerank_requests": 3, "rerank_pairs": 3, "rerank_chars": 12,
    })
    ledger.record["attempts"] = [row]
    runner.write_json(ledger.path, ledger.record)
    return SimpleNamespace(approved=True, cache=cache, out=tmp_path, manifest_sha256="manifest", ledger=ledger,
                           manifest={"endpoints": {"rerank": "https://api.siliconflow.cn/v1/rerank"},
                                     "models": {"rerank": "BAAI/bge-reranker-v2-m3"}},
                           validate_attempt_cache=lambda _: False)


def artificial_batch(monkeypatch):
    monkeypatch.setattr(recovery, "find_failed_batch", lambda *_: ("问", [("pair", {"text": "原文块"})]))


def test_explicit_recovery_counts_both_attempts_and_preserves_original_error(recovery_run, monkeypatch):
    artificial_batch(monkeypatch)
    def call(*_):
        durable = json.loads(recovery_run.ledger.path.read_text(encoding="utf-8"))
        assert durable["attempts"][0]["recovery_attempts"][0]["status"] == "pending"
        return [{"cache_key": "pair", "score": 0.8}], {"total_tokens": 9}
    result = recovery.recover(recovery_run, "original-timeout", authorize=True, call=call)
    original = recovery_run.ledger.record["attempts"][0]
    assert result["new_requests"] == 1
    assert original["status"] == "recovered" and original["error_type"] == "ReadTimeout"
    assert original["seconds"] == 90.0
    assert recovery_run.ledger.totals() == {"rerank_requests": 2, "rerank_pairs": 2, "rerank_chars": 8}
    report = ledger_summary(recovery_run.ledger.record, "manifest")["rerank"]
    assert (report["requests"], report["recovered"], report["complete"], report["units"], report["chars"]) == (2, 1, 1, 2, 8)
    # 即使删除了有效缓存，也不能因重复执行命令再次外发该批。
    with pytest.raises(RuntimeError, match="一次恢复机会"):
        recovery.recover(recovery_run, "original-timeout", authorize=True, call=lambda *_: pytest.fail("重复外发"))


def test_recovery_failure_stops_and_never_retries(recovery_run, monkeypatch):
    artificial_batch(monkeypatch)
    calls = []
    def call(*_):
        calls.append(1)
        raise TimeoutError("模拟请求失败")
    with pytest.raises(RuntimeError, match="不再重试"):
        recovery.recover(recovery_run, "original-timeout", authorize=True, call=call)
    with pytest.raises(RuntimeError, match="一次恢复机会"):
        recovery.recover(recovery_run, "original-timeout", authorize=True, call=call)
    assert calls == [1]
    assert recovery_run.ledger.totals()["rerank_requests"] == 2
    with pytest.raises(RuntimeError, match="未完成请求"):
        recovery_run.ledger.begin("rerank", "other", 1, 1, "unused")


def test_recovery_refuses_exceeded_budget_before_sending(recovery_run, monkeypatch):
    artificial_batch(monkeypatch)
    recovery_run.ledger.budget["rerank_requests"] = 1
    with pytest.raises(RuntimeError, match="原批准预算"):
        recovery.recover(recovery_run, "original-timeout", authorize=True, call=lambda *_: pytest.fail("超预算外发"))
    assert "recovery_attempts" not in recovery_run.ledger.record["attempts"][0]


@pytest.mark.parametrize("approved,authorize", [(False, True), (True, False)])
def test_recovery_requires_manifest_and_explicit_authorization(recovery_run, approved, authorize):
    recovery_run.approved = approved
    with pytest.raises(ValueError, match="显式批准"):
        recovery.recover(recovery_run, "original-timeout", authorize=authorize, call=lambda *_: pytest.fail("未授权外发"))


def test_recovery_rejects_payload_change_and_outside_path(recovery_run, monkeypatch):
    artificial_batch(monkeypatch)
    row = recovery_run.ledger.record["attempts"][0]
    row["input_chars"] = 100
    with pytest.raises(ValueError, match="文本数量或字符数"):
        recovery.recover(recovery_run, "original-timeout", authorize=True)
    row["cache_path"] = str(recovery_run.out / "outside.json")
    with pytest.raises(ValueError, match="缓存路径"):
        recovery.recover(recovery_run, "original-timeout", authorize=True)


def test_recovered_cache_reconciles_without_new_api(recovery_run):
    recovery_run.validate_attempt_cache = lambda _: True
    result = recovery.recover(recovery_run, "original-timeout", authorize=True, call=lambda *_: pytest.fail("缓存重复外发"))
    assert result == {"new_requests": 0, "cached": True}
    assert recovery_run.ledger.totals()["rerank_requests"] == 1


def test_malformed_nested_attempt_is_not_hidden_from_budget(recovery_run):
    row = recovery_run.ledger.record["attempts"][0]
    row["recovery_attempts"] = [row | {"attempt_id": "retry", "units": 999}]
    with pytest.raises(ValueError, match="同一原始"):
        recovery_run.ledger.totals()
