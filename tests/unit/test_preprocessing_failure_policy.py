from __future__ import annotations

import json
from threading import Event
from types import SimpleNamespace

import pytest

from core import OperationCancelled
from core.config import preprocess_fallback_enabled
from preprocessing import enrichment as enrichment_module
from preprocessing.enrichment import DeepSeekEnricher, build_enricher


class FakeAPIError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class FakeCompletions:
    def __init__(self, outcomes: list[object]) -> None:
        self.outcomes = list(outcomes)
        self.calls = 0

    def create(self, **_kwargs):
        self.calls += 1
        outcome = self.outcomes[min(self.calls - 1, len(self.outcomes) - 1)]
        if isinstance(outcome, Exception):
            raise outcome
        content = json.dumps(outcome, ensure_ascii=False)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


def _enricher(tmp_path, outcomes: list[object], *, allow_fallback: bool) -> tuple[DeepSeekEnricher, FakeCompletions]:
    completions = FakeCompletions(outcomes)
    enricher = DeepSeekEnricher(
        enabled=True,
        cache_dir=tmp_path,
        max_retries=3,
        allow_fallback=allow_fallback,
    )
    enricher._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return enricher, completions


def _enrich_chunk(enricher: DeepSeekEnricher):
    return enricher.enrich_chunk(
        chapter_title="第一章",
        text="测试正文",
        fallback_keywords=["测试"],
        fallback_metadata={"persons": []},
    )


def test_preprocess_fallback_is_disabled_by_default(monkeypatch) -> None:
    monkeypatch.delenv("RAG_PREPROCESS_ALLOW_FALLBACK", raising=False)

    assert preprocess_fallback_enabled() is False


def test_missing_api_key_aborts_before_preprocessing(monkeypatch) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="API_KEY is missing"):
        build_enricher(enabled=True, allow_fallback=False)


def test_missing_api_key_is_marked_degraded_when_fallback_is_allowed(monkeypatch) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    enricher = build_enricher(enabled=True, allow_fallback=True)

    assert enricher is not None
    assert _enrich_chunk(enricher).degraded is True


def test_insufficient_balance_aborts_immediately(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    enricher, completions = _enricher(
        tmp_path,
        [FakeAPIError("Insufficient Balance", status_code=402)],
        allow_fallback=False,
    )

    with pytest.raises(RuntimeError, match="status=402"):
        _enrich_chunk(enricher)

    assert completions.calls == 1
    assert list(tmp_path.glob("*.json")) == []


def test_insufficient_balance_uses_fallback_only_when_explicitly_allowed(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    enricher, completions = _enricher(
        tmp_path,
        [FakeAPIError("Insufficient Balance", status_code=402)],
        allow_fallback=True,
    )

    result = _enrich_chunk(enricher)

    assert result.degraded is True
    assert result.used_llm is False
    assert completions.calls == 1
    assert list(tmp_path.glob("*.json")) == []


def test_retryable_failure_aborts_after_retry_limit(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setattr(enrichment_module.time, "sleep", lambda _seconds: None)
    enricher, completions = _enricher(
        tmp_path,
        [RuntimeError("temporary network failure")],
        allow_fallback=False,
    )

    with pytest.raises(RuntimeError, match="failed after 3 attempts"):
        _enrich_chunk(enricher)

    assert completions.calls == 3


def test_successful_enrichment_is_cached_and_reused(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    enricher, completions = _enricher(
        tmp_path,
        [{"summary": "摘要", "keywords": ["测试"], "persons": ["甲"]}],
        allow_fallback=False,
    )

    first = _enrich_chunk(enricher)
    second = _enrich_chunk(enricher)

    assert first.used_llm is True
    assert second.used_llm is True
    assert completions.calls == 1
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_cancelled_enrichment_does_not_call_api(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    cancel_event = Event()
    cancel_event.set()
    enricher, completions = _enricher(tmp_path, [{"keywords": ["测试"]}], allow_fallback=False)
    enricher.cancel_event = cancel_event

    with pytest.raises(OperationCancelled):
        _enrich_chunk(enricher)

    assert completions.calls == 0


def test_disabled_document_enrichment_preserves_local_pipeline_without_api(tmp_path, monkeypatch) -> None:
    from preprocessing.pipeline import _load_text, preprocess_files

    monkeypatch.setattr(enrichment_module, "DEEPSEEK_PREPROCESS_ENABLED", False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    def forbidden_client(_self):
        raise AssertionError("关闭文档增强后不应创建 LLM 客户端")

    monkeypatch.setattr(DeepSeekEnricher, "_client_instance", forbidden_client)
    path = tmp_path / "第一卷 测试.txt"
    path.write_text("第一章 开头\n" + "哈利举起魔杖，赫敏打开那扇门。" * 70 + "\n第二章 结尾\n哈利放下魔杖。", encoding="utf-8")
    result = preprocess_files([path], base_dir=tmp_path)
    loaded = _load_text(path, base_dir=tmp_path)
    assert result.documents[0].metadata["llm_enrichment"] is False
    assert [c.title for c in result.chapters] == ["第一章 开头", "第二章 结尾"]
    original_chunks = [c for c in result.chunks if not c.metadata.get("is_synthetic_role_index")]
    assert len(original_chunks) >= 3
    assert all(c.keywords and c.metadata.get("volume_index") == 1 for c in original_chunks)
    assert all(0 <= c.char_start < c.char_end <= len(loaded.normalized_text) for c in original_chunks)
    assert all(not c.metadata.get("llm_enriched") for c in result.chunks)
