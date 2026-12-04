from __future__ import annotations

import os

from langchain_core.documents import Document

import app_services
from retrieval.formatting import format_debug_table
from retrieval.models import RankedChunk
from retrieval.query_enrichment import DeepSeekQueryEnricher


def _isolate_saved_env(monkeypatch, *keys: str) -> None:
    """save_runtime_settings 直接写 os.environ;先登记原值让 monkeypatch 负责还原。"""
    for key in keys:
        if key in os.environ:
            monkeypatch.setenv(key, os.environ[key])
        else:
            monkeypatch.delenv(key, raising=False)


def test_format_debug_table_omits_preview() -> None:
    chunk = RankedChunk(
        document=Document(
            page_content="这是一段不应进入调试表 preview 列的正文。",
            metadata={"chapter": "第一章", "chunk_index": 7},
        ),
        distance=0.123456,
        dense_score=0.9,
        lexical_score=0.8,
        metadata_score=0.7,
        summary_score=0.6,
        relation_score=0.5,
        position_score=0.4,
        score=0.88,
    )

    rows = format_debug_table([chunk])

    assert rows
    row = rows[0]
    assert "preview" not in row
    for key in ("rank", "score", "distance", "chapter", "chunk"):
        assert key in row
    assert row["chapter"] == "第一章"
    assert row["chunk"] == 7


def test_debug_panel_setting_defaults_to_hidden(monkeypatch) -> None:
    monkeypatch.delenv("STORYRAG_SHOW_DEBUG_PANEL", raising=False)
    monkeypatch.delenv("RAG_TOP_K", raising=False)
    monkeypatch.delenv("RAG_PREPROCESS_ALLOW_FALLBACK", raising=False)

    assert app_services.load_runtime_settings()["STORYRAG_SHOW_DEBUG_PANEL"] == "0"
    assert app_services.load_runtime_settings()["RAG_TOP_K"] == str(app_services.DEFAULT_TOP_K)
    assert app_services.load_runtime_settings()["RAG_PREPROCESS_ALLOW_FALLBACK"] == "false"


def test_top_k_setting_is_validated_and_applied(tmp_path, monkeypatch) -> None:
    env_path = tmp_path / ".env"
    monkeypatch.setattr(app_services, "resolve_project_path", lambda _value, _default: env_path)
    _isolate_saved_env(monkeypatch, "RAG_TOP_K")

    app_services.save_runtime_settings({"RAG_TOP_K": "8"})

    assert "RAG_TOP_K=8" in env_path.read_text(encoding="utf-8")
    assert app_services.load_runtime_settings()["RAG_TOP_K"] == "8"

    app_services.save_runtime_settings({"RAG_TOP_K": "999"})
    assert "RAG_TOP_K=10" in env_path.read_text(encoding="utf-8")

    app_services.save_runtime_settings({"RAG_TOP_K": "not-a-number"})
    assert f"RAG_TOP_K={app_services.DEFAULT_TOP_K}" in env_path.read_text(encoding="utf-8")


def test_save_runtime_settings_persists_debug_panel_flag(tmp_path, monkeypatch) -> None:
    env_path = tmp_path / ".env"

    def fake_resolve_project_path(_value, _default):
        return env_path

    monkeypatch.setattr(app_services, "resolve_project_path", fake_resolve_project_path)
    _isolate_saved_env(monkeypatch, "STORYRAG_SHOW_DEBUG_PANEL")

    app_services.save_runtime_settings({"STORYRAG_SHOW_DEBUG_PANEL": "1"})

    assert "STORYRAG_SHOW_DEBUG_PANEL=1" in env_path.read_text(encoding="utf-8")
    assert app_services.load_runtime_settings()["STORYRAG_SHOW_DEBUG_PANEL"] == "1"

    app_services.save_runtime_settings({"STORYRAG_SHOW_DEBUG_PANEL": "0"})

    assert "STORYRAG_SHOW_DEBUG_PANEL=0" in env_path.read_text(encoding="utf-8")
    assert app_services.load_runtime_settings()["STORYRAG_SHOW_DEBUG_PANEL"] == "0"


def test_save_runtime_settings_persists_query_preprocess_switch(tmp_path, monkeypatch) -> None:
    env_path = tmp_path / ".env"

    monkeypatch.setattr(app_services, "resolve_project_path", lambda _value, _default: env_path)
    _isolate_saved_env(monkeypatch, "RAG_QUERY_PREPROCESS_USE_DEEPSEEK")
    app_services.save_runtime_settings(
        {
            "RAG_QUERY_PREPROCESS_USE_DEEPSEEK": "false",
        }
    )

    persisted = env_path.read_text(encoding="utf-8")
    assert "RAG_QUERY_PREPROCESS_USE_DEEPSEEK=false" in persisted
    assert "RAG_CONTEXT_EXPANSION_USE_DEEPSEEK" not in persisted
    assert DeepSeekQueryEnricher().enabled is False


def test_save_runtime_settings_persists_preprocess_fallback_switch(tmp_path, monkeypatch) -> None:
    env_path = tmp_path / ".env"
    monkeypatch.setattr(app_services, "resolve_project_path", lambda _value, _default: env_path)
    _isolate_saved_env(monkeypatch, "RAG_PREPROCESS_ALLOW_FALLBACK")

    app_services.save_runtime_settings({"RAG_PREPROCESS_ALLOW_FALLBACK": "true"})

    assert "RAG_PREPROCESS_ALLOW_FALLBACK=true" in env_path.read_text(encoding="utf-8")
    assert app_services.load_runtime_settings()["RAG_PREPROCESS_ALLOW_FALLBACK"] == "true"


def test_load_chat_model_options_uses_configured_model_without_api_key(monkeypatch) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setenv("DEEPSEEK_MODEL", "custom-chat-model")

    payload = app_services.load_chat_model_options(fetch_from_api=True)

    assert payload["source"] == "configured"
    assert payload["options"] == [{"label": "custom-chat-model", "value": "custom-chat-model"}]


def test_load_chat_model_options_adds_api_models(monkeypatch) -> None:
    def fake_list_compatible_models(**_kwargs):
        return ["gpt-4o-mini", "gpt-4.1"]

    monkeypatch.setattr(app_services, "list_compatible_models", fake_list_compatible_models)

    payload = app_services.load_chat_model_options(
        {
            "DEEPSEEK_API_KEY": "test-key",
            "DEEPSEEK_API_BASE": "https://example.test/v1",
            "DEEPSEEK_MODEL": "fallback-model",
        },
        fetch_from_api=True,
    )

    assert payload["source"] == "api"
    assert [item["value"] for item in payload["options"]] == ["fallback-model", "gpt-4.1", "gpt-4o-mini"]


def test_load_chat_model_options_does_not_force_legacy_default_when_api_models_exist(monkeypatch) -> None:
    def fake_list_compatible_models(**_kwargs):
        return ["gpt-4o-mini", "gpt-4.1"]

    monkeypatch.setattr(app_services, "list_compatible_models", fake_list_compatible_models)

    payload = app_services.load_chat_model_options(
        {
            "DEEPSEEK_API_KEY": "test-key",
            "DEEPSEEK_API_BASE": "https://example.test/v1",
            "DEEPSEEK_MODEL": "dsv4pro",
        },
        fetch_from_api=True,
    )

    assert payload["source"] == "api"
    assert [item["value"] for item in payload["options"]] == ["gpt-4.1", "gpt-4o-mini"]


def test_load_chat_model_options_falls_back_when_api_model_list_fails(monkeypatch) -> None:
    def fake_list_compatible_models(**_kwargs):
        raise RuntimeError("models endpoint unavailable")

    monkeypatch.setattr(app_services, "list_compatible_models", fake_list_compatible_models)

    payload = app_services.load_chat_model_options(
        {
            "DEEPSEEK_API_KEY": "test-key",
            "DEEPSEEK_API_BASE": "https://example.test/v1",
            "DEEPSEEK_MODEL": "fallback-model",
        },
        fetch_from_api=True,
    )

    assert payload["source"] == "configured"
    assert payload["options"] == [{"label": "fallback-model", "value": "fallback-model"}]
    assert "models endpoint unavailable" in payload["error"]
