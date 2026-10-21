from __future__ import annotations

import os

import app_services
import retrieval.config as retrieval_config
from llm import client as llm_client
from preprocessing.enrichment import DeepSeekEnricher
from retrieval import embedding as retrieval_embedding


NEW_DEEPSEEK_KEY = "new-deepseek-key"
NEW_DEEPSEEK_BASE = "https://new.deepseek.example/v1"
NEW_DEEPSEEK_MODEL = "new-chat-model"
NEW_SILICONFLOW_KEY = "new-siliconflow-key"
NEW_SILICONFLOW_BASE = "https://new.siliconflow.example/v1"
NEW_EMBEDDING_MODEL = "new-embedding-model"


def _base_url(value: object) -> str:
    # openai 客户端会把 base_url 规范化为带尾部斜杠的形式
    return str(value).rstrip("/")


def _save_settings(tmp_path, monkeypatch, settings: dict[str, str]):
    """保存设置到 tmp_path 下的 .env,绝不触碰仓库真实 .env。"""
    env_path = tmp_path / ".env"
    monkeypatch.setattr(app_services, "resolve_project_path", lambda _value, _default: env_path)
    for key in settings:
        # save_runtime_settings 会直接写 os.environ;先登记原值,交给 monkeypatch 还原,
        # 避免测试保存的新值泄漏到本会话后续测试。
        if key in os.environ:
            monkeypatch.setenv(key, os.environ[key])
        else:
            monkeypatch.delenv(key, raising=False)
    # _apply_runtime_settings 还会就地改写 retrieval.config 的模块级常量与集合元数据,
    # monkeypatch 只能还原它登记过的对象,所以这两个也要显式登记。
    monkeypatch.setattr(retrieval_config, "EMBEDDING_MODEL", retrieval_config.EMBEDDING_MODEL)
    monkeypatch.setitem(
        retrieval_config.COLLECTION_METADATA,
        "embedding_model",
        retrieval_config.COLLECTION_METADATA.get("embedding_model"),
    )
    app_services.save_runtime_settings(settings)
    return env_path


def test_saved_runtime_settings_apply_to_next_llm_requests(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "old-deepseek-key")
    monkeypatch.setenv("DEEPSEEK_API_BASE", "https://old.deepseek.example/v1")
    monkeypatch.setenv("DEEPSEEK_MODEL", "old-chat-model")
    monkeypatch.delenv("RAG_PREPROCESS_DEEPSEEK_MODEL", raising=False)

    env_path = _save_settings(
        tmp_path,
        monkeypatch,
        {
            "DEEPSEEK_API_KEY": NEW_DEEPSEEK_KEY,
            "DEEPSEEK_API_BASE": NEW_DEEPSEEK_BASE,
            "DEEPSEEK_MODEL": NEW_DEEPSEEK_MODEL,
        },
    )

    persisted = env_path.read_text(encoding="utf-8")
    assert f"DEEPSEEK_API_KEY={NEW_DEEPSEEK_KEY}" in persisted
    assert f"DEEPSEEK_API_BASE={NEW_DEEPSEEK_BASE}" in persisted

    client = llm_client.create_deepseek_client()
    assert client.api_key == NEW_DEEPSEEK_KEY
    assert _base_url(client.base_url) == NEW_DEEPSEEK_BASE

    assert llm_client.deepseek_model() == NEW_DEEPSEEK_MODEL

    # 预处理(建库)路径:DeepSeekEnricher 必须使用新凭证与新地址
    enricher = DeepSeekEnricher(enabled=True)
    enricher_client = enricher._client_instance()
    assert enricher_client.api_key == NEW_DEEPSEEK_KEY
    assert _base_url(enricher_client.base_url) == NEW_DEEPSEEK_BASE
    assert enricher.model == NEW_DEEPSEEK_MODEL


def test_saved_runtime_settings_apply_to_next_embedding_model(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("SILICONFLOW_API_KEY", "old-siliconflow-key")
    monkeypatch.setenv("SILICONFLOW_API_BASE", "https://old.siliconflow.example/v1")
    monkeypatch.setenv("RAG_EMBEDDING_MODEL", "old-embedding-model")

    _save_settings(
        tmp_path,
        monkeypatch,
        {
            "SILICONFLOW_API_KEY": NEW_SILICONFLOW_KEY,
            "SILICONFLOW_API_BASE": NEW_SILICONFLOW_BASE,
            "RAG_EMBEDDING_MODEL": NEW_EMBEDDING_MODEL,
        },
    )

    embedding = retrieval_embedding.get_embedding_model()
    assert embedding.client.api_key == NEW_SILICONFLOW_KEY
    assert _base_url(embedding.client.base_url) == NEW_SILICONFLOW_BASE
    assert embedding.model == NEW_EMBEDDING_MODEL


def test_saved_preprocess_model_override_applies_to_enricher(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", NEW_DEEPSEEK_KEY)
    monkeypatch.setenv("DEEPSEEK_MODEL", "old-chat-model")
    monkeypatch.setenv("RAG_PREPROCESS_DEEPSEEK_MODEL", "old-preprocess-model")

    _save_settings(
        tmp_path,
        monkeypatch,
        {
            "DEEPSEEK_MODEL": NEW_DEEPSEEK_MODEL,
            "RAG_EMBEDDING_MODEL": NEW_EMBEDDING_MODEL,
        },
    )

    assert llm_client.deepseek_model() == NEW_DEEPSEEK_MODEL
    # 显式配置的预处理模型名优先,且不会被写死的导入期快照覆盖
    assert DeepSeekEnricher(enabled=True).model == "old-preprocess-model"

    # 未显式覆盖预处理模型名时,回退到新的默认聊天模型(按调用实时读取)
    monkeypatch.delenv("RAG_PREPROCESS_DEEPSEEK_MODEL", raising=False)
    assert DeepSeekEnricher(enabled=True).model == NEW_DEEPSEEK_MODEL
    assert DeepSeekEnricher(enabled=True, model="explicit-model").model == "explicit-model"


def test_backward_compatible_model_constant_still_importable() -> None:
    """``from llm import DEEPSEEK_MODEL`` 仍可用(导入期快照,仅作兼容导出)。

    这里只保证导出不会被删掉;真正的"请求必须用新模型"由
    ``tests/test_settings_apply_request_paths.py`` 覆盖。
    """
    from llm import DEEPSEEK_MODEL

    assert DEEPSEEK_MODEL == llm_client.deepseek_model()


def test_saved_settings_do_not_leak_into_process_environ(tmp_path, monkeypatch) -> None:
    original = os.environ.get("RAG_EMBEDDING_MODEL")

    _save_settings(tmp_path, monkeypatch, {"RAG_EMBEDDING_MODEL": NEW_EMBEDDING_MODEL})
    assert os.environ["RAG_EMBEDDING_MODEL"] == NEW_EMBEDDING_MODEL

    monkeypatch.undo()

    assert os.environ.get("RAG_EMBEDDING_MODEL") == original
    assert ("RAG_EMBEDDING_MODEL" in os.environ) is (original is not None)
