from __future__ import annotations

import os

from openai import OpenAI

from env_loader import load_project_env

from core.http_headers import provider_headers


load_project_env()

DEFAULT_DEEPSEEK_API_BASE = "https://api.deepseek.com"


def _normalize_model_name(raw: str | None) -> str:
    name = (raw or "deepseek-v4-pro").strip()
    aliases = {
        "dsv4pro": "deepseek-v4-pro",
        "ds-v4-pro": "deepseek-v4-pro",
        "deepseek-v4pro": "deepseek-v4-pro",
        "dsv4flash": "deepseek-v4-flash",
        "ds-v4-flash": "deepseek-v4-flash",
        "deepseek-v4flash": "deepseek-v4-flash",
    }
    return aliases.get(name.lower(), name)


def deepseek_api_key() -> str:
    """实时读取 DeepSeek API Key:运行时改设置后,下一个请求即生效。"""
    return (os.getenv("DEEPSEEK_API_KEY") or "").strip()


def deepseek_api_base() -> str:
    """实时读取 DeepSeek API Base;为空时回退到默认地址(永不返回空串)。"""
    return (os.getenv("DEEPSEEK_API_BASE") or DEFAULT_DEEPSEEK_API_BASE).strip() or DEFAULT_DEEPSEEK_API_BASE


def deepseek_model() -> str:
    """实时读取默认聊天模型名,并保持既有的别名归一化行为。"""
    return _normalize_model_name(os.getenv("DEEPSEEK_MODEL"))


# 向后兼容:llm/__init__.py 仍导出该常量,但库内调用点一律改用 deepseek_model()。
DEEPSEEK_MODEL = deepseek_model()


def deepseek_request_timeout() -> float:
    raw = os.getenv("DEEPSEEK_REQUEST_TIMEOUT_SECONDS", "45").strip()
    try:
        value = float(raw)
    except Exception:
        value = 45.0
    return max(5.0, value)


def normalize_deepseek_model(raw: str | None) -> str:
    return _normalize_model_name(raw)


def create_deepseek_client() -> OpenAI:
    api_key = deepseek_api_key()
    if not api_key:
        raise RuntimeError("Missing DEEPSEEK_API_KEY, cannot call the answer model.")
    base_url = deepseek_api_base()
    return OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=deepseek_request_timeout(),
        default_headers=provider_headers(base_url),
    )


def list_compatible_models(
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    timeout: float | None = None,
) -> list[str]:
    active_key = (api_key or deepseek_api_key()).strip()
    if not active_key:
        raise RuntimeError("Missing DEEPSEEK_API_KEY, cannot list models.")
    active_base_url = (base_url or deepseek_api_base()).strip()
    client = OpenAI(
        api_key=active_key,
        base_url=active_base_url,
        timeout=timeout if timeout is not None else deepseek_request_timeout(),
        default_headers=provider_headers(active_base_url),
    )
    response = client.models.list()
    model_ids = []
    for model in getattr(response, "data", []) or []:
        model_id = str(getattr(model, "id", "") or "").strip()
        if model_id:
            model_ids.append(model_id)
    return sorted(set(model_ids), key=str.lower)


def ensure_embedding_key() -> None:
    if not (os.getenv("SILICONFLOW_API_KEY") or "").strip():
        raise RuntimeError("Missing SILICONFLOW_API_KEY, cannot build the embedding index.")
