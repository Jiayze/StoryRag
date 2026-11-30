from __future__ import annotations

from functools import lru_cache

from openai import OpenAI

from core.http_headers import provider_headers


@lru_cache(maxsize=12)
def _pooled_openai(api_key: str, base_url: str, timeout: float, headers: tuple[tuple[str, str], ...]) -> OpenAI:
    return OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, default_headers=dict(headers))


def openai_client(api_key: str, base_url: str, timeout: float, *, constructor=OpenAI) -> OpenAI:
    headers = provider_headers(base_url)
    if constructor is not OpenAI:
        return constructor(api_key=api_key, base_url=base_url, timeout=timeout, default_headers=headers)
    items = tuple(sorted(headers.items()))
    client = _pooled_openai(api_key, base_url, timeout, items)
    if client.is_closed():
        _pooled_openai.cache_clear()
        client = _pooled_openai(api_key, base_url, timeout, items)
    return client
