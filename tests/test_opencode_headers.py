"""opencode-go 兼容性回归测试:自定义请求头 + 自动会话标识。

背景:opencode-go 要求每个请求带稳定的 ``x-opencode-session``,否则 400 MissingSessionID。
SDK 的 ``default_headers`` 会合并进该客户端的每个请求,所以断言它可以完全离线进行。
"""

from __future__ import annotations

import pytest
from types import SimpleNamespace

from core import http_headers
from llm.client import create_deepseek_client
from preprocessing.enrichment import DeepSeekEnricher
from retrieval.embedding import CompatibleOpenAIEmbeddings

OPENCODE_BASE = "https://opencode.ai/zen/go/v1"
OPENCODE_SESSION = "x-opencode-session"


@pytest.fixture(autouse=True)
def _clean_header_env(monkeypatch):
    monkeypatch.delenv(http_headers.EXTRA_HEADERS_SETTING, raising=False)
    monkeypatch.delenv(http_headers.OPENCODE_SESSION_SETTING, raising=False)
    http_headers.reset_opencode_session_id()
    yield
    http_headers.reset_opencode_session_id()


def test_opencode_base_url_detection() -> None:
    assert http_headers.is_opencode_base_url(OPENCODE_BASE) is True
    assert http_headers.is_opencode_base_url("https://opencode.ai") is True
    assert http_headers.is_opencode_base_url("https://api.siliconflow.cn/v1") is False
    assert http_headers.is_opencode_base_url("https://notopencode.ai.evil.com/v1") is False
    assert http_headers.is_opencode_base_url("") is False
    assert http_headers.is_opencode_base_url(None) is False


def test_answer_client_carries_session_header_for_opencode(monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("DEEPSEEK_API_BASE", OPENCODE_BASE)

    client = create_deepseek_client()

    session = client.default_headers.get(OPENCODE_SESSION)
    assert isinstance(session, str) and session, "opencode 地址必须带上会话标识,否则会被 400 拒绝"


def test_session_header_is_stable_within_one_run(monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("DEEPSEEK_API_BASE", OPENCODE_BASE)

    # 应用会为每次操作新建客户端;它们必须复用同一个会话标识(否则失去路由/缓存亲和性)
    first = create_deepseek_client().default_headers.get(OPENCODE_SESSION)
    second = create_deepseek_client().default_headers.get(OPENCODE_SESSION)
    assert first == second


def test_session_header_can_be_pinned_by_env(monkeypatch) -> None:
    monkeypatch.setenv("RAG_OPENCODE_SESSION_ID", "pinned-session")

    assert http_headers.opencode_session_id() == "pinned-session"
    assert http_headers.provider_headers(OPENCODE_BASE)[OPENCODE_SESSION] == "pinned-session"


def test_no_session_header_for_non_opencode_endpoints(monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("DEEPSEEK_API_BASE", "https://api.deepseek.com")

    client = create_deepseek_client()

    assert OPENCODE_SESSION not in client.default_headers


def test_custom_headers_from_settings_are_sent(monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("DEEPSEEK_API_BASE", "https://api.deepseek.com")
    monkeypatch.setenv(
        http_headers.EXTRA_HEADERS_SETTING,
        '{"HTTP-Referer": "https://example.com", "X-Title": "StoryRAG"}',
    )

    headers = create_deepseek_client().default_headers

    assert headers.get("HTTP-Referer") == "https://example.com"
    assert headers.get("X-Title") == "StoryRAG"


def test_user_header_overrides_the_automatic_session_id(monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("DEEPSEEK_API_BASE", OPENCODE_BASE)
    monkeypatch.setenv(http_headers.EXTRA_HEADERS_SETTING, '{"x-opencode-session": "manual-session"}')

    assert create_deepseek_client().default_headers.get(OPENCODE_SESSION) == "manual-session"


def test_malformed_custom_headers_are_ignored_not_fatal(monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("DEEPSEEK_API_BASE", OPENCODE_BASE)

    for bad_value in ("{not json", '["a"]', "null"):
        monkeypatch.setenv(http_headers.EXTRA_HEADERS_SETTING, bad_value)
        headers = create_deepseek_client().default_headers
        assert headers.get(OPENCODE_SESSION), f"{bad_value} 不应破坏会话头注入"


def test_model_listing_client_gets_the_headers(monkeypatch) -> None:
    from llm import client as llm_client

    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("DEEPSEEK_API_BASE", OPENCODE_BASE)
    captured: dict = {}

    class _RecordingOpenAI:
        def __init__(self, **kwargs) -> None:
            captured.update(kwargs)
            self.models = SimpleNamespace(list=lambda: SimpleNamespace(data=[]))

    monkeypatch.setattr(llm_client, "OpenAI", _RecordingOpenAI)

    assert llm_client.list_compatible_models() == []
    assert captured["base_url"] == OPENCODE_BASE
    assert captured["default_headers"].get(OPENCODE_SESSION)


def test_enrichment_and_embedding_clients_get_the_headers(monkeypatch) -> None:
    """建库增强(报错的那条路径)与 embedding 客户端也必须带上请求头。"""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("DEEPSEEK_API_BASE", OPENCODE_BASE)

    enricher = DeepSeekEnricher(enabled=True)
    assert enricher._client_instance().default_headers.get(OPENCODE_SESSION)

    embedding = CompatibleOpenAIEmbeddings(
        model="BAAI/bge-m3",
        openai_api_key="test-key",
        openai_api_base=OPENCODE_BASE,
        chunk_size=8,
    )
    assert embedding.client.default_headers.get(OPENCODE_SESSION)


def test_headers_actually_reach_the_wire(monkeypatch) -> None:
    """真正发出去的请求必须带 x-opencode-session 与自有 User-Agent(离线 stub,不联网)。"""
    httpx = pytest.importorskip("httpx")
    from llm import client as llm_client

    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("DEEPSEEK_API_BASE", OPENCODE_BASE)
    sent: dict[str, str] = {}

    def _handler(request: "httpx.Request") -> "httpx.Response":
        sent.update({key.lower(): value for key, value in request.headers.items()})
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": "deepseek-v4-flash",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}
                ],
            },
        )

    real_openai = llm_client.OpenAI
    transport = httpx.MockTransport(_handler)

    def _factory(**kwargs):
        kwargs["http_client"] = httpx.Client(transport=transport)
        return real_openai(**kwargs)

    monkeypatch.setattr(llm_client, "OpenAI", _factory)

    client = llm_client.create_deepseek_client()
    client.chat.completions.create(model="deepseek-v4-flash", messages=[{"role": "user", "content": "hi"}])

    assert sent.get("x-opencode-session"), "请求头缺失会直接被 opencode 拒绝(400 MissingSessionID)"
    assert sent.get("user-agent") == http_headers.CLIENT_USER_AGENT


# --------------------------------------------------------------------------- #
# 设置页校验:填错 JSON 要当场告诉用户(运行时路径继续保持宽容)
# --------------------------------------------------------------------------- #


def test_parse_extra_headers_json_accepts_objects_and_drops_blank_values() -> None:
    assert http_headers.parse_extra_headers_json('{"X-A": "1", "X-B": "   "}') == {"X-A": "1"}
    assert http_headers.parse_extra_headers_json("") == {}
    assert http_headers.parse_extra_headers_json("   ") == {}
    assert http_headers.parse_extra_headers_json('{"X-Num": 3}') == {"X-Num": "3"}


@pytest.mark.parametrize(
    "raw",
    [
        "{",
        "[1, 2]",
        "just text",
        '{"X": {"nested": 1}}',
        '{"X": ["a"]}',
        '{"": "value"}',
    ],
)
def test_parse_extra_headers_json_rejects_bad_input(raw: str) -> None:
    """设置页需要能明确报错,而不是像运行时那样静默忽略。"""
    with pytest.raises(ValueError):
        http_headers.parse_extra_headers_json(raw)


def test_runtime_parser_stays_tolerant_of_bad_json(monkeypatch) -> None:
    """运行时绝不能因为一个坏配置就让所有请求失败。"""
    monkeypatch.setenv(http_headers.EXTRA_HEADERS_SETTING, "{not json")

    assert http_headers.extra_headers_from_env() == {}
    assert "x-opencode-session" in http_headers.provider_headers(OPENCODE_BASE)
