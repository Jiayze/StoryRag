"""出站请求的附加请求头:用户自定义 + opencode-go 会话标识。

openai SDK 的 ``default_headers`` 会合并进该客户端的每个请求,所以这里集中决定
"要附加哪些请求头",由各处客户端构造点共用,避免每个模块各写一遍。

背景:opencode-go(https://opencode.ai/docs/go/)要求客户端为每个会话带上稳定的
``x-opencode-session``,否则请求会被直接拒绝(400 MissingSessionID)。该值只需在
"一个会话"内稳定,因此这里按**进程**生成一次(uuid4),整次运行内所有请求复用 ——
既满足"每次运行一个独立标识",又能让路由/提示缓存获得亲和性。

覆盖顺序(后者优先):
    自动注入的 opencode 会话标识  <  ``RAG_EXTRA_HEADERS_JSON``  <  显式传入
即用户在设置里手写的同名请求头永远优先。
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Mapping
from urllib.parse import urlsplit

from .logger import get_logger
from .settings import get_settings

logger = get_logger(__name__)

#: 用户自定义请求头(JSON 对象,例如 {"x-opencode-session": "my-session"})
EXTRA_HEADERS_SETTING = "RAG_EXTRA_HEADERS_JSON"
#: 可选:固定本次运行的 opencode 会话标识(不设则每次运行自动生成)
OPENCODE_SESSION_SETTING = "RAG_OPENCODE_SESSION_ID"
OPENCODE_SESSION_HEADER = "x-opencode-session"
OPENCODE_HOST = "opencode.ai"
#: opencode 文档要求客户端用自有 User-Agent 表明身份(而不是 SDK 默认的 "OpenAI/Python x.y.z")
CLIENT_USER_AGENT = "storyrag/0.1.0"

_session_id: str | None = None


def opencode_session_id() -> str:
    """本次运行的 opencode 会话标识(进程内稳定,可被环境变量固定)。"""
    global _session_id
    if _session_id is None:
        configured = (get_settings().get(OPENCODE_SESSION_SETTING) or "").strip()
        _session_id = configured or uuid.uuid4().hex
    return _session_id


def reset_opencode_session_id() -> None:
    """仅供测试:清除缓存的会话标识,让下次调用重新生成。"""
    global _session_id
    _session_id = None


def is_opencode_base_url(base_url: str | None) -> bool:
    """判断接口地址是否指向 opencode(只给这类地址注入会话头)。"""
    host = (urlsplit(str(base_url or "")).hostname or "").lower()
    return host == OPENCODE_HOST or host.endswith(f".{OPENCODE_HOST}")


def parse_extra_headers_json(raw: str) -> dict[str, str]:
    """严格解析用户填写的自定义请求头(供设置页校验)。

    与 :func:`extra_headers_from_env` 的分工:
    - 这里把问题**抛出来**给用户看 —— 在设置页填错 JSON 时应该立刻知道;
    - 运行时那条路径继续"宽容",坏配置只记日志、绝不打断请求。
    """
    text = (raw or "").strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"不是合法的 JSON（第 {exc.lineno} 行第 {exc.colno} 列：{exc.msg}）") from exc
    if not isinstance(parsed, dict):
        raise ValueError('必须是一个 JSON 对象，例如 {"x-opencode-session": "my-session"}')
    headers: dict[str, str] = {}
    for key, value in parsed.items():
        name = str(key).strip()
        if not name:
            raise ValueError("请求头名字不能为空")
        if isinstance(value, (dict, list)):
            raise ValueError(f"请求头 {name} 的值必须是字符串")
        text_value = str(value).strip()
        if text_value:
            headers[name] = text_value
    return headers


def extra_headers_from_env() -> dict[str, str]:
    """解析用户自定义请求头;内容不合法时只记日志并忽略,绝不因此中断请求。"""
    raw = (get_settings().get(EXTRA_HEADERS_SETTING) or "").strip()
    if not raw:
        return {}
    try:
        return parse_extra_headers_json(raw)
    except ValueError as exc:
        logger.warning("%s is invalid (%s); custom request headers ignored.", EXTRA_HEADERS_SETTING, exc)
        return {}


def provider_headers(
    base_url: str | None,
    *,
    explicit: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """返回该接口地址应附加的请求头(可能为空字典)。"""
    headers: dict[str, str] = {}
    if is_opencode_base_url(base_url):
        # opencode 要求:稳定会话标识 + 自有 User-Agent(其余供应商保持原样,不发多余请求头)
        headers[OPENCODE_SESSION_HEADER] = opencode_session_id()
        headers["User-Agent"] = CLIENT_USER_AGENT
    headers.update(extra_headers_from_env())
    if explicit:
        for key, value in explicit.items():
            name = str(key).strip()
            if name:
                headers[name] = str(value)
    return headers
