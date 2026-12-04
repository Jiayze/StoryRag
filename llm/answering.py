from __future__ import annotations

import json
import re
from collections.abc import Sequence
from threading import Event

from pydantic import ValidationError

from core import OperationCancelled, get_logger, raise_if_cancelled

from .client import deepseek_model, normalize_deepseek_model
from .schemas import ServiceResponse
from .validation import enforce_grounding

logger = get_logger(__name__)


def get_validated_response(
    client,
    api_messages,
    retries: int = 1,
    *,
    allow_open_ended: bool = False,
    model: str | None = None,
    evidence_texts: Sequence[str] | None = None,
    cancel_event: Event | None = None,
) -> ServiceResponse:
    active_model = normalize_deepseek_model(model or deepseek_model())
    evidence = evidence_texts if evidence_texts is not None else getattr(api_messages, "evidence_texts", ())
    for attempt in range(retries + 1):
        raise_if_cancelled(cancel_event)
        try:
            logger.info(f"DeepSeek answer generation started with model={active_model} (attempt {attempt + 1}/{retries + 1}).")
            response = client.chat.completions.create(
                model=active_model,
                messages=api_messages,
                temperature=0.1,
                response_format={"type": "json_object"},
            )
            raise_if_cancelled(cancel_event)
            raw_content = (response.choices[0].message.content or "").strip()
            clean_content = re.sub(r"^```json\s*|```$", "", raw_content, flags=re.IGNORECASE).strip()
            try:
                validated_data = ServiceResponse.model_validate_json(clean_content)
            except Exception:
                payload = json.loads(clean_content)
                validated_data = ServiceResponse.model_validate(_normalize_payload(payload))
            validated_data = enforce_grounding(
                validated_data,
                evidence,
                allow_open_ended=allow_open_ended,
            )
            if attempt < retries and validated_data.is_blocked and validated_data.reason == "模型提供的证据片段无法在检索上下文中直接校验。":
                # 引用校验失败也使用已有的有限重试；仍须通过同一逐字校验。
                api_messages = [*api_messages, {"role": "assistant", "content": raw_content},
                                {"role": "user", "content": (
                    "上一份回复的 evidence_quotes 未能在原文连续匹配。请核对原题和原文，重新返回合法 JSON；"
                    "每条引用必须复制连续原文，保留说话者插入语，分开的原句用多条引用，不要删词拼接。"
                )}]
                continue
            logger.info("DeepSeek answer generation completed.")

            raise_if_cancelled(cancel_event)
            return validated_data
        except OperationCancelled:
            raise
        except Exception as exc:
            raise_if_cancelled(cancel_event)
            logger.debug(f"Validation failed on attempt {attempt + 1}: {exc}")
            if attempt < retries and isinstance(exc, (json.JSONDecodeError, ValidationError)):
                # 保持原题与原文不变，已有的一次重试明确要求修正结构和引号转义。
                api_messages = [*api_messages, {"role": "user", "content": (
                    "上一份回复未通过 JSON 结构校验。请基于同一原题和原文重新返回完整、合法的 JSON；"
                    "字符串中的英文双引号必须转义。evidence_quotes 只复制连续原文，不删词或拼接句子。"
                )}]
            if attempt == retries:
                invalid_response = isinstance(exc, (json.JSONDecodeError, ValidationError))
                return ServiceResponse(
                    is_related=False,
                    answer="模型返回的回答格式无效。" if invalid_response else "知识库问答的模型请求失败。",
                    reason=f"{'回答结构校验失败' if invalid_response else '模型调用失败'}（{type(exc).__name__}）",
                    evidence_quotes=[],
                    premise_status="unsupported",
                    premise_correction="",
                    answer_mode="insufficient",
                    is_blocked=True,
                    raw_answer="",
                    raw_reason="",
                )


def _normalize_payload(payload: dict) -> dict:
    normalized = dict(payload or {})
    if "premise_correction" not in normalized or normalized.get("premise_correction") is None:
        normalized["premise_correction"] = ""
    if "evidence_quotes" in normalized and not isinstance(normalized.get("evidence_quotes"), list):
        value = normalized.get("evidence_quotes")
        if value is None:
            normalized["evidence_quotes"] = []
        else:
            normalized["evidence_quotes"] = [str(value)]
    return normalized
