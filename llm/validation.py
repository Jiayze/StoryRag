from __future__ import annotations

import re
from collections.abc import Sequence

from .schemas import ServiceResponse

FALSE_SIGNAL_PATTERNS = (
    "根据全书",
    "全书内容",
    "常识",
    "先验",
    "我知道",
    "我推测",
    "结合原著",
    "从原著可知",
)
VALID_PREMISE_STATUS = {"supported", "partially_supported", "unsupported", "contradicted"}
VALID_ANSWER_MODE = {"direct", "corrected", "partial", "insufficient"}
PUNCTUATION_TRANSLATION = str.maketrans({
    "，": ",", "；": ";", "：": ":", "？": "?", "！": "!", "（": "(", "）": ")",
    "“": '"', "”": '"', "「": '"', "」": '"', "‘": "'", "’": "'",
})


def enforce_grounding(
    validated_data: ServiceResponse,
    evidence_texts: Sequence[str],
    *,
    allow_open_ended: bool = False,
) -> ServiceResponse:
    evidence = tuple(normalize_text(text) for text in evidence_texts if text.strip())
    if not any(evidence):
        return mark_low_confidence(validated_data, "检索上下文为空，无法提供可校验的证据。")

    validated_data.premise_status = _normalize_choice(
        validated_data.premise_status,
        VALID_PREMISE_STATUS,
        "supported",
    )
    validated_data.answer_mode = _normalize_choice(
        validated_data.answer_mode,
        VALID_ANSWER_MODE,
        "direct",
    )

    # 原文中的直接引语可能包含“我知道”；只排除能在上下文逐字找到的引语。
    signal_text = normalize_text(f"{validated_data.answer}\n{validated_data.reason}")
    for match in re.finditer(r'''(["'])(.+?)\1''', signal_text):
        if any(match.group(2) in passage for passage in evidence):
            signal_text = signal_text.replace(match.group(0), "")
    if any(signal in signal_text for signal in FALSE_SIGNAL_PATTERNS):
        return mark_low_confidence(
            validated_data,
            "回答包含外部常识或先验推断信号，未严格受检索片段约束。",
        )

    quotes = [
        quote.strip()
        for quote in getattr(validated_data, "evidence_quotes", [])
        if quote and quote.strip()
    ]
    if validated_data.answer_mode in {"direct", "corrected", "partial"}:
        if not quotes:
            if not allow_open_ended:
                return mark_low_confidence(
                    validated_data,
                    "模型未提供可在检索片段中直接校验的原文证据。",
                )
            validated_data.reason = _append_guardrail_note(
                validated_data.reason,
                "开放式问题：未提供逐字引用，已按低强度校验放行。",
            )
        elif not all(_quote_supported(quote, evidence) for quote in quotes):
            if not allow_open_ended:
                return mark_low_confidence(
                    validated_data,
                    "模型提供的证据片段无法在检索上下文中直接校验。",
                )
            validated_data.reason = _append_guardrail_note(
                validated_data.reason,
                "开放式问题：引用未能逐字匹配，已按综合分析问题放宽校验。",
            )

    if (
        validated_data.premise_status in {"unsupported", "contradicted"}
        and not validated_data.premise_correction.strip()
    ):
        return mark_low_confidence(
            validated_data,
            "模型识别出前提有误，但没有给出基于证据的纠正说明。",
        )

    return validated_data


def mark_low_confidence(validated_data: ServiceResponse, reason: str) -> ServiceResponse:
    validated_data.is_blocked = True
    validated_data.raw_answer = validated_data.answer
    validated_data.raw_reason = validated_data.reason
    validated_data.answer = (
        "【低可信度 / 需核对证据】\n"
        f"{validated_data.raw_answer or '无'}"
    )
    validated_data.reason = reason
    return validated_data


def quotes_supported_by_context(quotes: Sequence[str], context_text: str) -> bool:
    normalized_context = normalize_text(context_text)
    if not normalized_context:
        return False

    return all(_quote_supported(quote, (normalized_context,)) for quote in quotes)


def _quote_supported(quote: str, evidence: Sequence[str]) -> bool:
    normalized = normalize_text(quote)
    if len(normalized) >= 2 and normalized[0] in {'"', "'"} and normalized[0] == normalized[-1]:
        normalized = normalized[1:-1]
    return bool(normalized) and any(normalized in passage for passage in evidence)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", "", text.translate(PUNCTUATION_TRANSLATION))


def _normalize_choice(value: str, allowed: set[str], default: str) -> str:
    cleaned = str(value or "").strip().lower()
    return cleaned if cleaned in allowed else default


def _append_guardrail_note(reason: str, note: str) -> str:
    reason = str(reason or "").strip()
    if not reason:
        return note
    if note in reason:
        return reason
    return f"{reason}\n\nGuardrail note: {note}"
