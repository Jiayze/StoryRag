from __future__ import annotations

import re
from collections.abc import Sequence

from .schemas import Citation, EvidenceClaim, ServiceResponse

UNVERIFIED_QUOTE = "模型提供的证据片段无法在检索上下文中直接校验。"
UNVERIFIED_CLAIM = "回答结论与指定的证据编号、原句或人物关系无法对应。"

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
    bind_claims: bool = False,
) -> ServiceResponse:
    validated_data.citations.clear()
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
                    UNVERIFIED_QUOTE,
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

    if validated_data.answer_mode != "insufficient":
        if any(_contradicts(quote, validated_data.answer) for quote in quotes):
            return mark_low_confidence(validated_data, UNVERIFIED_CLAIM)
        if validated_data.evidence_claims or bind_claims and not allow_open_ended:
            citations = _bind_claims(validated_data, evidence_texts)
            if not citations:
                return mark_low_confidence(validated_data, UNVERIFIED_CLAIM)
            validated_data.citations.extend(citations)
    return validated_data


def quote_span(quote: str, passage: str) -> tuple[int, int] | None:
    """Offsets are Unicode code points in the original passage, never normalized text."""
    needle = normalize_text(quote)
    if len(needle) >= 2 and needle[0] in {"'", '"'} and needle[-1] == needle[0]:
        needle = needle[1:-1]
    if not needle:
        return None
    start = normalize_text(passage).find(needle)
    if start == -1:
        return None
    positions = [i for i, char in enumerate(passage) if not char.isspace()]
    return positions[start], positions[start + len(needle) - 1] + 1


def _bind_claims(response: ServiceResponse, passages: Sequence[str]) -> list[Citation]:
    claims = list(response.evidence_claims)
    if not claims:
        # Compatible extractive answers are safe to bind only when every quote is unambiguous.
        for quote in response.evidence_quotes:
            indices = [i for i, passage in enumerate(passages, 1) if quote_span(quote, passage)]
            if len(indices) != 1 or normalize_text(response.answer) not in normalize_text(quote):
                return []
            claims.append(EvidenceClaim(claim=response.answer, quote=quote, evidence_id=f"E{indices[0]}"))
    if {normalize_text(item.quote) for item in claims} != {normalize_text(q) for q in response.evidence_quotes}:
        return []
    citations = []
    answer = normalize_text(response.answer)
    covered = [False] * len(answer)
    for item in claims:
        identifier = re.fullmatch(r"E([1-9]\d{0,5})", item.evidence_id.strip())
        if not identifier or (index := int(identifier[1])) > len(passages):
            return []
        claim = normalize_text(item.claim)
        pos = answer.find(claim)
        span = quote_span(item.quote, passages[index - 1])
        if not span or not claim or pos < 0 or _contradicts(item.quote, item.claim):
            return []
        covered[pos : pos + len(claim)] = [True] * len(claim)
        citations.append(Citation(claim=item.claim, evidence_id=f"E{index}", quote=item.quote, start=span[0], end=span[1]))
    if any(char.isalnum() and not covered[i] for i, char in enumerate(answer)):
        return []
    return citations


def _contradicts(quote: str, answer: str) -> bool:
    """Recognize a few explicit reversals. This is not a general entailment check."""
    text = normalize_text(quote)
    if text.startswith('"') and text.endswith('"'):
        text = text[1:-1]
    claim = normalize_text(answer)
    name = r"[\u3400-\u9fff]{2,4}"
    for pattern in (
        rf"({name})(把[^,。!?:;]{{1,16}}?(?:交给|递给|送给|借给|还给)了?)({name})",
        rf"({name})(比)({name})((?:更早|更晚|先|晚|早)[^,。!?:;]{{1,12}})",
    ):
        match = re.fullmatch(pattern + r"[。.!?]?", text)
        if match and match[1] != match[3]:
            reversed_text = match[3] + match[2] + match[1] + (match[4] if match.lastindex == 4 else "")
            if re.fullmatch(re.escape(reversed_text) + r"[。.!?]?", claim):
                return True
    spoken = re.fullmatch(rf'({name})(?:说|回答|喊道):?"([^"]+)"[。.!?]?', text)
    if spoken:
        speaker = re.match(rf'^({name})(?:说|回答|喊道):?"([^"]+)"', claim)
        if speaker and speaker[2] == spoken[2] and speaker[1] != spoken[1]:
            return True
    return False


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
