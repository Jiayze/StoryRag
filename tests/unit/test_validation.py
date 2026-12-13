from __future__ import annotations

from types import SimpleNamespace

import pytest

from llm.answering import get_validated_response
from llm.schemas import EvidenceClaim, ServiceResponse
from llm.validation import enforce_grounding, mark_low_confidence, quote_span, quotes_supported_by_context


def test_mark_low_confidence_keeps_answer_without_redundant_labels() -> None:
    response = ServiceResponse(
        is_related=True,
        answer="八奈见是文中的角色。",
        reason="原始理由",
        evidence_quotes=[],
    )

    downgraded = mark_low_confidence(response, "证据无法逐字校验。")

    assert downgraded.is_blocked is True
    assert downgraded.answer == "【低可信度 / 需核对证据】\n八奈见是文中的角色。"
    assert downgraded.reason == "证据无法逐字校验。"
    assert downgraded.raw_answer == "八奈见是文中的角色。"
    assert "模型原始回答" not in downgraded.answer
    assert "系统没有把下面内容当作可靠结论" not in downgraded.answer
    assert "证据无法逐字校验。" not in downgraded.answer


def test_quote_accepts_equivalent_punctuation_and_outer_quote_marks():
    assert quotes_supported_by_context(["“好了，四十五。就这么定了。”"], "好了,四十五。就这么定了。")
    assert quotes_supported_by_context(["“你是康沃尔郡人？”"], '“你是康沃尔郡人?”')


def test_quote_rejects_deleted_words_changed_names_and_stitched_spans():
    assert not quotes_supported_by_context(["哈利骑上扫帚。"], "哈利没有骑上扫帚。")
    assert not quotes_supported_by_context(["纳威·隆巴顿"], "纳威-隆巴顿")
    assert not quotes_supported_by_context(["第一项罗恩下赢了棋"], "第一项罗恩脸红了。随后他下赢了棋")
    assert not quotes_supported_by_context(["她说：我想活过来。"], "她说：我想真正地活过来。")


def _grounded(answer, context, quotes):
    response = ServiceResponse(is_related=True, answer=answer, reason="检索证据支持。", evidence_quotes=quotes)
    return enforce_grounding(response, [context])


def test_quote_cannot_join_distinct_evidence_passages() -> None:
    response = ServiceResponse(is_related=True, answer="找到钥匙。", reason="证据支持。", evidence_quotes=["找到了钥匙。"])
    assert enforce_grounding(response, ["找到了", "钥匙。"]).is_blocked


def test_neutral_novel_wording_with_valid_quote_is_accepted() -> None:
    response = _grounded("在原著中，他显然已经找到了钥匙。", "他找到了钥匙。", ["他找到了钥匙。"])
    assert not response.is_blocked


def test_prior_signal_in_verified_direct_speech_is_not_model_prior():
    response = _grounded("南西先生说“我知道你会的，格迪昂。”", '“我知道你会的,格迪昂。”南西先生说。',
                         ['“我知道你会的，格迪昂。”南西先生说。'])
    assert not response.is_blocked


def test_prior_claim_outside_quote_remains_blocked():
    response = _grounded("南西说“我知道你会的。”另外我知道他去了英国。", '南西说：“我知道你会的。”',
                         ['“我知道你会的。”'])
    assert response.is_blocked


def _claim(answer, quote, identifier="E1", claim=None):
    return ServiceResponse(
        is_related=True, answer=answer, reason="原文", evidence_quotes=[quote],
        evidence_claims=[EvidenceClaim(claim=claim or answer, quote=quote, evidence_id=identifier)],
    )


def test_explicit_binding_handles_identical_lines_and_unicode_offsets():
    quote = "你回来了吗？"
    passage = "🔑 她问：“你回\n来了吗?”"
    answer = _claim("她问对方是否回来。", quote, "E2")
    result = enforce_grounding(answer, [quote, passage], bind_claims=True)
    assert not result.is_blocked
    item, = result.citations
    assert item.evidence_id == "E2"
    assert passage[item.start:item.end] == "你回\n来了吗?"
    assert quote_span("“你回来了吗？”", passage) == (item.start, item.end)
    assert quote_span("你回吗", passage) is None


@pytest.mark.parametrize("identifier", ["E2", "E9", "E0", "first", "E-1"])
def test_correct_quote_only_in_another_passage_is_not_bound(identifier):
    answer = _claim("他离开了。", "他离开了。", identifier)
    result = enforce_grounding(answer, ["他离开了。", "他们还在。"], bind_claims=True)
    assert result.is_blocked and not result.citations


@pytest.mark.parametrize(("quote", "claim"), [
    ("林岚把钥匙交给了周明。", "周明把钥匙交给了林岚。"),
    ("林岚说：“回家吧。”", "小岚说：“回家吧。”"),
    ("林岚比周明先到达。", "周明比林岚先到达。"),
])
def test_grounding_binds_quotes_without_inferring_roles_or_event_order(quote, claim):
    passage = "原文：" + quote
    assert not _grounded(claim, passage, [quote]).is_blocked
    result = enforce_grounding(_claim(claim, quote), [passage], bind_claims=True)
    assert not result.is_blocked
    citation, = result.citations
    assert citation.claim == claim
    assert passage[citation.start:citation.end] == quote


def test_uncovered_extra_fact_and_ambiguous_unlabelled_citation_are_rejected():
    text = "周明离开了。"
    answer = _claim(text + "他去了英国。", text, claim=text)
    assert enforce_grounding(answer, [text], bind_claims=True).is_blocked
    legacy = ServiceResponse(is_related=True, answer=text, reason="原文", evidence_quotes=[text])
    assert enforce_grounding(legacy, [text, text], bind_claims=True).is_blocked


def test_unsupported_quote_with_prior_signal_remains_blocked():
    response = _grounded("他说“我知道你去过英国。”", '他说：“我知道你会的。”', ['“我知道你会的。”'])
    assert response.is_blocked


def test_interactive_abstention_cannot_smuggle_an_unverified_answer():
    content = ServiceResponse(is_related=True, answer="未经核验的断言", reason="未经核验的理由",
                              answer_mode="insufficient", evidence_quotes=["未经核验的引文"]).model_dump_json()
    reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: reply)))
    result = get_validated_response(client, [], evidence_texts=["书中的正文。"], raise_on_error=True)
    assert result.answer_mode == "insufficient" and result.is_blocked
    assert "没有足够证据" in result.answer and "未经核验" not in result.model_dump_json()
