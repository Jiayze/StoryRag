from __future__ import annotations

from llm.schemas import ServiceResponse
from llm.validation import enforce_grounding, mark_low_confidence, quotes_supported_by_context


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


def test_unsupported_quote_with_prior_signal_remains_blocked():
    response = _grounded("他说“我知道你去过英国。”", '他说：“我知道你会的。”', ['“我知道你会的。”'])
    assert response.is_blocked
