"""轻量方案评测的原文覆盖、预算、配对与阶段统计边界。"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval" / "runners"))
import evaluate_lightweight_scheme as scheme


def test_budget_counts_expanded_text_and_stops_before_overflow():
    texts = {"a": "甲" * 30, "b": "乙" * 40, "c": "丙" * 50}
    assert scheme.budget_ids([["a", "b"], ["c"]], texts, 71) == (["a", "b"], 71)
    assert scheme.budget_ids([["a", "b"], ["c"]], texts, 70) == ([], 0)


def test_budget_counts_repeated_evidence_in_multiple_query_sections():
    texts = {"a": "甲" * 40, "b": "乙" * 30}
    assert scheme.budget_ids([["a"], ["a"], ["b"]], texts, 80) == (["a", "a"], 80)


def test_multi_query_context_coverage_uses_every_prompt_section():
    payload = {"ids": ["a", "b"], "documents": ["甲" * 20, "乙" * 20],
               "metadatas": [{"doc_id": "doc", "char_start": 0, "char_end": 20},
                             {"doc_id": "doc", "char_start": 20, "char_end": 40}]}
    result = scheme.context_measurements([["a"], ["a", "b"]], payload, [("doc", 10, 30)])
    assert result["expanded_coverage"] == 1
    assert result["budgets"]["8000"]["coverage"] <= result["expanded_coverage"]
    assert result["budgets"]["8000"]["chars"] == 61


def test_expansion_does_not_change_primary_rank_or_candidate_gold():
    metadata = {"chunk_id": "b", "expanded_prev_chunk_id": "a", "expanded_next_chunk_id": ""}
    result = SimpleNamespace(chunks=[SimpleNamespace(document=SimpleNamespace(metadata=metadata, page_content="乙" * 30))],
                             context_text="原文上下文")
    book = {"payload": {"ids": ["a", "b"], "documents": ["甲" * 30, "乙" * 30],
                        "metadatas": [{"doc_id": "doc", "char_start": 0, "char_end": 30},
                                      {"doc_id": "doc", "char_start": 30, "char_end": 60}]},
            "current_gold": ["a"], "current_spans": [("doc", 5, 15)]}
    record = scheme.score_result(result, {"merged_candidates": ["b"], "selected_top_k": ["b"]}, book)
    assert record["rank"] == 0
    assert not record["stage_gold_present"]["merged_candidates"]
    assert record["stage_coverage"]["selected_top_k"] == 0
    assert record["expanded_coverage"] == 1
    assert record["budgets"]["8000"]["coverage"] == 1


def test_precise_quote_mapping_ignores_punctuation_and_preserves_source_offsets():
    chapter = {"text": "前文。\n我梦见过一辆摩托车，哈利说。", "doc_id": "doc", "char_start": 100}
    doc, start, end = scheme.locate_quote(chapter, "我梦见过一辆摩托车")
    assert doc == "doc"
    assert chapter["text"][start - 100:end - 100] == "我梦见过一辆摩托车"
    with pytest.raises(ValueError, match="无法定位"):
        scheme.locate_quote(chapter, "原文没有的事实")


def _row(book, scores, valid=True):
    return {"book": book, "valid": valid,
            "records": {qid: {"rr": rr, "budgets": {"8000": {"coverage": rr}}} for qid, rr in scores.items()}}


def test_paired_macro_delta_uses_actual_means_not_bootstrap_sampling_noise():
    a = [_row("甲", {"1": 0, "2": 0, "3": 0}), _row("乙", {"4": 0})]
    b = [_row("甲", {"1": 1, "2": 0, "3": 0}), _row("乙", {"4": 1})]
    result = scheme.paired(a, b, "full8k")
    assert result["macro_delta"] == pytest.approx(2 / 3)
    assert result["improved"] == 2
    assert result["worsened"] == 0


def test_invalid_or_unpaired_results_cannot_select_a_configuration():
    with pytest.raises(ValueError, match="完整且有效"):
        scheme.paired([_row("甲", {"1": 1})], [_row("甲", {"1": 0}, False)], "rr")
    with pytest.raises(ValueError, match="题目不一致"):
        scheme.paired([_row("甲", {"1": 1})], [_row("甲", {"2": 1})], "rr")


def test_partial_experiment_cannot_make_chunk_decision(monkeypatch):
    monkeypatch.setattr(scheme, "read", lambda _: [])
    with pytest.raises(ValueError, match="全部完成"):
        scheme.decide_chunks()
