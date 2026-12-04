"""离线证据指标测试：跨块覆盖、替代证据与冻结引用坐标。"""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest

from eval.runners import report_bge_late_diagnostics as report


def span(start, end, chapter="chapter"):
    return {"chapter_id": chapter, "start": start, "end": end}


def test_evidence_across_chunks_requires_union():
    groups = [[span(0, 10)]]
    chunks = {"left": span(0, 5), "right": span(5, 10), "other_chapter": span(0, 10, "other")}
    assert report.evidence_coverage(groups, chunks, ["left"]) == 0.5
    assert report.evidence_coverage(groups, chunks, ["right", "other_chapter"]) == 0.5
    assert report.evidence_coverage(groups, chunks, ["left", "right"]) == 1


def test_overlap_and_repeated_chunk_do_not_count_twice():
    groups = [[span(0, 10)]]
    chunks = {"left": span(0, 6), "overlap": span(3, 9)}
    assert report.evidence_coverage(groups, chunks, ["left", "left"]) == 0.6
    assert report.evidence_coverage(groups, chunks, ["left", "overlap"]) == 0.9


def test_group_requires_all_quotes_but_alternative_group_is_sufficient():
    groups = [[span(0, 10), span(20, 25)], [span(30, 35)]]
    chunks = {"one_quote": span(0, 10), "second_quote": span(20, 25), "alternative": span(30, 35)}
    assert report.evidence_coverage(groups, chunks, ["one_quote"]) == pytest.approx(2 / 3)
    assert report.evidence_coverage(groups, chunks, ["one_quote", "second_quote"]) == 1
    assert report.evidence_coverage(groups, chunks, ["alternative"]) == 1


def test_old_gold_hit_can_have_incomplete_quote(monkeypatch):
    annotation = {"question": "完整证据是什么？", "answerability": "answerable", "mapped_groups": [[span(0, 10)]]}
    monkeypatch.setattr(report, "load_evidence", lambda *_args: (
        {"q1": annotation}, {"old_gold": span(0, 5), "irrelevant": span(20, 25)}, {},
    ))
    monkeypatch.setattr(report, "read_json", lambda _path: {
        "questions": [{"id": "q1", "question": annotation["question"], "question_type": "detail"}],
    })
    data = {"corpus": "测试语料", "methods": {"independent_cls": {
        "metrics": {"corpus": {"H@10": 1.0}}, "questions": [{"id": "q1", "corpus": {
            "gold_rank": 1, "ranked_ids": ["old_gold", "irrelevant"], "top10": [],
        }}],
    }}}
    result = report.analyze_corpus(data, [])
    metrics = result["methods"]["independent_cls"]["evidence_metrics"]
    assert metrics["legacy_r10"] == 100
    assert metrics["full_evidence_r10"] == 0
    assert metrics["legacy_hit_but_incomplete_evidence10"] == 1


def test_valid_frozen_coordinate_disambiguates_repeated_quote():
    chapter = SimpleNamespace(chapter_id="chapter", char_start=100, text="证据。重复证据。")
    start = chapter.text.rfind("证据")
    evidence = {"quote": "证据", "char_start": 100 + start, "char_end": 102 + start}
    located = report.locate_quote(chapter, evidence)
    assert located["mapping"] == "verified_coordinate"
    assert (located["start"], located["end"]) == (start, start + 2)


def test_repeated_quote_without_valid_coordinate_is_rejected():
    chapter = SimpleNamespace(chapter_id="chapter", char_start=100, text="证据。重复证据。")
    with pytest.raises(ValueError, match="唯一定位"):
        report.locate_quote(chapter, {"quote": "证据", "char_start": 101, "char_end": 103})


def test_stale_per_corpus_results_are_rejected():
    rows = [{"id": "q1", "corpus_name": "测试语料", "corpus": {
        "ranked_ids": ["first", "second"], "gold_score": 0.75,
    }}, {"id": "q2", "corpus_name": "其他语料"}]
    summary = {"methods": {"independent_cls": {"questions": rows}}}
    current = {"corpus": "测试语料", "methods": {"independent_cls": {"questions": deepcopy(rows[:1])}}}
    report.validate_corpus_result(summary, current)
    stale = deepcopy(current)
    stale["methods"]["independent_cls"]["questions"][0]["corpus"]["gold_score"] = 0.65
    with pytest.raises(ValueError, match="等待完整评测结束"):
        report.validate_corpus_result(summary, stale)
    stale = deepcopy(current)
    stale["methods"]["late_mean_2048"] = {"questions": deepcopy(rows[:1])}
    with pytest.raises(ValueError, match="方法集合.*等待完整评测结束"):
        report.validate_corpus_result(summary, stale)


def test_corpus_scope_dictionary_cannot_replace_corpus_name():
    row = {"id": "q1", "corpus": {"gold_rank": 1, "ranked_ids": ["gold"]}}
    summary = {"methods": {"independent_cls": {"questions": [row]}}}
    empty = {"corpus": "测试语料", "methods": {"independent_cls": {"questions": []}}}
    with pytest.raises(ValueError, match="缺少独立 corpus_name"):
        report.validate_corpus_result(summary, empty)
    row["corpus_name"] = "其他语料"
    with pytest.raises(ValueError, match="分书题目为空"):
        report.validate_corpus_result(summary, empty)
