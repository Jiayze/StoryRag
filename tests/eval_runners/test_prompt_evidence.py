from __future__ import annotations

import pytest

from eval.runners.compare_prompt_evidence import compare, complete
from retrieval.metadata import verified_expansion_bounds


def span(start, end, **fields):
    return dict(status="mapped", doc_id="d", chapter_id="c", char_start=start, char_end=end) | fields


GOLD = {"evidence_sets": [{"evidence": [dict(span(1, 5), quote="乙丙丁戊")]}]}


@pytest.mark.parametrize(
    "change", [{"doc_id": "other"}, {"chapter_id": "other"}, {"status": "proxy"}, {"char_start": 4}]
)
def test_identical_text_needs_the_annotated_volume_chapter_and_continuous_span(change):
    source = {"a": span(0, 3), "b": span(3, 6, **change)}
    assert not complete(GOLD, ["甲乙丙丁戊己"], [["a", "b"]], source)
    assert complete(GOLD, ["甲乙丙\n丁戊己"], [["a", "b"]], {**source, "b": span(3, 6)})
    assert not complete(GOLD, ["甲乙丙", "丁戊己"], [["a"], ["b"]], {**source, "b": span(3, 6)})


def test_replay_preserves_the_expanded_neighbors_when_joining_overlaps():
    chunks = {
        key: dict(span(start, start + len(text)), corpus_name="书", text=text, chunk_id=key)
        for key, start, text in [("p", 0, "甲乙"), ("a", 1, "乙丙丁"), ("b", 3, "丁戊己")]
    }
    route = {
        "context_groups": [["p", "a"], ["b"]],
        "body_blocks": ["甲乙丙丁", "丁戊己"],
        "ranking": [{"id": key, "distance": 0.1} for key in ("a", "b")],
    }
    records = {"q": {"valid": True, "routes": [route]}, "missing": {"valid": False}}
    metrics = compare(records, {"q": GOLD}, chunks, chunks)
    assert metrics["compared"] == 1 and metrics["missing"] == ["missing"]
    assert metrics["uncovered_before"] == ["q"] and metrics["uncovered_after"] == []
    assert metrics["after_blocks"] == 1 and metrics["after_characters"] == 6
    assert metrics["missing_routes"] == 0


@pytest.mark.parametrize(
    "change", [{"doc_id": "other"}, {"chapter_id": "other"}, {"is_synthetic_role_index": True}, {"char_start": 2}]
)
def test_expanded_bounds_require_shared_coordinates_and_exact_text(change):
    a, b = [dict(span(i, i + 2), corpus_name="书") for i in (0, 1)]
    assert verified_expansion_bounds("甲乙丙", [(a, "甲乙"), (b, "乙丙")]) == {
        "expanded_char_start": 0,
        "expanded_char_end": 3,
    }
    assert not verified_expansion_bounds("甲乙丙", [(a, "甲乙"), (b | change, "乙丙")])
    assert not verified_expansion_bounds("甲乙丙", [(a, "甲乙"), (b, "壬丙")])
