"""上下文组装的真实失效边界；仅使用人工原文和字符坐标。"""

from __future__ import annotations

import copy

import pytest

from eval.runners import evaluate_public_story_contexts as contexts


def chunk(story, start, end, chunk_id="core", story_id="story"):
    return {"id": chunk_id, "story_id": story_id, "text": story[start:end],
            "char_start": start, "char_end": end}


def assert_source_segments(result, story):
    """正文收费只算段中原文，同时所有段必须可按来源坐标复核。"""
    assert result["actual_body_chars"] == sum(len(segment["text"]) for segment in result["segments"])
    assert result["actual_body_chars"] <= result["budget"]
    for segment in result["segments"]:
        assert 0 <= segment["char_start"] < segment["char_end"] <= len(story)
        assert segment["text"] == story[segment["char_start"]:segment["char_end"]]


def test_coordinate_overlap_is_charged_once_but_baseline_keeps_original_duplicates():
    story = "abcdefghijklmnopqrst"
    ranked = [chunk(story, 0, 12, "first"), chunk(story, 8, 20, "second")]

    baseline = contexts.assemble_context(ranked, story, "baseline", 100)
    dedup = contexts.assemble_context(ranked, story, "dedup", 100)

    assert baseline["actual_body_chars"] == 24
    assert dedup["actual_body_chars"] == 20
    assert dedup["segments"][0]["text"] == story
    assert set(dedup["segments"][0]["member_ids"]) == {"first", "second"}
    assert_source_segments(baseline, story)
    assert_source_segments(dedup, story)


def test_nested_coordinates_preserve_both_parent_ids_without_extra_body_cost():
    story = "abcdefghijklmnopqrst"
    ranked = [chunk(story, 0, 20, "outer"), chunk(story, 3, 8, "inner")]

    result = contexts.assemble_context(ranked, story, "dedup", 20)

    assert result["actual_body_chars"] == 20
    assert set(result["selected_core_ids"]) == {"outer", "inner"}
    assert set(result["segments"][0]["member_ids"]) == {"outer", "inner"}


def test_identical_text_at_different_positions_is_not_deduplicated_by_text():
    story = "同句。其它。同句。"
    ranked = [chunk(story, 0, 3, "first-location"), chunk(story, 6, 9, "second-location")]

    result = contexts.assemble_context(ranked, story, "dedup", 20)

    assert result["actual_body_chars"] == 6
    assert {(segment["char_start"], segment["char_end"]) for segment in result["segments"]} == {(0, 3), (6, 9)}
    assert len(result["selected_core_ids"]) == 2


def test_mixed_story_candidates_are_rejected_before_assembly():
    story = "人工故事正文"
    ranked = [chunk(story, 0, 3, "first"), chunk(story, 3, 6, "foreign", "other-story")]

    with pytest.raises(ValueError):
        contexts.assemble_context(ranked, story, "dedup", 20)


@pytest.mark.parametrize("changes", [{"char_start": -1}, {"text": "伪造原文"}])
def test_invalid_source_coordinates_or_changed_text_are_rejected(changes):
    story = "人工故事正文"
    core = chunk(story, 0, 3)
    core.update(changes)

    with pytest.raises(ValueError):
        contexts.assemble_context([core], story, "window200", 1000)


def test_window_expands_only_first_three_ranked_anchors():
    story = "正文" * 2000
    ranked = [chunk(story, start, start + 20, f"anchor-{index}")
              for index, start in enumerate((400, 1200, 2000, 2800))]

    result = contexts.assemble_context(ranked, story, "window200", 4000)

    ranges = {(segment["char_start"], segment["char_end"]) for segment in result["segments"]}
    assert ranges == {(200, 620), (1000, 1420), (1800, 2220), (2800, 2820)}
    assert_source_segments(result, story)


def test_window_extensions_clip_at_story_boundaries():
    story = "正文" * 500
    ranked = [chunk(story, 0, 20, "start"), chunk(story, 980, 1000, "end")]

    result = contexts.assemble_context(ranked, story, "window200", 1000)

    assert {(segment["char_start"], segment["char_end"]) for segment in result["segments"]} == {(0, 220), (780, 1000)}
    assert_source_segments(result, story)


def test_neighbor_expansion_uses_source_order_and_only_first_three_anchors():
    story = "正文" * 750
    all_chunks = [chunk(story, start, start + 100, f"source-{start // 100}") for start in range(0, 1500, 100)]
    ranked = [all_chunks[index] for index in (1, 5, 9, 13)]

    result = contexts.assemble_context(ranked, story, "neighbors", 1500, all_chunks)

    assert {(segment["char_start"], segment["char_end"]) for segment in result["segments"]} == {
        (0, 300), (400, 700), (800, 1100), (1300, 1400),
    }
    assert_source_segments(result, story)


def test_extension_bundle_that_does_not_fit_falls_back_to_its_core():
    story = "正文" * 500
    core = chunk(story, 400, 500)

    result = contexts.assemble_context([core], story, "window200", 150)

    assert result["selected_core_ids"] == ["core"]
    assert result["actual_body_chars"] == 100
    assert [(s["char_start"], s["char_end"]) for s in result["segments"]] == [(400, 500)]


def test_oversized_core_is_skipped_so_later_smaller_candidates_can_fill_budget():
    story = "正文" * 1000
    ranked = [chunk(story, 0, 800, "too-large"), chunk(story, 900, 1000, "fits-first"),
              chunk(story, 1200, 1500, "fits-second")]

    result = contexts.assemble_context(ranked, story, "dedup", 400)

    assert result["selected_core_ids"] == ["fits-first", "fits-second"]
    assert result["actual_body_chars"] == 400
    assert_source_segments(result, story)


def test_overlap_savings_allow_later_core_at_exact_budget():
    story = "正文" * 100
    ranked = [chunk(story, 0, 100, "first"), chunk(story, 80, 180, "second")]

    result = contexts.assemble_context(ranked, story, "dedup", 180)

    assert result["selected_core_ids"] == ["first", "second"]
    assert result["actual_body_chars"] == 180
    assert_source_segments(result, story)


def test_sufficient_candidates_fill_body_budget_beyond_top10():
    story = "正文" * 4500
    ranked = [chunk(story, start, start + 400, f"core-{index:02d}")
              for index, start in enumerate(range(0, 8000, 400))]

    result = contexts.assemble_context(ranked, story, "dedup", 8000)

    assert len(result["selected_core_ids"]) == 20
    assert result["actual_body_chars"] == 8000
    assert_source_segments(result, story)


def test_gold_metadata_cannot_change_selection_or_enter_rendered_context():
    story = "人工正文" * 100
    ranked = [chunk(story, 0, 50, "first"), chunk(story, 100, 150, "second")]
    initial = contexts.assemble_context(ranked, story, "dedup", 100)
    changed = copy.deepcopy(ranked)
    for row in changed:
        row.update(gold_answer="秘密评分答案", gold_evidence="秘密评分证据",
                   gold_evidence_sets=[[{"char_start": 300, "char_end": 400}]])

    actual = contexts.assemble_context(changed, story, "dedup", 100)

    assert actual == initial
    assert "秘密评分" not in actual["context_text"]


def test_reconstruct_stories_checks_exact_overlap_and_keeps_stories_separate():
    first, second = "abcdefghijklmnopqrst", "另一个完整故事"
    rows = [chunk(first, 0, 12, "first-a", "first"), chunk(first, 8, 20, "first-b", "first"),
            chunk(second, 0, len(second), "second-a", "second")]

    assert contexts.reconstruct_stories(rows) == {"first": first, "second": second}


@pytest.mark.parametrize("defect", ["gap", "conflicting_overlap"])
def test_reconstruction_refuses_gaps_or_conflicting_overlaps(defect):
    story = "abcdefghijklmnopqrst"
    rows = [chunk(story, 0, 8, "first"), chunk(story, 10 if defect == "gap" else 6, 20, "second")]
    if defect == "conflicting_overlap":
        rows[1]["text"] = "错误" + rows[1]["text"][2:]

    with pytest.raises(ValueError):
        contexts.reconstruct_stories(rows)


def test_evidence_scoring_uses_merged_coordinates_and_alternative_gold_groups():
    story = "正文" * 100
    ranked = [chunk(story, 0, 60, "first"), chunk(story, 40, 100, "second")]
    result = contexts.assemble_context(ranked, story, "dedup", 100)
    question = {"story_id": "story", "gold_evidence_sets": [[{"char_start": 0, "char_end": 100}],
                                                              [{"char_start": 150, "char_end": 180}]]}

    assert contexts.evaluate_context(question, result) == {"coverage": 1.0, "any": True, "full": True}


def test_partial_results_cannot_freeze_candidate():
    with pytest.raises(ValueError):
        contexts.select_candidate({}, complete=False)


def test_rendered_citation_segments_must_match_source_coordinates():
    story = "人工故事中的连续证据。"
    result = contexts.assemble_context([chunk(story, 0, 6)], story, "dedup", 100)
    row = {"story_id": "story", "segments": result["segments"], "actual_body_chars": result["actual_body_chars"]}

    assert contexts.render_context(row, {"story": story}) == result["context_text"]
    row["segments"][0]["char_end"] = len(story) + 1
    with pytest.raises(ValueError):
        contexts.render_context(row, {"story": story})


@pytest.mark.parametrize("defect", ["missing_question", "identity_mismatch", "incomplete_scores"])
def test_all_three_routes_require_same_complete_991_questions(defect):
    queries = [{"id": f"q-{index:04d}", "story_id": f"story-{index % 200:03d}", "length_bucket": "small"}
               for index in range(991)]
    rows = [dict(query, config=config, complete=True) for config in contexts.CONFIGS for query in queries]
    contexts.validate_complete_rows(rows, queries)
    if defect == "missing_question":
        rows.pop()
    elif defect == "identity_mismatch":
        rows[-1]["story_id"] = "other-story"
    else:
        rows[-1]["complete"] = False

    with pytest.raises(ValueError):
        contexts.validate_complete_rows(rows, queries)


def test_candidate_is_selected_on_8k_and_ties_prefer_simpler_context_mode():
    summaries = [{"config": config, "mode": mode, "budget": 8000,
                  "coverage": {"macro": 0.8}, "full": {"macro": 0.7}}
                 for config in contexts.CONFIGS for mode in contexts.MODES]
    summaries.append({"config": "raw1200", "mode": "neighbors", "budget": 16000,
                      "coverage": {"macro": 1.0}, "full": {"macro": 1.0}})

    selected = contexts.select_candidate(summaries)

    assert (selected["config"], selected["mode"], selected["budget"]) == ("raw800", "baseline", 8000)


def test_paired_statistics_use_context_weights_and_family_interval_is_wider():
    base = [{"id": qid, "story_id": story, "length_bucket": "small", "metrics": {"coverage": value}}
            for qid, story, value in (("a1", "a", 0.0), ("a2", "a", 0.0), ("b1", "b", 1.0))]
    variant = [dict(row, metrics={"coverage": 1.0}) for row in base]

    comparison = contexts.paired_comparison(base, variant, family_comparisons=11)

    assert comparison["questions"] == 3
    assert comparison["contexts"] == 2
    assert comparison["micro_delta"] == pytest.approx(2 / 3)
    assert comparison["macro_delta"] == pytest.approx(1 / 2)
    assert comparison["macro_ci_family95"][0] <= comparison["macro_ci95"][0]
    assert comparison["macro_ci_family95"][1] >= comparison["macro_ci95"][1]
    variant.pop()
    with pytest.raises(ValueError):
        contexts.paired_comparison(base, variant, family_comparisons=11)
