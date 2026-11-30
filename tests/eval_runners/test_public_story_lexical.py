"""公开长故事词法诊断的边界测试：仅人工文本，不读取正式语料或模型。"""

from __future__ import annotations

import pytest

from eval.runners import evaluate_public_story_lexical as lexical


def chunk(cid, start, end, text=None):
    return {"id": cid, "char_start": start, "char_end": end, "text": "字" * (end - start) if text is None else text}


def question(*groups):
    return {"gold_evidence_sets": [[{"char_start": start, "char_end": end} for start, end in group]
                                    for group in groups]}


@pytest.mark.parametrize("text", ["", " ", " \n\t" * 100, "甲" * 1000, "句子。\n带引号‘原样’！  " * 60])
@pytest.mark.parametrize("overlap", [0, 4, 120])
def test_chunks_cover_every_original_character_without_normalizing(text, overlap):
    pieces = lexical.chunks_for(text, 180, overlap)
    if not text:
        assert pieces == []
        return
    assert pieces[0]["char_start"] == 0
    assert pieces[-1]["char_end"] == len(text)
    assert [piece["id"] for piece in pieces] == [f"c{index:04d}" for index in range(1, len(pieces) + 1)]
    covered = set()
    for index, piece in enumerate(pieces):
        start, end = piece["char_start"], piece["char_end"]
        assert piece["text"] == text[start:end]
        assert 0 < end - start <= 180
        covered.update(range(start, end))
        if index:
            assert start == pieces[index - 1]["char_end"] - overlap
            assert start > pieces[index - 1]["char_start"]
    assert covered == set(range(len(text)))


def test_chunk_boundary_uses_last_suitable_sentence_end_and_fixed_window_fallback():
    text = "甲" * 70 + "。" + "乙" * 28 + "。" + "丙" * 150
    pieces = lexical.chunks_for(text, 120, 20)
    assert pieces[0]["char_end"] == 100
    assert pieces[1]["char_start"] == 80
    assert pieces[1]["char_end"] == 200
    assert lexical.chunks_for("甲。" + "乙" * 200, 120, 20)[0]["char_end"] == 120


@pytest.mark.parametrize("size,overlap", [(0, 0), (120, 120), (100, 120), (200, -1), (200.5, 120)])
def test_non_progressing_or_invalid_windows_are_rejected(size, overlap):
    with pytest.raises(ValueError, match="overlap"):
        lexical.chunks_for("正文", size, overlap)


def test_light_representation_adds_original_neighbors_but_keeps_core_unchanged():
    text = "前" * 350 + "核心" * 250 + "后" * 350
    core = chunk("c0001", 350, 850, text[350:850])
    before = dict(core)
    assert lexical.light_text(core, text) == text[150:1050]
    assert core == before
    assert lexical.light_text(chunk("first", 0, 300, text[:300]), text) == text[:500]
    assert lexical.light_text(chunk("last", 900, 1200, text[900:]), text) == text[700:]


def test_light_representation_rejects_mismatched_source_coordinates():
    with pytest.raises(ValueError, match="原文"):
        lexical.light_text(chunk("wrong", 0, 3, "改写文"), "原始文")


def test_evidence_coverage_unions_overlapping_returned_chunks():
    gold = question([(10, 30)])
    result = lexical.evidence_measure(gold, [chunk("a", 5, 20), chunk("b", 15, 25), chunk("b", 15, 25)])
    assert result == {"coverage": 0.75, "any": True, "full": False}
    assert lexical.evidence_measure(gold, [chunk("a", 5, 20), chunk("b", 15, 35)]) == {
        "coverage": 1.0, "any": True, "full": True}


def test_evidence_alternative_positions_are_not_joint_requirements():
    gold = question([(0, 10)], [(100, 110)])
    assert lexical.evidence_measure(gold, [chunk("a", 100, 110)]) == {
        "coverage": 1.0, "any": True, "full": True}
    # 两个替代位置各覆盖一半，不能拼成任一完整位置。
    assert lexical.evidence_measure(gold, [chunk("a", 0, 5), chunk("b", 100, 105)]) == {
        "coverage": 0.5, "any": True, "full": False}


def test_evidence_joint_sets_and_overlapping_gold_count_unique_characters():
    gold = question([(0, 10), (5, 15), (30, 35)])
    assert lexical.evidence_measure(gold, [chunk("a", 0, 15)]) == {
        "coverage": 0.75, "any": True, "full": False}
    assert lexical.evidence_measure(gold, [chunk("a", 0, 15), chunk("b", 30, 35)]) == {
        "coverage": 1.0, "any": True, "full": True}


def test_evidence_no_gold_or_empty_returns_does_not_claim_full_coverage():
    assert lexical.evidence_measure(question(), [chunk("a", 0, 10)]) == {
        "coverage": 0.0, "any": False, "full": False}
    assert lexical.evidence_measure(question([(0, 10)]), []) == {
        "coverage": 0.0, "any": False, "full": False}


@pytest.mark.parametrize("interval", [(-1, 2), (2, 2), (3, 2), (0.5, 2)])
def test_evidence_invalid_intervals_are_rejected(interval):
    with pytest.raises(ValueError, match="半开字符区间"):
        lexical.evidence_measure(question([interval]), [])


def test_budget_charges_full_text_even_when_coordinates_overlap():
    pieces = [chunk("a", 0, 200), chunk("b", 100, 300), chunk("c", 200, 400)]
    assert lexical.budget_chunks(pieces, 400) == pieces[:2]
    assert sum(len(piece["text"]) for piece in lexical.budget_chunks(pieces, 400)) == 400


def test_budget_skips_duplicate_ids_and_stops_at_first_block_that_does_not_fit():
    first, duplicate, too_big, small = chunk("a", 0, 3), chunk("a", 0, 3), chunk("b", 3, 9), chunk("c", 9, 10)
    assert lexical.budget_chunks([first, duplicate, too_big, small], 5) == [first]
    assert lexical.budget_chunks([too_big, small], 5) == []
    assert lexical.budget_chunks([first], 0) == []


def test_fixed_budget_can_use_ranked_candidates_beyond_top10():
    pieces = [chunk(f"c{index:04d}", index * 200, (index + 1) * 200) for index in range(30)]
    index = lexical.BM25Index(pieces)
    q = {"id": "q", "story_id": "s", "length_bucket": "small", "question": "查询无匹配",
         **question([(3800, 4000)])}
    row = lexical.evaluate_question(q, index)
    assert len(row["top10_ids"]) == 10
    assert len(row["budget4k_ids"]) == 20
    assert row["top10_any"] is False
    assert row["budget4k_full"] is True
    assert row["budget4k_usedchars"] == 4000


def test_bm25_chinese_bigram_and_english_word_tokenization():
    assert lexical.lexical_tokens("张三拿起Sword，A 12 人") == ["zh:张三", "zh:三拿", "zh:拿起", "en:sword", "en:a", "en:12", "zh:人"]
    assert lexical.lexical_tokens("桥，船") == ["zh:桥", "zh:船"]


def test_bm25_ties_use_ids_and_query_match_changes_the_rank():
    pieces = [chunk("c0002", 0, 2, "小船"), chunk("c0001", 2, 4, "小桥")]
    index = lexical.BM25Index(pieces)
    ranked, scores = index.rank("无关查询")
    assert [piece["id"] for piece in ranked] == ["c0001", "c0002"]
    assert scores == [0.0, 0.0]
    ranked, scores = index.rank("小船")
    assert ranked[0]["id"] == "c0002"
    assert scores[0] > scores[1]


def test_gold_and_answers_cannot_change_bm25_candidates():
    pieces = [chunk("c0001", 0, 2, "小船"), chunk("c0002", 2, 4, "小桥")]
    index = lexical.BM25Index(pieces)
    q = {"id": "q", "story_id": "s", "length_bucket": "small", "question": "小船",
         "gold_answer": "小桥", **question([(0, 2)])}
    changed = {**q, "gold_answer": "改成不存在的答案", **question([(100, 110)])}
    before = lexical.evaluate_question(q, index)
    after = lexical.evaluate_question(changed, index)
    assert before["pool56_ids"] == after["pool56_ids"]
    assert before["pool56_scores"] == after["pool56_scores"]
    assert before["budget4k_full"] != after["budget4k_full"]


def row(qid, story, bucket, value):
    return {"id": qid, "story_id": story, "length_bucket": bucket, "metric": value}


def test_cluster_bootstrap_samples_whole_contexts_and_is_deterministic():
    base = [row(f"a-{i}", "a", "small", 0) for i in range(20)] + [row(f"b-{i}", "b", "small", 0) for i in range(20)]
    variant = [{**entry, "metric": entry["story_id"] == "a"} for entry in base]
    comparison = lexical.cluster_comparison(base, variant, "metric")
    assert comparison["questions"] == 40
    assert comparison["contexts"] == 2
    assert comparison["bootstrap_iterations"] == 10000
    assert comparison["family_comparisons"] == 4
    assert comparison["micro_delta"] == comparison["macro_delta"] == 0.5
    # 两个整组可能都抽到 a 或 b；逐题独立抽样不会给出这样的区间。
    assert comparison["micro_ci95"] == comparison["macro_ci95"] == [0.0, 1.0]
    assert comparison["micro_ci_family95"] == comparison["macro_ci_family95"] == [0.0, 1.0]
    assert lexical.cluster_comparison(base, list(reversed(variant)), "metric") == comparison


def test_cluster_bootstrap_stratifies_length_buckets_and_distinguishes_macro():
    base = [row(f"a-{i}", "a", "small", 0) for i in range(3)] + [row("b", "b", "large", 0)]
    variant = [{**entry, "metric": entry["story_id"] == "a"} for entry in base]
    comparison = lexical.cluster_comparison(base, variant, "metric")
    assert comparison["contexts_by_length_bucket"] == {"large": 1, "small": 1}
    assert comparison["micro_delta"] == 0.75
    assert comparison["macro_delta"] == 0.5
    assert comparison["micro_ci95"] == [0.75, 0.75]
    assert comparison["macro_ci95"] == [0.5, 0.5]
    assert comparison["micro_ci_family95"] == [0.75, 0.75]
    assert comparison["macro_ci_family95"] == [0.5, 0.5]


@pytest.mark.parametrize("variant", [[], [row("other", "s", "small", 1)],
                                     [row("q", "other", "small", 1)], [row("q", "s", "large", 1)],
                                     [row("q", "s", "small", float("nan"))],
                                     [row("q", "s", "small", 1), row("q", "s", "small", 1)]])
def test_cluster_comparison_rejects_unpaired_or_invalid_rows(variant):
    with pytest.raises(ValueError):
        lexical.cluster_comparison([row("q", "s", "small", 0)], variant, "metric")


def test_cluster_comparison_rejects_a_context_spanning_multiple_strata():
    rows = [row("a", "same", "small", 0), row("b", "same", "large", 0)]
    with pytest.raises(ValueError, match="跨多个长度档"):
        lexical.cluster_comparison(rows, rows, "metric")
