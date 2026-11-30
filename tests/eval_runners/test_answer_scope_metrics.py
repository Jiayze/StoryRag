"""离线统计保护配对、盲审覆盖与章节组重抽样口径。"""

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval" / "runners"))
import report_answer_scope_pilot as metrics


def _inputs():
    questions, mapping, exported = [], {}, []
    reviews = {book: [] for book in metrics.BOOKS}
    for book_index, book in enumerate(metrics.BOOKS):
        for index in range(20):
            # 第一部书三个章节各含两题，其余章节各含一题，合计17组。
            group = index // 2 if book_index == 0 and index < 6 else index - 3 if book_index == 0 else index
            questions.append({"id": f"q-{book_index}-{index}", "corpus": book, "event_id": f"event-{index}",
                              "case_type": "evidence_provided", "new_question": True,
                              "resampling_group": f"{book}:{group}", "question": "问题", "required_facts": ["事实"],
                              "context_text": "提供原文"})
        for parent in [row for row in questions if row["corpus"] == book][:2]:
            questions.append(parent | {"id": parent["id"] + "-masked", "parent_id": parent["id"],
                                       "case_type": "evidence_removed", "new_question": False, "context_text": "移除证据"})
    for question in questions:
        for index, variant in enumerate(metrics.VARIANTS):
            blind_id = f"{question['id']}:{index}"
            mapping[blind_id] = f"{variant}:{question['id']}"
            exported.append({key: question[key] for key in ("question", "required_facts", "case_type", "context_text")} |
                            {"blind_id": blind_id, "response": {}})
            masked = question["case_type"] == "evidence_removed"
            reviews[question["corpus"]].append({"blind_id": blind_id, "notes": [], "core_complete": None if masked else True,
                                                "all_claims_supported": True, "quote_text_valid": True,
                                                "quote_supports_answer": True, "source_locations_valid": True,
                                                "appropriate_abstention": True if masked else None})
    return {"questions": questions, "development": [], "chapter_groups": 37}, mapping, exported, reviews


def test_paired_changes_and_exact_two_sided_mcnemar():
    result = metrics.paired_metric([(False, True)] * 5 + [(True, False)] + [(True, True), (False, False)])
    assert {key: result[key] for key in ("n", "improved", "regressed", "tied", "both_pass", "both_fail")} == {
        "n": 8, "improved": 5, "regressed": 1, "tied": 2, "both_pass": 1, "both_fail": 1}
    assert result["delta"] == 0.5
    assert result["exact_two_sided_mcnemar_p"] == 0.21875
    assert metrics.exact_mcnemar(6, 0) == 0.03125
    assert metrics.exact_mcnemar(0, 0) == 1.0


def test_missing_and_duplicate_scores_are_rejected():
    prepared, mapping, exported, reviews = _inputs()
    incomplete = copy.deepcopy(reviews)
    incomplete[metrics.BOOKS[0]].pop()
    with pytest.raises(ValueError, match="评分缺失"):
        metrics.validate_reviews(prepared, mapping, exported, incomplete)
    duplicated = copy.deepcopy(reviews)
    duplicated[metrics.BOOKS[0]][-1] = duplicated[metrics.BOOKS[0]][0]
    with pytest.raises(ValueError, match="评分重复"):
        metrics.validate_reviews(prepared, mapping, exported, duplicated)
    altered = copy.deepcopy(exported)
    altered[0]["context_text"] = "另外的上下文"
    with pytest.raises(ValueError, match="冻结输入不一致"):
        metrics.validate_reviews(prepared, mapping, altered, reviews)


def test_primary_uses_both_blind_ratings_independent_of_quote_checks():
    prepared, mapping, exported, reviews = _inputs()
    baseline, candidate = reviews[metrics.BOOKS[0]][:2]
    baseline["all_claims_supported"] = False
    candidate["quote_text_valid"] = False
    scored = metrics.validate_reviews(prepared, mapping, exported, reviews)
    pair = metrics.make_pairs(prepared, scored)[0]
    assert pair["baseline"]["core_complete"] is True
    assert pair["baseline"][metrics.PRIMARY] is False
    assert pair["candidate"][metrics.PRIMARY] is True
    assert pair["metrics"][metrics.PRIMARY]["change"] == "improved"
    assert pair["metrics"]["quote_text_valid"]["change"] == "regressed"


def test_masked_conditions_do_not_add_questions_or_chapter_clusters():
    prepared, mapping, exported, reviews = _inputs()
    metrics.validate_population(prepared)
    scored = metrics.validate_reviews(prepared, mapping, exported, reviews)
    pairs = metrics.make_pairs(prepared, scored)
    ordinary = [row for row in pairs if row["case_type"] == "evidence_provided"]
    assert len(ordinary) == 40
    assert len(pairs) == 44
    assert len({(row["corpus"], row["event_id"]) for row in pairs}) == 40
    assert metrics.aggregate(pairs, (metrics.PRIMARY,))["metrics"][metrics.PRIMARY]["baseline"]["n"] == 40
    assert metrics.cluster_bootstrap(pairs) == metrics.cluster_bootstrap(ordinary)
    broken = copy.deepcopy(prepared)
    broken["questions"][-1]["resampling_group"] = "新的章节组"
    with pytest.raises(ValueError, match="沿用父题"):
        metrics.validate_population(broken)


def test_bootstrap_samples_whole_clusters_and_keeps_equal_book_weights():
    pairs = []
    for book, group, baseline, candidate in ((metrics.BOOKS[0], "shared", False, True),
                                            (metrics.BOOKS[0], "shared", False, True),
                                            (metrics.BOOKS[0], "other", True, False),
                                            (metrics.BOOKS[1], "a", True, True),
                                            (metrics.BOOKS[1], "b", True, True)):
        pairs.append({"corpus": book, "resampling_group": group, "case_type": "evidence_provided",
                      "baseline": {metrics.PRIMARY: baseline}, "candidate": {metrics.PRIMARY: candidate}})
    result = metrics.cluster_bootstrap(pairs)
    assert result == metrics.cluster_bootstrap(pairs)
    assert result["estimate"] == pytest.approx(1 / 6)
    assert result["ci95"] == [-0.5, 0.5]
    assert result["iterations"] == 5000
    assert result["book_weights"] == {book: 0.5 for book in metrics.BOOKS}
    assert result["by_book"][metrics.BOOKS[0]]["cluster_question_counts"] == {"other": 1, "shared": 2}
    assert result["by_book"][metrics.BOOKS[0]]["ci95"] == [-1.0, 1.0]
