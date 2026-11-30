"""正式基线诊断的边界测试，全部使用临时目录和人工证据。"""

from __future__ import annotations

import json
import socket

import httpx
import pytest

from eval.runners import evaluate_formal_baseline as baseline


def chapter(text="甲 \n乙 丙"):
    return {"chapter_id": "chapter1", "doc_id": "doc1", "char_start": 100, "text": text}


def annotation():
    return {"id": "q1", "corpus": "书籍", "question": "原题？", "required_facts": ["甲乙"],
            "optional_facts": [], "answerability": "answerable", "notes": [],
            "evidence_sets": [{"label": "唯一证据", "evidence": [{"chapter_id": "chapter1", "quote": "乙 丙"}]}]}


def evidence_fixture():
    def span(left, right, **kwargs):
        return {"chapter_id": "chapter1", "doc_id": "doc1", "char_start": left, "char_end": right, **kwargs}

    gold = {"evidence_sets": [{"evidence": [span(0, 2), span(8, 10)]}, {"evidence": [span(4, 6)]}]}
    sidecar = {"a": span(0, 1, status="mapped"), "b": span(1, 2, status="mapped"),
               "c": span(8, 10, status="mapped"), "d": span(4, 6, status="mapped"),
               "wrong_doc": span(0, 10, status="mapped", doc_id="other"), "synthetic": {"status": "synthetic"}}
    return gold, sidecar


def test_path_isolation_rejects_source_overlap_and_boundary_escape(tmp_path):
    source, experiment = tmp_path / "production", tmp_path / "experiment"
    assert baseline.assert_isolated(experiment / "run/chroma_db", experiment, [source]) == experiment / "run/chroma_db"
    for path in (experiment, experiment / "../production", source / "nested", tmp_path):
        with pytest.raises(ValueError):
            baseline.assert_isolated(path, experiment, [source])
    with pytest.raises(ValueError, match="重叠"):
        baseline.assert_isolated(experiment / "run", experiment, [experiment / "run/production"])


def test_snapshot_validation_detects_source_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(baseline, "OUT", tmp_path / "experiment")
    source = tmp_path / "source"
    source.mkdir()
    (source / "record").write_text("冻结前", encoding="utf-8")
    files = {"processed": baseline.tree_manifest(source)}
    baseline.write(baseline.OUT / "snapshot_manifest.json", {"source_paths": {"processed": str(source)}, "files": files})
    assert baseline.verify_snapshot(production=True)["files"] == files
    (source / "record").write_text("冻结后", encoding="utf-8")
    with pytest.raises(ValueError, match="发生变化"):
        baseline.verify_snapshot(production=True)


def test_unique_whitespace_mapping_does_not_reuse_old_bad_coordinates():
    source = chapter()
    row = {"chroma:document": "甲乙丙", "chapter_id": "chapter1", "corpus_name": "书籍",
           "char_start": 999, "char_end": 1001}
    chunks = [{"chunk_id": "body", "chapter_id": "chapter1", "text": "甲乙丙"}]
    result = baseline.build_sidecar({"body": row}, chunks, {"chapter1": source})["body"]
    assert (result["char_start"], result["char_end"]) == (100, 106)
    assert result["stored_char_start"] == row["char_start"] == 999
    assert result["stored_char_end"] == row["char_end"] == 1001


@pytest.mark.parametrize(("text", "source", "status"), [
    ("不存在", "甲乙", "missing"), ("甲乙", "甲乙 甲乙", "ambiguous"), ("", "甲乙", "missing"),
])
def test_missing_or_duplicate_source_is_not_guessed(text, source, status):
    assert baseline.locate_span(text, chapter(source)) == {"status": status}


def test_processed_mismatch_and_synthetic_blocks():
    row = {"chroma:document": "角色索引", "chapter_id": "chapter1", "corpus_name": "书籍", "is_synthetic_role_index": True}
    chunks = [{"chunk_id": "role", "chapter_id": "chapter1", "text": "角色索引"}]
    assert baseline.build_sidecar({"role": row}, chunks, {}) == {"role": {"status": "synthetic", "corpus": "书籍"}}
    with pytest.raises(ValueError, match="正文或章节"):
        baseline.build_sidecar({"role": row | {"chroma:document": "不同正文"}}, chunks, {})
    with pytest.raises(ValueError, match="块ID"):
        baseline.build_sidecar({"role": row}, [], {})


def test_gold_requires_exact_unique_quote_and_original_question():
    gold = annotation()
    questions = {"q1": {"question": "原题？", "corpus": "书籍"}}
    chapters = {"书籍": {"chapter1": chapter()}}
    frozen = baseline.validate_annotations([gold], questions, chapters)
    assert frozen[0]["evidence_sets"][0]["evidence"][0]["char_start"] == 103
    assert "char_start" not in gold["evidence_sets"][0]["evidence"][0]
    with pytest.raises(ValueError, match="原题"):
        baseline.validate_annotations([gold | {"question": "改写题"}], questions, chapters)
    with pytest.raises(ValueError, match="非唯一连续原文"):
        baseline.validate_annotations([gold], questions, {"书籍": {"chapter1": chapter("乙 丙乙 丙")}})
    # 正文映射可忽略空白，gold引用必须逐字匹配。
    gold["evidence_sets"][0]["evidence"][0]["quote"] = "乙丙"
    with pytest.raises(ValueError, match="非唯一连续原文"):
        baseline.validate_annotations([gold], questions, chapters)


def test_coverage_unions_fragments_and_accepts_complete_alternative():
    gold, sidecar = evidence_fixture()
    assert baseline.coverage(gold, sidecar, ["a", "b", "c"])["full"]
    assert baseline.coverage(gold, sidecar, ["d"])["full"]
    assert baseline.coverage(gold, sidecar, ["a", "a"])["coverage"] == 0.25
    assert baseline.coverage(gold, sidecar, ["wrong_doc", "synthetic", "unknown"]) == {
        "coverage": 0, "any": False, "full": False}


def test_scoped_processed_cannot_fall_back_to_global_file(tmp_path):
    (tmp_path / "chunks.jsonl").write_text("全局数据", encoding="utf-8")
    with pytest.raises(ValueError, match="全局回退"):
        baseline.strict_artifact_paths(tmp_path, "chunks.jsonl", ["书籍"])
    target = tmp_path / "corpora/书籍/chunks.jsonl"
    target.parent.mkdir(parents=True)
    target.write_text("本书数据", encoding="utf-8")
    assert baseline.strict_artifact_paths(tmp_path, "chunks.jsonl", ["书籍"]) == [target]
    with pytest.raises(ValueError, match="全局回退"):
        baseline.strict_artifact_paths(tmp_path, "chunks.jsonl", ["书籍", "另一书"])
    with pytest.raises(ValueError, match="指定书籍"):
        baseline.strict_artifact_paths(tmp_path, "chunks.jsonl", [])


@pytest.mark.parametrize("value", [None, False, True, float("nan"), float("inf"), -0.1, 1.1, "0.5"])
def test_invalid_rerank_scores_stop_without_downgraded_result(value):
    from retrieval.reranking import _digest

    key = _digest("model", "query", "body")
    missing = {}
    with pytest.raises(baseline.CacheMiss):
        baseline.rerank_from_cache("query", ["body"], "model", {key: value}, missing)
    assert missing[key]["document"] == "body"


@pytest.mark.parametrize("payload", ["{", "[]", '{"score":true}'])
def test_corrupt_or_wrong_schema_cache_is_an_explicit_gap(tmp_path, payload):
    from retrieval.reranking import _digest

    key = _digest("model", "query", "body")
    (tmp_path / f"{key}.json").write_text(payload, encoding="utf-8")
    missing = {}
    with pytest.raises(baseline.CacheMiss):
        baseline.rerank_from_cache("query", ["body"], "model", {}, missing, tmp_path)
    assert set(missing) == {key}


def test_all_missing_pairs_are_collected_before_route_stops(tmp_path):
    from retrieval.reranking import _digest

    good_key = _digest("model", "query", "good")
    (tmp_path / f"{good_key}.json").write_text(json.dumps({"score": 0.7}), encoding="utf-8")
    missing, scores = {}, {}
    with pytest.raises(baseline.CacheMiss):
        baseline.rerank_from_cache("query", ["good", "missing1", "missing2"], "model", scores, missing, tmp_path)
    assert len(missing) == 2
    assert scores[good_key] == 0.7
    assert baseline.rerank_from_cache("query", ["good"], "model", scores, {}) == [0.7]


def test_network_block_cannot_be_swallowed_by_exception_fallback():
    def production_fallback():
        try:
            with httpx.Client() as client:
                client.get("https://example.invalid")
        except Exception:
            return "静默回退"

    with baseline.offline():
        with pytest.raises(baseline.NetworkForbidden):
            production_fallback()
        with socket.socket() as connection, pytest.raises(baseline.NetworkForbidden):
            connection.connect(("127.0.0.1", 9))


def test_invalid_sub_route_has_no_final_or_budget_metric():
    gold, sidecar = evidence_fixture()
    routes = [{"valid": True, "stage_ids": {"merged_candidates": ["d"], "selected_top_k": ["d"]},
               "context_groups": [["d"]], "body_blocks": ["证据"]},
              {"valid": False, "stage_ids": {"merged_candidates": ["a"]}}]
    result = baseline.score_routes(gold, sidecar, routes)
    assert result["stages"]["merged_candidates"]["full"]
    assert "selected_top_k" not in result["stages"]
    assert "expanded" not in result
    assert "body_budgets" not in result


def test_body_budget_keeps_real_order_and_repeated_route_text():
    gold, sidecar = evidence_fixture()
    routes = [{"valid": True, "stage_ids": {"selected_top_k": ["a"]},
               "context_groups": [["a"], ["a"], ["d"]], "body_blocks": ["甲" * 2000, "甲" * 2000, "乙"]}]
    result = baseline.score_routes(gold, sidecar, routes)
    assert result["body_budgets"]["4000"]["chars"] == 4000
    assert not result["body_budgets"]["4000"]["full"]
    assert result["body_budgets"]["8000"]["chars"] == 4001
    assert result["body_budgets"]["8000"]["full"]
