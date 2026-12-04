"""公开故事模型对照的离线边界测试；只用人工文本、临时文件和模拟响应。"""

from __future__ import annotations

import errno
import json
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from eval.runners import prepare_public_story_model_run as preparation, run_public_story_models as runner


def test_budget_accounts_for_all_five_groups_and_maximum_auxiliary_vectors():
    inputs = {
        "chunks": {
            "500": [{"story_id": "story", "text": "甲" * 10} for _ in range(4)],
            "800": [{"story_id": "story", "text": "乙" * 20} for _ in range(5)],
            "1200": [{"story_id": "story", "text": "丙" * 30} for _ in range(6)],
        },
        "light_texts": ["邻" * 25] * 5,
        "queries": [{"story_id": "story", "question": "问" * 7}],
        "generation_inputs": [{"source": "乙" * 20}] * 5,
    }

    budget = preparation.budget_for(inputs, "提示")

    # 原文 15 + 邻文 5 + 官方问题 1 + 每块最多 5 个辅助表示，共 46 条。
    assert budget["embedding_inputs"] == 46
    assert budget["embedding_chars"] == 2852
    assert budget["embedding_requests"] == 7
    # 五组分别收费，生成最多 3 * 120 + 2 * 60 = 480 字符/块。
    assert budget["rerank_pairs"] == 25
    assert budget["rerank_chars"] == 695
    assert budget["rerank_requests"] == 5
    assert budget["generation_requests"] == 5
    assert budget["generation_chars"] == 5 * (2 + len(json.dumps({"source": "乙" * 20}, ensure_ascii=False)))


def test_budget_caps_each_query_group_at_56_candidates_and_counts_longest_blocks():
    inputs = {
        "chunks": {
            str(size): [{"story_id": "story", "text": "甲" * length} for length in range(1, 61)]
            for size in preparation.SIZES
        },
        "light_texts": [],
        "queries": [{"story_id": "story", "question": "问"}],
        "generation_inputs": [],
    }

    budget = preparation.budget_for(inputs, "提示")

    assert budget["rerank_pairs"] == 280
    assert budget["rerank_requests"] == 5
    assert budget["rerank_chars"] == 5 * (sum(range(5, 61)) + 56)


@pytest.fixture
def frozen_fixture(tmp_path, monkeypatch):
    """保留 991/200 的固定规模检查，同时用短人工原文替代真实故事。"""
    data, out = tmp_path / "data", tmp_path / "output"
    docs = []
    for index in range(200):
        story = f"story-{index:03d}"
        path = data / "docs/CLongEval-LStQA-full" / f"{story}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("人工故事中的普通原文。", encoding="utf-8")
        docs.append({"story_id": story})
    questions = [{
        "id": f"official-{index:04d}", "story_id": docs[index % 200]["story_id"],
        "length_bucket": "small", "question": f"官方原问题 {index}？",
        "gold_answer": "仅评分答案秘密", "gold_evidence": "仅评分证据秘密",
        "gold_evidence_sets": [[{"char_start": 0, "char_end": 2}]],
    } for index in range(991)]
    preparation.write_json(data / "documents.json", docs)
    question_path = data / "questions/CLongEval-LStQA-full.json"
    preparation.write_json(question_path, {"questions": questions})
    monkeypatch.setattr(preparation, "DATA", data)
    monkeypatch.setattr(preparation, "OUT", out)

    heavy = ModuleType("evaluate_heavy_preprocessing")
    heavy.PROMPT, heavy.MAX_OUTPUT = "人工固定提示", 1024
    lexical = ModuleType("evaluate_public_story_lexical")
    lexical.chunks_for = lambda text, _size, overlap: [{
        "id": "c1", "text": text, "char_start": 0, "char_end": len(text),
    }]
    lexical.light_text = lambda chunk, text: text
    client = ModuleType("llm.client")
    client.deepseek_api_base = lambda: "https://api.deepseek.com"
    client.normalize_deepseek_model = lambda model: model
    enrichment = ModuleType("preprocessing.enrichment")
    enrichment.deepseek_preprocess_model = lambda: "deepseek-flash"
    for module in (heavy, lexical, client, enrichment):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return out, question_path, questions, client


def test_frozen_payload_contains_original_991_queries_without_gold_or_answers(frozen_fixture):
    out, _, questions, _ = frozen_fixture

    preparation.freeze()
    inputs = json.loads((out / "inputs.json").read_text(encoding="utf-8"))
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))

    assert len(inputs["queries"]) == 991
    assert [row["question"] for row in inputs["queries"]] == [row["question"] for row in questions]
    assert all(set(row) == {"id", "story_id", "length_bucket", "question"} for row in inputs["queries"])
    assert all(set(row) == {"source_chunk_id", "book", "chapter", "before", "source", "after"}
               for row in inputs["generation_inputs"])
    serialized = json.dumps(inputs, ensure_ascii=False)
    assert "仅评分答案秘密" not in serialized
    assert "仅评分证据秘密" not in serialized
    assert "gold_" not in serialized
    assert manifest["answer_model_requests"] == 0
    assert manifest["new_model_api_calls"] == 0


def test_changing_only_gold_does_not_change_any_model_input(frozen_fixture):
    out, question_path, questions, _ = frozen_fixture
    preparation.freeze()
    initial = (out / "inputs.json").read_bytes()
    for question in questions:
        question["gold_answer"] = "替代评分答案"
        question["gold_evidence"] = "替代评分证据"
        question["gold_evidence_sets"] = [[{"char_start": 3, "char_end": 8}]]
    preparation.write_json(question_path, {"questions": questions})

    preparation.freeze()

    assert (out / "inputs.json").read_bytes() == initial


def test_freeze_rejects_unofficial_generation_endpoint(frozen_fixture):
    _, _, _, client = frozen_fixture
    client.deepseek_api_base = lambda: "https://opencode.example/v1"

    with pytest.raises(ValueError, match="官方接口"):
        preparation.freeze()


def test_prepared_prompt_hash_and_missing_approval_keep_generation_cache_only(frozen_fixture, monkeypatch):
    out, _, _, _ = frozen_fixture
    preparation.freeze()
    monkeypatch.setattr(runner, "ROOT", out.parent)
    monkeypatch.setattr(sys.modules["evaluate_heavy_preprocessing"], "validate_entries",
                        lambda item, output: ([], 0), raising=False)
    run = runner.ModelRun(out, scope="full")
    monkeypatch.setattr(run, "request", lambda *args, **kwargs: pytest.fail("缺少批准时发送生成请求"))

    entries, complete = run.generations(generate=True)

    assert entries == []
    assert complete is False
    assert run.new_requests == 0
    assert run.ledger.totals() == {}


@pytest.fixture
def model_fixture(tmp_path, monkeypatch):
    """创建独立清单；不读取正式语料、生产配置或 .env。"""
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    out = tmp_path / "experiment"
    chunks = [{"id": f"story-800-{index:02d}", "story_id": "story", "text": "原" * 100,
               "char_start": index * 100, "char_end": (index + 1) * 100} for index in range(14)]
    inputs = {
        "chunks": {"500": [], "800": chunks, "1200": []},
        "light_texts": ["邻" + chunk["text"] for chunk in chunks],
        "queries": [{"id": "q1", "story_id": "story", "length_bucket": "small", "question": "官方问题？"}],
        "generation_inputs": [],
    }
    gold = {"questions": [{"id": "q1", "story_id": "story", "length_bucket": "small",
                           "gold_evidence_sets": [[{"char_start": 1300, "char_end": 1400}]]}]}
    preparation.write_json(out / "inputs.json", inputs)
    preparation.write_json(out / "gold.json", gold)
    manifest = {
        "inputs_sha256": runner.file_sha256(out / "inputs.json"),
        "gold_sha256": runner.file_sha256(out / "gold.json"),
        "endpoints": {"embedding": "https://api.siliconflow.cn/v1",
                      "rerank": "https://api.siliconflow.cn/v1/rerank",
                      "generation": "https://api.deepseek.com"},
        "models": {"embedding": "BAAI/bge-m3", "rerank": "BAAI/bge-reranker-v2-m3",
                   "generation": "deepseek-flash"},
        "max_budget": {"embedding_requests": 10, "embedding_chars": 5000, "embedding_inputs": 50,
                       "rerank_requests": 10, "rerank_chars": 10000, "rerank_pairs": 100,
                       "generation_requests": 10, "generation_chars": 5000},
        "embedding_batch": 16, "rerank_batch": 56,
        "configs": list(preparation.CONFIGS), "fetch_k": 56, "raw_reserved": 40, "secondary_budget": 16,
        "prompt_sha256": preparation.hashlib.sha256("人工固定提示".encode()).hexdigest(),
        "max_output_tokens": 1024,
    }
    preparation.write_json(out / "manifest.json", manifest)
    return out, inputs, manifest


def make_run(model_fixture, *, approved=False, **kwargs):
    out, _, _ = model_fixture
    sha = runner.file_sha256(out / "manifest.json") if approved else None
    return runner.ModelRun(out, approved_manifest_sha256=sha, **kwargs)


def test_missing_approval_is_cache_only_for_embedding_and_rerank(model_fixture, monkeypatch):
    run = make_run(model_fixture)
    monkeypatch.setattr(run, "request", lambda *args, **kwargs: pytest.fail("缺少批准时进入外发请求"))

    assert run.embedding_batch(["人工原文"]) is None
    assert run.rerank_scores("官方问题", [{"id": "c1", "text": "人工原文"}]) is None
    assert run.new_requests == 0
    assert run.ledger.totals() == {}


def test_wrong_approved_manifest_sha_is_rejected(model_fixture):
    out, _, _ = model_fixture

    with pytest.raises(ValueError, match="授权清单摘要"):
        runner.ModelRun(out, approved_manifest_sha256="0" * 64)


@pytest.mark.parametrize("kind,endpoint", [
    ("embedding", "https://opencode.example/v1"),
    ("rerank", "https://api.siliconflow.cn.evil.example/v1/rerank"),
    ("generation", "https://api.deepseek.com.evil.example"),
])
def test_unofficial_endpoints_are_rejected_before_any_request(model_fixture, kind, endpoint):
    out, _, manifest = model_fixture
    manifest["endpoints"][kind] = endpoint
    preparation.write_json(out / "manifest.json", manifest)

    with pytest.raises(ValueError, match="官方服务目的地"):
        make_run(model_fixture, approved=True)
    assert not (out / "attempts.json").exists()


def test_modified_frozen_input_is_rejected_even_with_matching_manifest_approval(model_fixture):
    out, inputs, _ = model_fixture
    inputs["queries"][0]["question"] = "擅自修改后的问题"
    preparation.write_json(out / "inputs.json", inputs)

    with pytest.raises(ValueError, match="文件摘要"):
        make_run(model_fixture, approved=True)


@pytest.mark.parametrize("vectors,count", [
    ([[1.0] * 1024], 2),
    ([[1.0] * 1023], 1),
    ([[float("nan")] + [1.0] * 1023], 1),
])
def test_embedding_count_dimension_and_nonfinite_values_are_rejected(vectors, count):
    with pytest.raises(ValueError, match="向量数量"):
        runner.validate_vectors(vectors, count)


def test_successful_embedding_cache_costs_no_new_budget(model_fixture, monkeypatch):
    run = make_run(model_fixture, approved=True)
    texts = ["缓存中的人工原文"]
    key = runner.embedding_key(run.manifest["endpoints"]["embedding"], run.manifest["models"]["embedding"], texts)
    path = run.cache / "embedding" / (key + ".npz")
    path.parent.mkdir(parents=True)
    np.savez_compressed(path, vectors=np.ones((1, 1024), dtype=np.float32), cache_key=key)
    monkeypatch.setattr(run, "request", lambda *args, **kwargs: pytest.fail("成功缓存仍发送请求"))

    assert run.embedding_batch(texts).shape == (1, 1024)
    assert run.ledger.totals() == {}
    assert run.new_requests == 0


def test_pending_and_failed_requests_count_budget_and_cannot_retry(model_fixture):
    run = make_run(model_fixture, approved=True)
    path = run.cache / "embedding" / "missing.npz"
    row = run.ledger.begin("embedding", "attempted", 40, 2, path)
    expected = {"embedding_requests": 1, "embedding_chars": 40, "embedding_inputs": 2}
    assert run.ledger.totals() == expected
    run.ledger.finish(row, ValueError("模拟失败"))
    assert run.ledger.totals() == expected
    restarted = runner.Ledger(run.out / "attempts.json", run.manifest_sha256, run.manifest["max_budget"])
    with pytest.raises(RuntimeError, match="不能继续外发"):
        restarted.begin("embedding", "attempted", 40, 2, path)
    with pytest.raises(RuntimeError, match="停止且不自动重试"):
        restarted.reconcile(lambda _: False)


def test_ledger_rejects_next_request_before_overrunning_frozen_budget(model_fixture):
    run = make_run(model_fixture, approved=True)
    run.ledger.budget["embedding_inputs"] = 3
    row = run.ledger.begin("embedding", "first", 10, 2, run.cache / "first.npz")
    run.ledger.finish(row)

    with pytest.raises(RuntimeError, match="超过已冻结"):
        run.ledger.begin("embedding", "second", 10, 2, run.cache / "second.npz")
    assert run.ledger.totals()["embedding_inputs"] == 2


def test_request_failure_is_not_retried_and_keeps_failed_attempt(model_fixture):
    run = make_run(model_fixture, approved=True)
    calls = []

    def fail_once():
        calls.append(1)
        raise ValueError("模拟服务失败")

    for _ in range(2):
        with pytest.raises(RuntimeError):
            run.request("embedding", "same-key", 12, 1, run.cache / "absent.npz", fail_once)

    assert len(calls) == 1
    assert run.ledger.totals()["embedding_requests"] == 1
    assert run.ledger.record["attempts"][0]["status"] == "failed"


@pytest.mark.parametrize("results", [
    [{"index": 0, "relevance_score": 0.6}],
    [{"index": 0, "relevance_score": 0.6}, {"index": 1, "relevance_score": float("inf")}],
])
def test_missing_or_nonfinite_rerank_response_stops_without_pair_cache(model_fixture, monkeypatch, results):
    run = make_run(model_fixture, approved=True)
    calls = []

    class FakeClient:
        def __init__(self, **kwargs):
            assert kwargs["follow_redirects"] is False

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def post(self, endpoint, **kwargs):
            calls.append((endpoint, kwargs["json"]))
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"results": results})

    httpx = ModuleType("httpx")
    httpx.Client = FakeClient
    env = ModuleType("env_loader")
    env.load_project_env = lambda: None
    config = ModuleType("retrieval.config")
    config.rerank_api_key = lambda: "offline-test-placeholder"
    for module in (httpx, env, config):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    with pytest.raises(RuntimeError, match="已停止且未重试"):
        run.rerank_scores("官方原问题", [{"id": "c1", "text": "原文甲"}, {"id": "c2", "text": "原文乙"}])

    assert len(calls) == 1
    assert not list((run.cache / "pairs").glob("*.json"))
    assert run.ledger.totals()["rerank_pairs"] == 2
    assert run.ledger.record["attempts"][0]["status"] == "failed"


def test_heavy_dense_candidates_reserve_raw_40_and_add_only_16_unique_parents():
    raw = [({"id": f"raw-{index:02d}"}, 1.0) for index in range(70)]
    facts = [({"id": f"fact-{index:02d}", "source_chunk_id": f"aux-{index:02d}"}, 1.0) for index in range(30)]
    duplicate_questions = [({"id": f"question-{index:02d}", "source_chunk_id": f"aux-{index:02d}"}, 1.0)
                           for index in range(30)]
    # 同一路线反复出现一个父块，不能靠表示数量挤掉其他候选。
    facts.extend([({"id": f"duplicate-{index:02d}", "source_chunk_id": "aux-29"}, 1.0) for index in range(50)])

    ids = runner.dense_candidates(raw, [facts, duplicate_questions])

    assert ids[:40] == [f"raw-{index:02d}" for index in range(40)]
    assert len(ids) == len(set(ids)) == 56
    assert sum(chunk_id.startswith("aux-") for chunk_id in ids) == 16
    assert ids[40:] == [f"aux-{index:02d}" for index in range(16)]


def test_dense_search_filters_other_stories_and_orders_ties_by_id(model_fixture, monkeypatch):
    run = make_run(model_fixture)
    items = [{"id": "b", "story_id": "story"}, {"id": "a", "story_id": "story"},
             {"id": "0-foreign", "story_id": "another-story"}]
    names = ("raw500", "raw800", "raw1200", "light800")
    representations = {name: items for name in names}
    representations["queries"] = run.inputs["queries"]
    vectors = {name: np.ones((3, 1024), dtype=np.float32) for name in names}
    vectors["queries"] = np.ones((1, 1024), dtype=np.float32)
    monkeypatch.setattr(run, "vectors", lambda: (representations, vectors, False))

    rows = run.dense()

    assert len(rows) == 4
    assert all(row["candidate_ids"] == ["a", "b"] for row in rows)
    assert all(row["story_id"] == "story" for row in rows)


def test_body_budgets_can_include_evidence_ranked_after_top10(model_fixture):
    out, _, manifest = model_fixture
    manifest["configs"] = ["raw800"]
    preparation.write_json(out / "manifest.json", manifest)
    run = make_run(model_fixture)
    ids = [chunk["id"] for chunk in run.inputs["chunks"]["800"]]
    row = {"id": "q1", "story_id": "story", "length_bucket": "small", "config": "raw800",
           "candidate_ids": ids, "scores": {chunk_id: 0.8 for chunk_id in ids}, "complete": True}
    preparation.write_json(run.out / "rerank.json", {"manifest_sha256": run.manifest_sha256, "rows": [row]})

    stages = run.evaluate()[0]["stages"]

    assert len(stages["top10"]["chunk_ids"]) == 10
    assert stages["top10"]["full"] is False
    for name in ("body4k", "body8k"):
        assert len(stages[name]["chunk_ids"]) == 14
        assert stages[name]["body_chars"] == 1400
        assert stages[name]["full"] is True


def test_evaluate_rejects_missing_frozen_questions_before_scoring(model_fixture):
    out, inputs, manifest = model_fixture
    inputs["queries"].append(dict(inputs["queries"][0], id="q2"))
    gold = json.loads((out / "gold.json").read_text(encoding="utf-8"))
    gold["questions"].append(dict(gold["questions"][0], id="q2"))
    preparation.write_json(out / "inputs.json", inputs)
    preparation.write_json(out / "gold.json", gold)
    manifest["inputs_sha256"] = runner.file_sha256(out / "inputs.json")
    manifest["gold_sha256"] = runner.file_sha256(out / "gold.json")
    manifest["configs"] = ["raw800"]
    preparation.write_json(out / "manifest.json", manifest)
    run = make_run(model_fixture)
    ids = [chunk["id"] for chunk in run.inputs["chunks"]["800"]]
    row = {"id": "q1", "story_id": "story", "length_bucket": "small", "config": "raw800",
           "candidate_ids": ids, "scores": {chunk_id: 0.8 for chunk_id in ids}, "complete": True}
    preparation.write_json(out / "rerank.json", {"manifest_sha256": run.manifest_sha256, "rows": [row]})

    with pytest.raises(ValueError, match="冻结全集"):
        run.evaluate()
    assert not (out / "results.json").exists()


def test_evaluate_rejects_duplicate_same_config_question_before_scoring(model_fixture):
    out, _, manifest = model_fixture
    manifest["configs"] = ["raw800"]
    preparation.write_json(out / "manifest.json", manifest)
    run = make_run(model_fixture)
    ids = [chunk["id"] for chunk in run.inputs["chunks"]["800"]]
    row = {"id": "q1", "story_id": "story", "length_bucket": "small", "config": "raw800",
           "candidate_ids": ids, "scores": {chunk_id: 0.8 for chunk_id in ids}, "complete": True}
    preparation.write_json(out / "rerank.json", {"manifest_sha256": run.manifest_sha256, "rows": [row, row]})

    with pytest.raises(ValueError, match="重复的同方案题目"):
        run.evaluate()
    assert not (out / "results.json").exists()


def test_evaluate_reports_context_macro_and_paired_cluster_deltas(model_fixture):
    out, inputs, manifest = model_fixture
    inputs["chunks"]["800"] = [
        {"id": "a-miss", "story_id": "a", "text": "未" * 5, "char_start": 0, "char_end": 5},
        {"id": "a-hit", "story_id": "a", "text": "中" * 5, "char_start": 5, "char_end": 10},
        {"id": "b-hit", "story_id": "b", "text": "中" * 5, "char_start": 0, "char_end": 5},
    ]
    inputs["queries"] = [{"id": qid, "story_id": story, "length_bucket": "small", "question": "原问题？"}
                         for qid, story in (("a1", "a"), ("a2", "a"), ("b1", "b"))]
    gold = {"questions": [dict(q, gold_evidence_sets=[[{
        "char_start": 5 if q["story_id"] == "a" else 0,
        "char_end": 10 if q["story_id"] == "a" else 5,
    }]]) for q in inputs["queries"]]}
    preparation.write_json(out / "inputs.json", inputs)
    preparation.write_json(out / "gold.json", gold)
    manifest.update(inputs_sha256=runner.file_sha256(out / "inputs.json"),
                    gold_sha256=runner.file_sha256(out / "gold.json"), configs=["raw800", "light800"], fetch_k=1)
    preparation.write_json(out / "manifest.json", manifest)
    run = make_run(model_fixture)
    rows = []
    for config in manifest["configs"]:
        for q in inputs["queries"]:
            chunk_id = "b-hit" if q["story_id"] == "b" else ("a-miss" if config == "raw800" else "a-hit")
            rows.append({key: q[key] for key in ("id", "story_id", "length_bucket")} | {
                "config": config, "candidate_ids": [chunk_id], "scores": {chunk_id: 0.8}, "complete": True,
            })
    preparation.write_json(out / "rerank.json", {"manifest_sha256": run.manifest_sha256, "rows": rows})

    run.evaluate()
    result = json.loads((out / "results.json").read_text(encoding="utf-8"))

    # a 上下文有两题、b 只有一题；宏平均必须给两个上下文相同权重。
    base = result["summaries"]["raw800"]["all"]["body8k"]["coverage"]
    assert base["micro"] == pytest.approx(1 / 3)
    assert base["macro"] == pytest.approx(1 / 2)
    for comparison in result["comparisons"]["light800"]:
        assert comparison["questions"] == 3
        assert comparison["contexts"] == 2
        assert comparison["micro_delta"] == pytest.approx(2 / 3)
        assert comparison["macro_delta"] == pytest.approx(1 / 2)
        assert comparison["contexts_by_length_bucket"] == {"small": 2}


def test_interrupted_rerank_batch_restores_all_pairs_without_resending(model_fixture):
    run = make_run(model_fixture, approved=True)
    query = "官方问题"
    chunks = [{"id": "c1", "text": "原文甲"}, {"id": "c2", "text": "原文乙"}]
    endpoint, model = run.manifest["endpoints"]["rerank"], run.manifest["models"]["rerank"]
    pair_keys = [runner.rerank_key(endpoint, model, query, chunk["text"]) for chunk in chunks]
    batch_key = runner.digest([endpoint, model, query, pair_keys])
    batch_path = run.cache / "rerank" / (batch_key + ".json")
    run.ledger.begin("rerank", batch_key, 14, 2, batch_path)
    preparation.write_json(batch_path, {"cache_key": batch_key, "pairs": [
        {"cache_key": key, "score": score} for key, score in zip(pair_keys, (0.3, 0.7), strict=False)
    ]})

    # 模拟批缓存已写成但成对缓存尚未写入即中断。
    run.ledger.reconcile(run.validate_attempt_cache)
    assert run.rerank_scores(query, chunks) == {"c1": 0.3, "c2": 0.7}
    assert run.ledger.totals()["rerank_requests"] == 1
    assert run.ledger.record["attempts"][0]["status"] == "recovered"
    assert run.new_requests == 0


@pytest.mark.parametrize("failures,winerror", [(1, 5), (2, 32), (6, 5)])
def test_atomic_json_replace_recovers_from_transient_windows_sharing_errors(tmp_path, monkeypatch, failures, winerror):
    target = tmp_path / "record.json"
    target.write_text('{"old":true}', encoding="utf-8")
    real_replace = runner.Path.replace
    calls, sleeps = [], []

    def replace_with_transient_conflict(path, destination):
        calls.append(1)
        if len(calls) <= failures:
            assert target.read_text(encoding="utf-8") == '{"old":true}'
            error = PermissionError(errno.EACCES, "模拟Windows文件共享冲突")
            error.winerror = winerror
            raise error
        return real_replace(path, destination)

    monkeypatch.setattr(runner.Path, "replace", replace_with_transient_conflict)
    monkeypatch.setattr(runner.time, "sleep", sleeps.append)
    payload = {"status": "完整新记录", "rows": [{"id": 1}, {"id": 2}]}

    runner.write_json(target, payload)

    assert json.loads(target.read_text(encoding="utf-8")) == payload
    assert len(calls) == failures + 1
    assert len(sleeps) == failures
    assert not target.with_suffix(".json.tmp").exists()


def test_atomic_json_replace_does_not_retry_unrelated_oserror(tmp_path, monkeypatch):
    target = tmp_path / "record.json"
    old = '{"status":"完整旧记录"}'
    target.write_text(old, encoding="utf-8")
    calls, sleeps = [], []

    def unrelated_error(path, destination):
        calls.append(1)
        raise OSError(errno.EINVAL, "模拟无效替换参数")

    monkeypatch.setattr(runner.Path, "replace", unrelated_error)
    monkeypatch.setattr(runner.time, "sleep", sleeps.append)

    with pytest.raises(OSError) as captured:
        runner.write_json(target, {"status": "新记录"})

    assert captured.value.errno == errno.EINVAL
    assert len(calls) == 1
    assert sleeps == []
    assert target.read_text(encoding="utf-8") == old


@pytest.mark.parametrize("winerror", [None, 87])
def test_atomic_json_replace_does_not_retry_other_permission_errors(tmp_path, monkeypatch, winerror):
    target = tmp_path / "record.json"
    old = '{"status":"完整旧记录"}'
    target.write_text(old, encoding="utf-8")
    calls, sleeps = [], []

    def denied_for_other_reason(path, destination):
        calls.append(1)
        error = PermissionError(errno.EACCES, "模拟非共享冲突的权限错误")
        if winerror is not None:
            error.winerror = winerror
        raise error

    monkeypatch.setattr(runner.Path, "replace", denied_for_other_reason)
    monkeypatch.setattr(runner.time, "sleep", sleeps.append)

    with pytest.raises(PermissionError):
        runner.write_json(target, {"status": "新记录"})

    assert len(calls) == 1
    assert sleeps == []
    assert target.read_text(encoding="utf-8") == old


def test_persistent_atomic_replace_conflict_preserves_ledger_and_never_calls_api(model_fixture, monkeypatch):
    run = make_run(model_fixture, approved=True)
    ledger_path = run.out / "attempts.json"
    preparation.write_json(ledger_path, run.ledger.record)
    old = ledger_path.read_bytes()
    replace_calls, sleeps, api_calls = [], [], []

    def persistent_conflict(path, destination):
        replace_calls.append(1)
        error = PermissionError(errno.EACCES, "模拟持续Windows文件共享冲突")
        error.winerror = 32
        raise error

    monkeypatch.setattr(runner.Path, "replace", persistent_conflict)
    monkeypatch.setattr(runner.time, "sleep", sleeps.append)

    with pytest.raises(PermissionError):
        run.request("embedding", "not-sent", 10, 1, run.cache / "absent.npz", lambda: api_calls.append(1))

    assert 6 < len(replace_calls) <= 60
    assert len(sleeps) == len(replace_calls) - 1
    assert sum(sleeps) <= 15
    assert ledger_path.read_bytes() == old
    assert json.loads(ledger_path.read_text(encoding="utf-8"))["attempts"] == []
    assert api_calls == []
    assert run.new_requests == 0
    # 内存中的begin草稿不是正式额度：恢复进程只能看到未增加的完整磁盘账本。
    persisted = runner.Ledger(ledger_path, run.manifest_sha256, run.manifest["max_budget"])
    assert persisted.totals() == {}
