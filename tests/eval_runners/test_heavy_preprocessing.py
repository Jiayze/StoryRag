"""独立索引对照的证据、预算、泄漏和统计边界；不调用真实模型或 API。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval" / "runners"))
import evaluate_heavy_preprocessing as heavy


def test_quotes_must_belong_to_source_not_neighbor_and_parent_id_is_trusted():
    item = {"book": "测试", "source_chunk_id": "real", "source": "哈利把那把旧钥匙放进了右侧的口袋。",
            "before": "赫敏用一根绳索把门牢牢地锁了起来。"}
    output = {"facts": [{"text": "哈利把钥匙放进口袋。", "evidence": item["source"], "source_chunk_id": "fake"}],
              "questions": [{"text": "赫敏怎么锁门？", "evidence": item["before"]}]}
    entries, rejected = heavy.validate_entries(item, output)
    assert len(entries) == 1 and entries[0]["source_chunk_id"] == "real" and rejected == 1
    assert item["source"][entries[0]["source_start"]:entries[0]["source_end"]] == entries[0]["evidence"]


@pytest.mark.parametrize("output", [[], {"facts": {}, "questions": []}, {"facts": [], "questions": [{}] * 3}])
def test_malformed_or_unbounded_output_is_rejected(output):
    with pytest.raises(ValueError):
        heavy.validate_entries({"source": "正文"}, output)


def test_duplicate_and_unanchored_entries_are_not_indexed():
    item = {"book": "测试", "source_chunk_id": "real", "source": "哈利把那把旧钥匙放进了右侧的口袋。"}
    good = {"text": "哈利如何保存钥匙？", "evidence": item["source"]}
    entries, rejected = heavy.validate_entries(item, {"facts": [], "questions": [good, good]})
    assert len(entries) == 1 and rejected == 1


def test_generation_cache_separates_prompt_model_endpoint_and_source(monkeypatch):
    item = {"source": "原文"}
    key = heavy.generation_key(item, "endpoint", "model")
    assert key != heavy.generation_key(item, "other", "model")
    assert key != heavy.generation_key(item, "endpoint", "other")
    assert key != heavy.generation_key({"source": "不同原文"}, "endpoint", "model")
    monkeypatch.setattr(heavy, "PROMPT", "修改后的提示")
    assert key != heavy.generation_key(item, "endpoint", "model")


def test_generation_inputs_exclude_gold_and_enrichment_and_keep_neighbors_in_chapter():
    raw = "甲" * 300 + "哈利把那把旧钥匙放进了右侧的口袋。" + "乙" * 300
    text = raw[300:-300]
    chapter = {"chapter_id": "chapter", "text": raw, "summary": "包含测试答案的摘要"}
    payload = {"corpus": "测试", "ids": ["chunk"], "documents": [text], "questions": [{"question": "评测问题"}],
               "metadatas": [{"chapter_id": "chapter", "chapter": "标题", "compact_start": 300,
                              "compact_end": 300 + len(text), "gold_evidence": "评测证据", "persons": "错误人物"}]}
    item = heavy.inputs_for(payload, [chapter])[0]
    assert set(item) == {"source_chunk_id", "book", "chapter", "before", "source", "after"}
    assert item["source"] == text and item["before"] == "甲" * 200 and item["after"] == "乙" * 200
    with pytest.raises(ValueError):
        heavy.inputs_for(payload | {"documents": ["无法对应章节的文本"]}, [chapter])


def test_blend_deduplicates_before_budget_and_fills_with_raw_candidates():
    raw = [f"r{i}" for i in range(56)]
    result = heavy.blend_sources(raw, [["r0"] * 20 + ["new1", "new1"], ["new1", "new2"]])
    assert result[:40] == raw[:40]
    assert len(result) == len(set(result)) == 56
    assert result[40:42] == ["new1", "new2"]
    assert heavy.blend_sources(raw, [raw[:40]]) == raw


def test_blend_never_increases_candidate_budget():
    raw = [f"r{i}" for i in range(56)]
    result = heavy.blend_sources(raw, [[f"a{i}" for i in range(100)], [f"b{i}" for i in range(100)]])
    assert len(result) == 56 and result[40:44] == ["a0", "b0", "a1", "b1"]


def test_index_respects_scope_returns_original_and_uses_original_cosine():
    ids = [f"r{i}" for i in range(60)]
    docs = [f"原文{i}" for i in range(60)]
    vectors = np.array([[1.0, i / 60] for i in range(60)])
    payload = {"ids": ids, "documents": docs, "metadatas": [{"chunk_id": i} for i in ids], "embeddings": vectors}
    calls = []

    def get(**kwargs):
        calls.append(kwargs)
        return {"ids": ids}

    db = SimpleNamespace(_collection=SimpleNamespace(get=get))
    entries = [{"kind": "facts", "source_chunk_id": "r59", "text": "生成句"},
               {"kind": "facts", "source_chunk_id": "outside", "text": "另一卷"}]
    search = heavy.indexed_search(payload, db, entries, np.array([[1, 0], [1, 0]]), ("facts",))
    found = search(db, [1, 0], k=56, filter={"volume_index": 2})
    document, distance = next((d, s) for d, s in found if d.id == "r59")
    assert len(found) == 56 and document.page_content == "原文59"
    assert distance == pytest.approx(1 - heavy.unit(vectors)[59, 0])
    assert all(d.id != "outside" for d, _ in found)
    assert all(call["where"] == {"volume_index": 2} for call in calls)


def test_full_evidence_requires_all_cross_chunk_spans():
    payload = {"ids": ["a", "b"], "metadatas": [{"doc_id": "d", "char_start": 0, "char_end": 10},
                                                  {"doc_id": "d", "char_start": 10, "char_end": 20}]}
    spans = {"q": [("d", 5, 15)]}
    assert heavy.full_evidence_scores({"q": {"final_output": {"chunk_ids": ["a", "b"]}}}, spans, payload) == {"q": 0.5}
    assert heavy.full_evidence_scores({"q": {"final_output": {"chunk_ids": ["a"]}}}, spans, payload) == {"q": 0.0}


def test_paired_macro_is_not_dominated_by_larger_book():
    base = {"small": {"q": 0.0}, "large": {str(i): 0.0 for i in range(40)}}
    changed = {"small": {"q": 0.2}, "large": {str(i): 0.0 for i in range(40)}}
    result = heavy.paired_summary(base, changed)
    assert result["macro_delta"] == pytest.approx(0.1)
    assert result["improved"] == 1 and result["unchanged"] == 40


def test_noise_or_tiny_gain_does_not_pass_stop_rule():
    base = {"book": {"a": 0.5, "b": 0.5, "c": 0.5, "d": 0.5}}
    changed = {"book": {"a": 1.0, "b": 0.0, "c": 0.6, "d": 0.5}}
    result = heavy.paired_summary(base, changed)
    assert result["corrected_ci"][0] < 0 < result["corrected_ci"][1]
    assert not result["clear_mrr_gain"]
    tiny = {"book": {k: v + 0.01 for k, v in base["book"].items()}}
    assert not heavy.paired_summary(base, tiny)["clear_mrr_gain"]


def test_paired_comparison_refuses_missing_questions():
    with pytest.raises(ValueError):
        heavy.paired_summary({"book": {"a": 1.0}}, {"book": {"b": 1.0}})


def test_partial_or_different_generation_cannot_be_treated_as_valid_experiment(tmp_path, monkeypatch):
    monkeypatch.setattr(heavy, "OUT", tmp_path)
    prepared = {"manifest": {"test": "current"}, "inputs": [{"source_chunk_id": "a"}, {"source_chunk_id": "b"}],
                "books": [{"payload": {"corpus": "测试", "ids": ["a", "b"]}}]}
    generated = {"manifest_sha256": heavy.digest(prepared["manifest"]), "quality": {"sources": 1,
                  "format_gate_passed": True}, "records": [{"source_chunk_id": "a", "entries": []}]}
    heavy.write_json(tmp_path / "generation.json", generated)
    with pytest.raises(ValueError, match="生成不完整"):
        heavy.evaluate(prepared)
    generated["manifest_sha256"] = "different"
    generated["quality"]["sources"] = 2
    generated["records"].append({"source_chunk_id": "b", "entries": []})
    heavy.write_json(tmp_path / "generation.json", generated)
    with pytest.raises(ValueError, match="生成不完整"):
        heavy.evaluate(prepared)


def test_local_baseline_restores_network_and_search_hooks_on_failure(monkeypatch):
    from retrieval import ranking, reranking, vectorstore

    request, search = reranking._request_batch, ranking.similarity_search_with_score_by_embedding
    monkeypatch.setattr(heavy.LocalEncoder, "encode", lambda _self, texts: np.ones((len(texts), 2)))
    monkeypatch.setattr(heavy, "plans_for", lambda *_, **_kwargs: {"q": SimpleNamespace(retrieval_query="查询")})
    monkeypatch.setattr(heavy, "make_db", lambda _: SimpleNamespace())
    monkeypatch.setattr(heavy, "indexed_search", lambda *_: lambda *_args, **_kwargs: [])
    closed = []
    monkeypatch.setattr(vectorstore, "close_vector_db", lambda db: closed.append(db))

    def fail(*_args, **_kwargs):
        # 缓存缺失也只返回缺失分，不能触发原始 HTTP 方法。
        assert reranking._request_batch("查询", ["原文"]) == [None]
        raise RuntimeError("本地测试故意中断")

    monkeypatch.setattr(heavy, "evaluate_config", fail)
    payload = {"corpus": "测试", "ids": ["a"], "documents": ["原文"], "metadatas": [{"chunk_id": "a"}]}
    with pytest.raises(RuntimeError, match="故意中断"):
        heavy.evaluate({"books": [{"payload": payload, "questions": [{"id": "q"}], "spans": {}}]}, baseline_only=True)
    assert len(closed) == 1
    assert reranking._request_batch is request and ranking.similarity_search_with_score_by_embedding is search
    reranking.reset_stats()


@pytest.mark.parametrize("fail", [False, True])
def test_generation_smoke_caps_output_disables_retries_and_reuses_calls(tmp_path, monkeypatch, fail):
    from llm import client
    from preprocessing import enrichment

    monkeypatch.setattr(heavy, "OUT", tmp_path / "out")
    monkeypatch.setattr(heavy, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(client, "deepseek_api_base", lambda: "https://approved.example/v1")
    monkeypatch.setattr(enrichment, "deepseek_preprocess_model", lambda: "model")
    calls, options = [], []

    def completion(**kwargs):
        calls.append(kwargs)
        item = json.loads(kwargs["messages"][-1]["content"])
        ledger = heavy.CACHE / "generation" / f"{heavy.generation_key(item, 'https://approved.example/v1', 'model')}.json"
        assert json.loads(ledger.read_text(encoding="utf-8"))["error"] == "IncompleteRequest"
        if fail and item["source_chunk_id"].endswith("-0"):
            exc = RuntimeError("模拟服务失败，必须停止继续发送后续批次")
            exc.body = {"message": "fake-secret 被服务拒绝"}
            exc.status_code = 403
            raise exc
        output = {"facts": [{"text": "哈利把钥匙放进口袋。", "evidence": item["source"]}],
                  "questions": [{"text": "哈利把钥匙放在哪里？", "evidence": item["source"]}]}
        return SimpleNamespace(usage=SimpleNamespace(model_dump=lambda: {"prompt_tokens": 10, "completion_tokens": 20}),
                               choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(output)), finish_reason="stop")])

    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=completion)),
                           close=lambda: None, api_key="fake-secret")

    def with_options(**kwargs):
        options.append(kwargs)
        return fake

    monkeypatch.setattr(client, "create_deepseek_client", lambda: SimpleNamespace(with_options=with_options))
    items = [{"book": book, "source_chunk_id": f"{book}-{i}", "source": "哈利把那把旧钥匙放进了右侧的口袋。"}
             for book in heavy.BOOKS for i in range(5)]
    manifest = {"endpoint": "https://approved.example/v1", "model": "model", "input_sha256": heavy.digest(items),
                "prompt_sha256": heavy.digest(heavy.PROMPT)}
    prepared = {"inputs": items, "manifest": manifest, "questions": ["这道评测题不能进入提示"]}
    heavy.generate(prepared, smoke=True)
    expected = 4 if fail else 8
    assert len(calls) == expected and options == [{"max_retries": 0}]
    assert all(c["max_tokens"] == heavy.MAX_OUTPUT and c["model"] == "model" for c in calls)
    assert all("评测题" not in c["messages"][-1]["content"] for c in calls)
    heavy.generate(prepared, smoke=True)
    result = json.loads((heavy.OUT / "smoke.json").read_text(encoding="utf-8"))
    assert len(calls) == expected and result["quality"]["new_requests"] == 0
    assert result["quality"]["cache_hits"] == expected
    assert result["quality"]["requests_without_usage"] == int(fail)
    assert result["quality"]["format_gate_passed"] is (not fail)
    if fail:
        error_record = next(r for r in result["records"] if r.get("error"))
        assert error_record["http_status"] == 403
        assert "fake-secret" not in error_record["error_detail"] and "[REDACTED]" in error_record["error_detail"]
    assert all(c["reasoning_effort"] == "none" for c in calls)
    if not fail:
        heavy.generate(prepared, only_book=heavy.BOOKS[0])
        scoped = json.loads((heavy.OUT / "generation.json").read_text(encoding="utf-8"))
        assert scoped["quality"]["sources"] == scoped["quality"]["expected_sources"] == 5
        assert {r["book"] for r in scoped["records"]} == {heavy.BOOKS[0]}
        assert len(calls) == 9


def test_generation_old_service_attempts_count_toward_shared_budget(tmp_path, monkeypatch):
    from llm import client
    from preprocessing import enrichment

    monkeypatch.setattr(heavy, "CACHE", tmp_path)
    monkeypatch.setattr(client, "deepseek_api_base", lambda: "https://api.deepseek.com")
    monkeypatch.setattr(enrichment, "deepseek_preprocess_model", lambda: "deepseek-flash")
    heavy.write_json(tmp_path / "generation/old-service-1.json", {"error": "PermissionDeniedError"})
    heavy.write_json(tmp_path / "generation/old-service-2.json", {"error": "PermissionDeniedError"})
    items = [{"book": b, "source_chunk_id": b, "source": "原文"} for b in heavy.BOOKS]
    manifest = {"endpoint": "https://api.deepseek.com", "model": "deepseek-flash", "max_requests": 2,
                "input_sha256": heavy.digest(items), "prompt_sha256": heavy.digest(heavy.PROMPT)}
    with pytest.raises(ValueError, match="调用总量"):
        heavy.generate({"manifest": manifest, "inputs": items}, only_book=heavy.BOOKS[0])


@pytest.mark.parametrize("audit", [None, {"semantic_gate_passed": False},
                                  {"semantic_gate_passed": True, "manifest_sha256": "other"}])
def test_generate_cli_refuses_failed_missing_or_stale_semantic_audit(tmp_path, monkeypatch, audit):
    monkeypatch.setattr(heavy, "OUT", tmp_path)
    monkeypatch.setattr(heavy, "load_env", lambda **_: None)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["evaluate_heavy_preprocessing.py", "--phase", "generate"])
    manifest = {"test": "current"}
    heavy.write_json(tmp_path / "prepared.json", {"manifest": manifest})
    heavy.write_json(tmp_path / "smoke.json", {"manifest_sha256": heavy.digest(manifest),
                                              "quality": {"format_gate_passed": True}})
    if audit is not None:
        heavy.write_json(tmp_path / "smoke_audit.json", {"manifest_sha256": heavy.digest(manifest)} | audit)
    with pytest.raises(ValueError, match="语义核对"):
        heavy.main()


@pytest.fixture
def rerank_fill_fixture(tmp_path, monkeypatch):
    from retrieval import reranking

    monkeypatch.setattr(heavy, "OUT", tmp_path)
    monkeypatch.setattr(reranking, "rerank_api_base", lambda: "https://api.siliconflow.cn/v1")
    monkeypatch.setattr(reranking, "RERANK_CACHE_DIR", tmp_path / "scores")
    inputs = [{"book": heavy.BOOKS[0], "source": text} for text in ("原文甲", "原文乙")]
    prepared = {"inputs": inputs, "manifest": {"input_sha256": heavy.digest(inputs)}, "books": [{
        "payload": {"corpus": heavy.BOOKS[0], "documents": [i["source"] for i in inputs]},
        "questions": [{"question": "已有问题"}],
    }]}
    pairs = [{"query": "已有问题", "document": i["source"]} for i in inputs]
    heavy.write_json(tmp_path / "missing_rerank_pairs.json", pairs + pairs[:1])
    calls = []

    def request(query, documents, **kwargs):
        ledger = json.loads((tmp_path / "rerank_attempts.json").read_text(encoding="utf-8"))
        assert ledger[-1]["status"] == "pending"
        calls.append((query, documents, kwargs))
        return [0.75] * len(documents)

    monkeypatch.setattr(reranking, "_request_batch", request)
    return prepared, calls


def test_rerank_fill_deduplicates_persists_before_call_and_reuses_cache(rerank_fill_fixture):
    prepared, calls = rerank_fill_fixture
    heavy.fill_rerank(prepared)
    heavy.fill_rerank(prepared)
    assert len(calls) == 1 and calls[0][1] == ["原文甲", "原文乙"]
    assert calls[0][2]["max_retries"] == 1
    ledger = json.loads((heavy.OUT / "rerank_attempts.json").read_text(encoding="utf-8"))
    assert ledger[0]["pairs"] == 2 and ledger[0]["status"] == "complete"


@pytest.mark.parametrize("kind", ["query", "document", "endpoint", "source"])
def test_rerank_fill_rejects_outside_scope_before_any_request(rerank_fill_fixture, monkeypatch, kind):
    from retrieval import reranking

    prepared, calls = rerank_fill_fixture
    if kind == "endpoint":
        monkeypatch.setattr(reranking, "rerank_api_base", lambda: "https://other.example/v1")
    elif kind == "source":
        prepared["books"][0]["payload"]["documents"][0] = "未经审核的正文"
    else:
        pairs = [{"query": "已有问题", "document": "原文甲"}]
        pairs[0][kind] = "未经审核的输入"
        heavy.write_json(heavy.OUT / "missing_rerank_pairs.json", pairs)
    with pytest.raises(ValueError):
        heavy.fill_rerank(prepared)
    assert not calls


@pytest.mark.parametrize("entry", [
    {"pairs": 4000, "document_chars": 0, "status": "complete"},
    {"pairs": 0, "document_chars": 4_000_000, "status": "complete"},
    {"pairs": 2, "document_chars": 6, "status": "pending"},
])
def test_rerank_fill_refuses_spent_budget_and_unresolved_attempt(rerank_fill_fixture, entry):
    prepared, calls = rerank_fill_fixture
    heavy.write_json(heavy.OUT / "rerank_attempts.json", [entry])
    with pytest.raises(ValueError):
        heavy.fill_rerank(prepared)
    assert not calls


def test_rerank_fill_counts_partial_failure_retry_and_stops(rerank_fill_fixture, monkeypatch):
    from retrieval import reranking

    prepared, _ = rerank_fill_fixture
    responses = iter([[0.75, None], [None]])
    calls = []
    monkeypatch.setattr(heavy.time, "sleep", lambda _: None)

    def request(_query, documents, **_kwargs):
        calls.append(documents)
        return next(responses)

    monkeypatch.setattr(reranking, "_request_batch", request)
    with pytest.raises(RuntimeError, match="停止"):
        heavy.fill_rerank(prepared)
    assert calls == [["原文甲", "原文乙"], ["原文乙"]]
    ledger = json.loads((heavy.OUT / "rerank_attempts.json").read_text(encoding="utf-8"))
    assert sum(a["pairs"] for a in ledger) == 3
    assert sum(a["document_chars"] for a in ledger) == 9


def test_single_book_rerank_fill_uses_shared_experiment_budget(rerank_fill_fixture, monkeypatch):
    prepared, calls = rerank_fill_fixture
    root = heavy.OUT
    heavy.write_json(root / "rerank_attempts.json", [{"pairs": 4000, "document_chars": 0, "status": "complete"}])
    monkeypatch.setattr(heavy, "OUT", root / heavy.BOOKS[0])
    heavy.write_json(heavy.OUT / "missing_rerank_pairs.json", [{"query": "已有问题", "document": "原文甲"}])
    with pytest.raises(ValueError, match="预算"):
        heavy.fill_rerank(prepared)
    assert not calls and not (heavy.OUT / "rerank_attempts.json").exists()


def test_diagnosis_separates_proxy_any_hit_from_full_coverage_and_final_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(heavy, "OUT", tmp_path)
    payload = {"corpus": "测试", "ids": ["a", "b"], "metadatas": [
        {"doc_id": "d", "char_start": 0, "char_end": 10},
        {"doc_id": "d", "char_start": 10, "char_end": 20},
    ]}
    stages = {qid: {name: {"chunk_ids": ["a", "b"]} for name in (
        "merged_candidates", "rerank_input", "post_rerank", "post_filter", "final_output")}
              for qid in ("exact", "proxy")}
    stages["proxy"]["final_output"]["chunk_ids"] = ["a"]
    row = {"book": "测试", "valid": True, "metrics": {"stages": stages, "ranks": {"exact": 1, "proxy": 1}}}
    heavy.write_json(tmp_path / "baseline.json", [row])
    prepared = {"books": [{"payload": payload, "questions": [{"id": q, "question": q} for q in stages],
                           "spans": {"exact": [("d", 2, 5)], "proxy": [("d", 5, 15)]},
                           "mapping_methods": {"exact": "gold_evidence", "proxy": "source_chunk_fallback"}}]}
    heavy.diagnose_baseline(prepared)
    result = json.loads((tmp_path / "baseline_diagnosis.json").read_text(encoding="utf-8"))[0]
    assert result["groups"]["gold_evidence"]["complete_r10"] == 1.0
    assert result["groups"]["source_chunk_fallback"]["complete_r10"] == 0.0
    assert result["groups"]["source_chunk_fallback"]["any_hit_r10"] == 1.0
    assert result["details"][1]["loss"] == "最终选择"
    row["valid"] = False
    heavy.write_json(tmp_path / "baseline.json", [row])
    with pytest.raises(ValueError, match="基线缺分"):
        heavy.diagnose_baseline(prepared)


def test_semantic_ablation_keeps_original_and_rule_keywords_and_restores_relations(tmp_path, monkeypatch):
    from retrieval import ranking, vectorstore

    monkeypatch.setattr(heavy, "OUT", tmp_path)
    monkeypatch.setattr(heavy.LocalEncoder, "encode", lambda _self, texts: np.ones((len(texts), 2)))
    plans_seen, payloads = [], []

    def plans(_book, _questions, **kwargs):
        plans_seen.append(kwargs)
        return {"q": SimpleNamespace(retrieval_query="查询")}

    monkeypatch.setattr(heavy, "plans_for", plans)
    monkeypatch.setattr(heavy, "make_db", lambda payload: payloads.append(payload) or SimpleNamespace())
    monkeypatch.setattr(heavy, "indexed_search", lambda *_: lambda *_args, **_kwargs: [])
    monkeypatch.setattr(vectorstore, "close_vector_db", lambda _: None)
    original_relations = ranking.load_relation_index

    def evaluate(*_args, **_kwargs):
        assert ranking.load_relation_index() == {}
        return {"errors": {}, "rerank_stats": {}, "mrr": 1.0, "r10": 100.0,
                "stages": {"q": {"final_output": {"chunk_ids": ["a"]}}}}

    monkeypatch.setattr(heavy, "evaluate_config", evaluate)
    meta = {"chunk_id": "a", "doc_id": "d", "char_start": 0, "char_end": 10,
            "keywords": "规则关键词", "persons": "LLM人物", "chapter_summary": "LLM摘要", "llm_enriched": True}
    payload = {"corpus": "测试", "ids": ["a"], "documents": ["原文"], "metadatas": [meta]}
    prepared = {"books": [{"payload": payload, "questions": [{"id": "q"}], "spans": {"q": [("d", 0, 5)]},
                           "mapping_methods": {"q": "gold_evidence"}}]}
    heavy.evaluate(prepared, baseline_only=True, semantic_off=True)
    assert plans_seen == [{"disable_features": True}]
    assert payloads[0]["documents"] == ["原文"]
    assert payloads[0]["metadatas"][0]["keywords"] == "规则关键词"
    assert not {"persons", "chapter_summary", "llm_enriched"}.intersection(payloads[0]["metadatas"][0])
    assert meta["persons"] == "LLM人物" and ranking.load_relation_index is original_relations
    assert json.loads((tmp_path / "no_semantic.json").read_text(encoding="utf-8"))[0]["valid"]
