"""回答对照的离线授权、缓存、来源引用及失败边界；禁止真实服务请求。"""

from __future__ import annotations

import copy
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from scripts import prepare_public_story_answer_run as preparation
from scripts import run_public_story_answers as runner


@pytest.fixture(autouse=True)
def disable_project_env_loading(monkeypatch):
    """llm 包导入会初始化 client，测试必须先禁止它读取本地 .env。"""
    import env_loader
    monkeypatch.setattr(env_loader, "load_project_env", lambda *args, **kwargs: None)


@pytest.fixture
def answer_fixture(tmp_path, monkeypatch):
    """仅缩小人工语料的题数，正式 991/200 守卫另有独立拒绝测试。"""
    for module in (preparation, runner):
        monkeypatch.setattr(module, "EXPECTED_QUESTIONS", 2)
        monkeypatch.setattr(module, "EXPECTED_CONTEXTS", 2)
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    sources = {"story-a": "旅人守住了旧桥。旁边停着小船。", "story-b": "旅人守住了旧桥。远处升起了炊烟。"}
    questions = [{"id": f"q-{index}", "story_id": story, "length_bucket": "small", "question": f"问题{index}：谁守住了桥？",
                  "gold_answer": "秘密评分答案", "gold_answers": ["秘密评分答案"], "gold_evidence": "秘密评分证据"}
                 for index, story in enumerate(sources)]
    rows = []
    for question in questions:
        for config, mode, budget in [("raw800", "neighbors", 8000), ("raw1200", "dedup", 8000),
                                     ("raw1200", "dedup", 12000), ("raw1200", "dedup", 16000)]:
            rows.append({key: question[key] for key in ("id", "story_id", "length_bucket")} | {
                "config": config, "mode": mode, "budget": budget, "actual_body_chars": 8,
                "segments": [{"char_start": 0, "char_end": 8, "member_ids": ["core"]}],
            })
    contexts = {"complete": True, "candidate": {"config": "raw1200", "mode": "dedup"},
                "source_manifest_sha256": "人工来源摘要", "sources": sources, "rows": rows}
    context_path, gold_path, out = tmp_path / "contexts.json", tmp_path / "gold-source.json", tmp_path / "answers"
    preparation.write_json(context_path, contexts)
    preparation.write_json(gold_path, {"questions": questions})
    return context_path, gold_path, out, contexts


def freeze_run(answer_fixture, *, approved=False, limit=None):
    context_path, gold_path, out, _ = answer_fixture
    preparation.freeze(context_path, out, gold_path)
    sha = preparation.file_sha256(out / "manifest.json") if approved else None
    return runner.AnswerRun(out, approved_manifest_sha256=sha, limit=limit)


def model_output():
    return json.dumps({"is_related": True, "answer": "旅人守住了桥。", "reason": "提供的原文明确说明。",
                       "evidence_quotes": ["旅人守住了旧桥。"], "premise_status": "supported",
                       "premise_correction": "", "answer_mode": "direct"}, ensure_ascii=False)


def mock_answer_service(monkeypatch, *, fail=False):
    calls, client_options = [], []

    def create(**kwargs):
        calls.append(kwargs)
        if fail:
            raise TimeoutError("模拟官方服务超时")
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=model_output()))],
                               usage=SimpleNamespace(model_dump=lambda: {"prompt_tokens": 10, "completion_tokens": 5}))

    class FakeOpenAI:
        def __init__(self, **kwargs):
            client_options.append(kwargs)
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    openai = ModuleType("openai")
    openai.OpenAI = FakeOpenAI
    httpx = ModuleType("httpx")
    httpx.Client = lambda **kwargs: SimpleNamespace(options=kwargs)
    client = ModuleType("llm.client")
    client.deepseek_api_key = lambda: "offline-test-placeholder"
    for module in (openai, httpx, client):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return calls, client_options


def test_freeze_keeps_gold_answers_out_of_every_request_and_deduplicates_identical_variants(answer_fixture):
    run = freeze_run(answer_fixture)

    assert len(run.rows) == 8
    assert run.manifest["unique_payloads"] == 2
    assert run.manifest["max_requests"] == 2
    serialized = json.dumps(run.rows, ensure_ascii=False)
    assert "秘密评分答案" not in serialized
    assert "秘密评分证据" not in serialized
    assert all("gold_answer" not in row and "gold_evidence" not in row for row in run.rows)
    assert run.manifest["embedding_requests"] == run.manifest["rerank_requests"] == 0


def test_partial_contexts_cannot_prepare_frozen_answer_inputs(answer_fixture):
    context_path, gold_path, out, contexts = answer_fixture
    contexts["complete"] = False
    preparation.write_json(context_path, contexts)

    with pytest.raises(ValueError, match="未完整完成"):
        preparation.freeze(context_path, out, gold_path)
    assert not (out / "manifest.json").exists()


def test_missing_variant_question_and_default_official_population_are_rejected(answer_fixture, monkeypatch):
    context_path, gold_path, out, contexts = answer_fixture
    contexts["rows"].pop()
    preparation.write_json(context_path, contexts)
    with pytest.raises(ValueError, match="全部同一题目"):
        preparation.freeze(context_path, out, gold_path)
    monkeypatch.setattr(preparation, "EXPECTED_QUESTIONS", 991)
    with pytest.raises(ValueError, match="991"):
        preparation.freeze(context_path, out, gold_path)


def test_ranked_disjoint_segments_need_not_be_in_source_chronological_order():
    sources = {"story": "先出现的原文。后出现的原文。"}
    row = {"story_id": "story", "mode": "dedup", "budget": 100, "actual_body_chars": 6,
           "segments": [{"char_start": 8, "char_end": 11}, {"char_start": 0, "char_end": 3}]}

    assert preparation.validate_segments(row, sources) == [sources["story"][8:11], sources["story"][0:3]]
    row["segments"] = [{"char_start": 0, "char_end": 4}, {"char_start": 3, "char_end": 5}]
    with pytest.raises(ValueError):
        preparation.validate_segments(row, sources)


def test_default_answers_reads_only_cache_and_never_creates_api_client(answer_fixture, monkeypatch):
    run = freeze_run(answer_fixture)
    monkeypatch.setattr(run, "request", lambda item: pytest.fail("默认只读缓存进入API分支"))

    result = run.answers()

    assert result["complete"] is False
    assert result["new_requests"] == 0
    assert result["missing_unique"] == 2
    assert not run.ledger_path.exists()
    assert not run.cache.exists()
    assert not (run.out / "answers.json").exists()


def test_wrong_manifest_approval_and_modified_inputs_are_rejected(answer_fixture):
    run = freeze_run(answer_fixture)
    with pytest.raises(ValueError, match="授权清单摘要"):
        runner.AnswerRun(run.out, approved_manifest_sha256="0" * 64)
    inputs_path = run.out / "inputs.json"
    inputs = json.loads(inputs_path.read_text(encoding="utf-8"))
    inputs["rows"][0]["question"] = "擅自修改的问题"
    preparation.write_json(inputs_path, inputs)
    with pytest.raises(ValueError, match="文件摘要"):
        runner.AnswerRun(run.out)


def test_answer_executor_rejects_unofficial_endpoint_even_with_matching_approval(answer_fixture):
    run = freeze_run(answer_fixture)
    manifest_path = run.out / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["endpoint"] = "https://opencode.example/v1"
    preparation.write_json(manifest_path, manifest)

    with pytest.raises(ValueError, match="目的地"):
        runner.AnswerRun(run.out, approved_manifest_sha256=preparation.file_sha256(manifest_path))
    assert not run.ledger_path.exists()


def test_successful_calls_use_frozen_payloads_and_repeated_cache_costs_nothing(answer_fixture, monkeypatch):
    run = freeze_run(answer_fixture, approved=True)
    calls, options = mock_answer_service(monkeypatch)

    first = run.answers()
    second = run.answers()

    assert first["complete"] is second["complete"] is True
    assert len(calls) == 2
    assert len(run.ledger["attempts"]) == 2
    assert len(first["rows"]) == len(second["rows"]) == 8
    assert all(option["max_retries"] == 0 and option["base_url"] == preparation.ENDPOINT for option in options)
    assert all(option["http_client"].options["follow_redirects"] is False for option in options)
    assert all("秘密评分" not in json.dumps(call["messages"], ensure_ascii=False) for call in calls)
    assert all(call["model"] == preparation.MODEL and call["max_tokens"] == 2048 for call in calls)


def test_failed_answer_stops_after_one_attempt_and_cannot_retry_or_continue(answer_fixture, monkeypatch):
    run = freeze_run(answer_fixture, approved=True)
    calls, _ = mock_answer_service(monkeypatch, fail=True)

    for _ in range(2):
        with pytest.raises(RuntimeError):
            run.answers()

    assert len(calls) == 1
    assert run.new_requests == 1
    assert len(run.ledger["attempts"]) == 1
    assert run.ledger["attempts"][0]["status"] == "failed"


def test_request_limit_and_budget_stop_before_second_api_request(answer_fixture, monkeypatch):
    run = freeze_run(answer_fixture, approved=True, limit=1)
    calls, _ = mock_answer_service(monkeypatch)

    result = run.answers()

    assert len(calls) == 1
    assert result["complete"] is False
    assert result["missing_unique"] == 1
    uncached = next(row for row in run.rows if row["cache_key"] != run.ledger["attempts"][0]["cache_key"])
    run.manifest["max_input_chars"] = run.ledger["attempts"][0]["input_chars"]
    with pytest.raises(RuntimeError, match="超过冻结"):
        run.request(uncached)
    assert len(calls) == 1


def test_quotes_are_mapped_to_valid_source_coordinates_and_cannot_bridge_segments(answer_fixture):
    run = freeze_run(answer_fixture)
    item = run.rows[0]

    parsed = runner.parse_response(model_output(), item)

    assert parsed["source_locations_valid"] is True
    assert parsed["quote_locations"][0]["locations"] == [{"story_id": item["story_id"], "char_start": 0, "char_end": 8}]
    disconnected = copy.deepcopy(item)
    disconnected["segments"] = [{"char_start": 0, "char_end": 3, "text": "旅人守"},
                                {"char_start": 5, "char_end": 8, "text": "旧桥。"}]
    assert runner.quote_locations({"evidence_quotes": ["旅人守旧桥。"]}, disconnected)[0]["locations"] == []


@pytest.mark.parametrize("method", ["score", "export"])
def test_scoring_and_blind_export_require_complete_cache_and_never_send_requests(answer_fixture, monkeypatch, method):
    run = freeze_run(answer_fixture, approved=True)
    monkeypatch.setattr(run, "request", lambda item: pytest.fail("评分或盲审导出补发API"))

    with pytest.raises(RuntimeError, match="尚未完整"):
        getattr(run, method)()

    assert run.new_requests == 0
    assert not (run.out / "automatic_scores.json").exists()
    assert not (run.out / "blind_review.json").exists()
    assert not run.ledger_path.exists()


def test_complete_blind_export_removes_chunk_ids_and_variant_identifiers(answer_fixture, monkeypatch):
    run = freeze_run(answer_fixture, approved=True)
    calls, _ = mock_answer_service(monkeypatch)
    assert run.answers()["complete"] is True

    exported = run.export()
    blind = json.loads((run.out / "blind_review.json").read_text(encoding="utf-8"))

    assert exported == {"exported": 8, "primary_scored": False}
    assert len(calls) == 2
    assert len(blind["items"]) == 8
    for item in blind["items"]:
        assert not {"config", "cache_key", "source_config", "source_mode", "budget"}.intersection(item)
        assert all(set(segment) <= {"char_start", "char_end", "text"} for segment in item["segments"])
        assert item["review"]["core_correct"] is None
        assert item["review"]["core_supported"] is None


def test_delivered_f1_and_raw_model_diagnostic_score_use_different_answers(answer_fixture, monkeypatch):
    run = freeze_run(answer_fixture)
    gold = run.gold[0]["gold_answer"]
    delivered = "【低可信度 / 需核对证据】\n" + gold
    complete = {"rows": [{"id": item["id"], "config": item["config"], "model_answer": gold,
                          "response": {"answer": delivered, "is_blocked": True}, "source_locations_valid": True}
                         for item in run.rows]}
    monkeypatch.setattr(run, "complete_answers", lambda: complete)
    scored_predictions = []
    official_score = runner.qa_f1_zh_score

    def routing_score(prediction, reference):
        # 保留官方分词评分，同时记录传入对象，防把原模型得分冒充交付得分。
        scored_predictions.append(prediction)
        return official_score(prediction, reference)

    monkeypatch.setattr(runner, "qa_f1_zh_score", routing_score)

    result = run.score()

    assert result["primary"] is None
    assert all(row["qa_f1"] == 0.0 and row["raw_model_qa_f1"] == 1.0 for row in result["rows"])
    assert all(row["qa_f1_percent"] == 0.0 and row["raw_model_qa_f1_percent"] == 100.0
               for row in result["secondary"].values())
    assert scored_predictions.count(delivered) == scored_predictions.count(gold) == 8


@pytest.mark.parametrize("answer_mode,is_blocked,expected", [
    ("direct", False, False), ("direct", True, True), ("insufficient", False, True),
])
def test_empty_quotes_do_not_validate_unblocked_positive_answer(answer_fixture, monkeypatch, answer_mode, is_blocked, expected):
    run = freeze_run(answer_fixture)
    _, validation = runner.grounding_modules()
    # 独立检验来源标记，防上游grounding意外放行空引文时退回all([])=True。
    monkeypatch.setattr(validation, "enforce_grounding", lambda parsed, *args, **kwargs: parsed)
    payload = json.loads(model_output())
    payload.update(evidence_quotes=[], answer_mode=answer_mode, is_blocked=is_blocked)

    parsed = runner.parse_response(json.dumps(payload, ensure_ascii=False), run.rows[0])

    assert parsed["source_locations_valid"] is expected


def test_quote_joined_across_disconnected_sources_is_not_valid_source_evidence(answer_fixture):
    run = freeze_run(answer_fixture)
    item = copy.deepcopy(run.rows[0])
    item["segments"] = [{"char_start": 0, "char_end": 3, "text": "旅人守"},
                        {"char_start": 5, "char_end": 8, "text": "旧桥。"}]
    item["messages"] = [{"role": "user", "content": "[Internal References]\n旅人守\n\n旧桥。\n[User Question]\n谁守桥？"}]
    payload = json.loads(model_output())
    payload["evidence_quotes"] = ["旅人守旧桥。"]

    parsed = runner.parse_response(json.dumps(payload, ensure_ascii=False), item)

    assert parsed["quote_locations"][0]["locations"] == []
    assert parsed["source_locations_valid"] is False
    assert parsed["model_answer"] == payload["answer"]


def test_identical_messages_share_cache_but_quotes_follow_each_logical_source_position(answer_fixture, monkeypatch):
    context_path, _, _, contexts = answer_fixture
    contexts["sources"] = {story: "旅人守住了旧桥。" * 2 + "尾声" for story in contexts["sources"]}
    for row in contexts["rows"]:
        if row["config"] != "raw800":
            row["segments"] = [{"char_start": 8, "char_end": 16, "member_ids": ["second-position"]}]
    preparation.write_json(context_path, contexts)
    run = freeze_run(answer_fixture, approved=True)
    calls, _ = mock_answer_service(monkeypatch)

    first, second = run.answers(), run.answers()

    assert len(calls) == run.manifest["unique_payloads"] == 2
    for result in (first, second):
        assert result["complete"] is True
        for row in result["rows"]:
            expected_start = 0 if row["config"] == "baseline8k" else 8
            assert row["quote_locations"][0]["locations"][0]["char_start"] == expected_start
            assert row["quote_locations"][0]["locations"][0]["char_end"] == expected_start + 8
