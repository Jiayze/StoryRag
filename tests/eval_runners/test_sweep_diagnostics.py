"""``scripts/sweep_retrieval.evaluate_config`` 的阶段诊断与失败题处理测试。

用 monkeypatch 把 ``retrieval.ranking.retrieve_context`` 换成 fake:

* 不打开真实 ``chroma_db``、不联网、不跑 embedding / cross-encoder;
* fake 像真实实现一样往 ``diagnostics`` 里写分阶段块 ID,用来验证
  ``stage_recall``(召回池阶段)与 ``final_hit``(最终 top-k)是两件事;
* 单题异常必须留在 ``n`` 的分母里并写进 ``errors`` / ``ranks``:
  靠删掉失败题把 R@k 抬高,是这类扫描脚本最隐蔽的造假方式;
* 真实 ``retrieval.reranking`` 的全局计数与网络调用同样被替身挡掉。
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "eval" / "runners"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import sweep_retrieval  # noqa: E402


def test_disabled_rerank_override_survives_parameter_normalization() -> None:
    """即使生产默认开启，基线的关闭指令也不能被归一化删除。"""
    normalized = sweep_retrieval.normalize_params({"rerank_enabled": False, "rerank_top_n": 40})
    assert normalized == {"rerank_enabled": False, "rerank_weight": 0.0}


def test_zero_rerank_weight_disables_model_after_normalization() -> None:
    normalized = sweep_retrieval.normalize_params({"rerank_enabled": True, "rerank_weight": 0.0})
    assert normalized == {"rerank_enabled": False, "rerank_weight": 0.0}

ZERO_STATS = {"requests": 0, "retries": 0, "failed_batches": 0, "missing_scores": 0}


class _FakeItem:
    """只保留 evaluate_config 会读的字段:document.metadata["chunk_id"]。"""

    def __init__(self, chunk_id: str) -> None:
        self.document = SimpleNamespace(metadata={"chunk_id": chunk_id})


class _RetrievalStub:
    """按题目返回预设候选 / 抛预设异常,并像真实实现那样写 diagnostics。"""

    def __init__(self, outcomes: dict[str, dict]) -> None:
        self.outcomes = outcomes
        self.calls: list[dict] = []

    def __call__(self, db, question, **kwargs):
        self.calls.append({"db": db, "question": question, **kwargs})
        outcome = self.outcomes[question]
        diagnostics = kwargs["diagnostics"]
        for stage, ids in outcome.get("diagnostics", {}).items():
            diagnostics[stage] = list(ids)
        error = outcome.get("error")
        if error is not None:
            # 真实实现也可能在抛错前写了部分诊断;这些残缺数据不该进 stage_records
            raise error
        return SimpleNamespace(chunks=[_FakeItem(chunk_id) for chunk_id in outcome["chunks"]])


class _FakeRerankStats:
    """重排计数的替身:不碰 ``retrieval.reranking`` 的真实全局状态,也不发请求。"""

    def __init__(self, values: dict[str, int] | None = None, *, resettable: bool = True) -> None:
        self._values = dict(ZERO_STATS | (values or {}))
        self._resettable = resettable
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1
        if self._resettable:
            self._values = dict(ZERO_STATS)

    def snapshot(self) -> dict[str, int]:
        return dict(self._values)


def _install(monkeypatch, outcomes: dict[str, dict], stats: _FakeRerankStats | None = None):
    from retrieval import ranking, reranking

    stub = _RetrievalStub(outcomes)
    fake_stats = stats or _FakeRerankStats()
    monkeypatch.setattr(ranking, "retrieve_context", stub)
    monkeypatch.setattr(reranking, "reset_stats", fake_stats.reset)
    monkeypatch.setattr(reranking, "stats", fake_stats.snapshot)
    return stub, fake_stats


def _question(qid: str, question: str, *gold: str) -> dict:
    return {"id": qid, "question": question, "gold_chunk_ids": list(gold)}


# --------------------------------------------------------------------------- #
# 阶段召回 vs 最终命中                                                           #
# --------------------------------------------------------------------------- #
def test_stage_recall_and_final_hit_are_different_stages(monkeypatch) -> None:
    """gold 在候选池里 ≠ gold 进了最终 top-k,两者必须分别报告。"""
    outcomes = {
        "问题一": {
            # 召回池里有 g1,但重排/截断后掉出了最终 top-k
            "diagnostics": {
                "merged_candidates": ["g1", "x1", "x2"],
                "rerank_input": ["x1", "x2", "g1"],
            },
            "chunks": ["x1", "x2"],
        },
        "问题二": {
            "diagnostics": {"merged_candidates": ["g2", "y1"], "rerank_input": ["y1", "y2"]},
            "chunks": ["y1", "g2"],
        },
    }
    stub, _ = _install(monkeypatch, outcomes)
    questions = [_question("q1", "问题一", "g1"), _question("q2", "问题二", "g2")]

    metrics = sweep_retrieval.evaluate_config(
        object(), "测试语料", questions, {"rerank_enabled": False}, top_k=10, k_list=[1, 3, 10]
    )

    assert metrics["n"] == 2
    # 两个阶段各自的召回率不同:merged 阶段 2/2,rerank_input 阶段只有 q1 有 gold
    assert metrics["stage_recall"]["merged_candidates"] == pytest.approx(100.0)
    assert metrics["stage_recall"]["rerank_input"] == pytest.approx(50.0)
    assert metrics["stage_survival"]["merged_candidates_to_rerank_input"] == {
        "eligible_questions": 2, "survived_questions": 1, "rate": 50.0,
    }
    assert metrics["stage_survival"]["post_filter_to_final_output"]["rate"] is None
    # 最终命中只看 result.chunks
    assert metrics["final_hit"] == 1 and metrics["hit"] == 1
    assert metrics["ranks"] == {"q1": 0, "q2": 2}
    assert metrics["r1"] == pytest.approx(0.0)  # q2 的 gold 在第 2 名,R@1 挂零
    assert metrics["r3"] == pytest.approx(50.0)
    assert metrics["r10"] == pytest.approx(50.0)
    assert metrics["errors"] == {}
    # 每题记录的是该阶段自己的候选 ID,不能把最终 top-k 当成重排前候选池
    assert metrics["stages"]["q1"]["merged_candidates"] == {
        "count": 3,
        "gold_present": True,
        "gold_rank": 1,
        "chunk_ids": ["g1", "x1", "x2"],
    }
    assert metrics["stages"]["q1"]["rerank_input"]["gold_present"] is True
    assert metrics["stages"]["q1"]["rerank_input"]["gold_rank"] == 3
    assert len(stub.calls) == 2


def test_stage_survival_uses_previous_stage_hits_as_denominator(monkeypatch) -> None:
    """条件保留率只在上一阶段已有 gold 的题中计算，不能混用全题集分母。"""
    outcomes = {
        "问题一": {"diagnostics": {"pre_rerank": ["g1"], "post_filter": ["g1"],
                                "final_output": ["g1"]}, "chunks": ["g1"]},
        "问题二": {"diagnostics": {"pre_rerank": ["g2"], "post_filter": ["x"]}, "chunks": ["x"]},
        "问题三": {"diagnostics": {"pre_rerank": ["x"], "post_filter": ["x"]}, "chunks": ["x"]},
    }
    _install(monkeypatch, outcomes)
    metrics = sweep_retrieval.evaluate_config(
        object(), "测试语料", [_question(f"q{i}", text, f"g{i}")
                             for i, text in enumerate(outcomes, 1)], {}, top_k=10, k_list=[10],
    )
    assert metrics["stage_recall"]["post_filter"] == pytest.approx(100 / 3)
    assert metrics["stage_survival"]["pre_rerank_to_post_filter"] == {
        "eligible_questions": 2, "survived_questions": 1, "rate": 50.0,
    }
    assert metrics["stage_survival"]["post_filter_to_final_output"]["rate"] == 100.0


# --------------------------------------------------------------------------- #
# 单题异常:留在分母里                                                           #
# --------------------------------------------------------------------------- #
def test_failed_question_stays_in_the_denominator(monkeypatch) -> None:
    """单题异常不能从 n 里删掉,否则 R@k 会凭空变高。"""
    outcomes = {
        "问题一": {"diagnostics": {"merged_candidates": ["g1"]}, "chunks": ["g1"]},
        "问题二": {
            "diagnostics": {"merged_candidates": ["g2"]},  # 抛错前的残缺诊断
            "error": RuntimeError("检索崩了"),
            "chunks": [],
        },
        "问题三": {"diagnostics": {"merged_candidates": ["z1"]}, "chunks": ["z1"]},
    }
    _install(monkeypatch, outcomes)
    questions = [_question("q1", "问题一", "g1"), _question("q2", "问题二", "g2"), _question("q3", "问题三", "g3")]

    metrics = sweep_retrieval.evaluate_config(object(), "测试语料", questions, {}, top_k=10, k_list=[1, 10])

    assert metrics["n"] == 3  # 失败题仍在分母
    assert metrics["errors"] == {"q2": "RuntimeError"}
    assert metrics["ranks"] == {"q1": 1, "q2": 0, "q3": 0}
    # 删掉失败题会得到 50.0,这里是 100/3,说明没有通过删题虚高
    assert metrics["r10"] == pytest.approx(100 / 3)
    assert metrics["r1"] == pytest.approx(100 / 3)
    assert metrics["mrr"] == pytest.approx(1 / 3)
    assert metrics["final_hit"] == 1
    # 失败题没有可信阶段数据,不进 stages;但 stage_recall 的分母仍是 n=3
    assert "q2" not in metrics["stages"]
    assert metrics["stage_recall"]["merged_candidates"] == pytest.approx(100 / 3)
    # 配对比较把失败题当"未命中"(最差),不会被当成并列
    assert sweep_retrieval._rank_value(metrics["ranks"]["q2"]) == float("inf")


def test_questions_without_gold_are_skipped_before_retrieval(monkeypatch) -> None:
    outcomes = {"问题一": {"diagnostics": {}, "chunks": ["g1"]}}
    stub, _ = _install(monkeypatch, outcomes)
    questions = [_question("q1", "问题一", "g1"), {"id": "q2", "question": "没有 gold 的题"}]

    metrics = sweep_retrieval.evaluate_config(object(), "测试语料", questions, {}, top_k=10, k_list=[10])

    assert metrics["n"] == 1
    assert [call["question"] for call in stub.calls] == ["问题一"]


def test_evaluate_config_returns_empty_metrics_when_nothing_is_graded(monkeypatch) -> None:
    """全部题目都没有 gold 时不崩,返回 n=0(调用方要靠 n 判断,不能直接取 mrr)。"""
    stub, stats = _install(monkeypatch, {})
    metrics = sweep_retrieval.evaluate_config(
        object(), "测试语料", [{"id": "q1", "question": "没标注"}], {}, top_k=10, k_list=[10]
    )

    assert metrics["n"] == 0
    assert metrics["ranks"] == {}
    assert metrics["rerank_stats"] == ZERO_STATS
    assert stats.resets == 1
    assert stub.calls == []
    # 现状:提前返回的精简结构没有 mrr/errors,直接 metrics["mrr"] 会 KeyError
    assert "mrr" not in metrics and "errors" not in metrics


# --------------------------------------------------------------------------- #
# 参数透传与重排计数                                                             #
# --------------------------------------------------------------------------- #
def test_params_and_query_plan_are_passed_through_per_question(monkeypatch) -> None:
    outcomes = {
        "问题一": {"diagnostics": {}, "chunks": ["g1"]},
        "问题二": {"diagnostics": {}, "chunks": ["g2"]},
    }
    stub, _ = _install(monkeypatch, outcomes)
    params = {"rerank_enabled": False, "fetch_k": 7, "min_hybrid_score": 0.0}
    plan = object()
    questions = [_question("q1", "问题一", "g1"), _question("q2", "问题二", "g2")]

    sweep_retrieval.evaluate_config(
        None, "测试语料", questions, params, top_k=5, k_list=[5], query_plans={"q1": plan}
    )

    first, second = stub.calls
    assert first["corpus_names"] == ["测试语料"]
    assert first["top_k"] == 5
    assert first["use_llm_enrichment"] is False  # 扫描线不允许调 LLM 富化
    assert isinstance(first["diagnostics"], dict)
    assert first["fetch_k"] == 7
    assert first["rerank_enabled"] is False  # 重排确实关掉了,不会有真实 rerank 请求
    assert first["query_plan"] is plan  # 只给有计划的题注入
    assert "query_plan" not in second
    assert params == {"rerank_enabled": False, "fetch_k": 7, "min_hybrid_score": 0.0}  # 不被就地改写


def test_rerank_stats_are_reset_per_config(monkeypatch) -> None:
    """每个配置开头清零重排计数:上一次配置的降级不能污染这一次。"""
    outcomes = {"问题一": {"diagnostics": {}, "chunks": ["g1"]}}
    dirty = _FakeRerankStats({"failed_batches": 2, "missing_scores": 1})
    _, stats = _install(monkeypatch, outcomes, dirty)

    metrics = sweep_retrieval.evaluate_config(
        object(), "测试语料", [_question("q1", "问题一", "g1")], {}, top_k=10, k_list=[10]
    )

    assert stats.resets == 1
    assert metrics["rerank_stats"] == ZERO_STATS


def test_degraded_rerank_stats_are_reported_and_flagged(monkeypatch) -> None:
    """重排降级要如实带进指标,扫描表才能把这一行标成不可信。"""
    outcomes = {"问题一": {"diagnostics": {}, "chunks": ["g1"]}}
    sticky = _FakeRerankStats({"requests": 3, "failed_batches": 2}, resettable=False)
    _, stats = _install(monkeypatch, outcomes, sticky)

    metrics = sweep_retrieval.evaluate_config(
        object(), "测试语料", [_question("q1", "问题一", "g1")], {}, top_k=10, k_list=[10]
    )

    assert metrics["rerank_stats"]["failed_batches"] == 2
    assert "重排" in sweep_retrieval.degraded_note(metrics)
    assert stats.resets == 1


def test_degraded_note_is_silent_when_stats_are_clean() -> None:
    assert sweep_retrieval.degraded_note({"rerank_stats": ZERO_STATS}) == ""
    assert sweep_retrieval.degraded_note({"rerank_stats": {}}) == ""
    assert "2 批重排彻底失败" in sweep_retrieval.degraded_note(
        {"rerank_stats": {"failed_batches": 2, "missing_scores": 0}}
    )
    assert "3 条候选没拿到分" in sweep_retrieval.degraded_note(
        {"rerank_stats": {"failed_batches": 0, "missing_scores": 3}}
    )
