"""检索侧参数扫描:在题目集上比较不同「召回 / 融合 / 重排」配置。

为什么单开一个脚本而不用 ``run_eval --mode retrieval``
------------------------------------------------------
1. ``run_eval`` 只暴露 ``--top-k``,而我们要扫的是 ``fetch_k`` / 各权重 /
   ``min_hybrid_score`` / ``rerank_*`` 十几个旋钮;
2. ``retrieve_context`` 的所有旋钮**都是显式参数**,直接传就行 —— 不需要
   ``run_eval`` 那种"起子进程 + 注环境变量"的路子(那是为了绕开 ``core.config``
   的模块级常量,检索这条路径根本不需要);
3. 向量库只加载一次,扫 20 个配置也不用重复付加载成本。

成本
----
``--mode retrieval`` 语义:只跑检索,不调任何判分模型。``retrieve_context``
内部只用 embedding(免费 bge-m3)。开了 rerank 会调 ``/v1/rerank``
(``BAAI/bge-reranker-v2-m3``,同样免费)。**所以整个扫描线是零成本的。**

指标
----
- ``R@k``:top-k 里出现过任意一块 gold(外部数据集的 gold 常跨块,命中即算)
- ``MRR``:``mean(1/最早命中排名)``
- ``nDCG@10``:单相关文档的二值口径,``1/log2(rank+1)``
- ``p50``:单题检索耗时中位数(秒),用来盯住"这次改动会不会把线上拖慢"

用法::

    # 跑内置预设(基线 / 级联重排 / 纯重排 / 消融)
    python eval/runners/sweep_retrieval.py --corpus 哈利波特 --presets core

    # 自定义笛卡尔积网格
    python eval/runners/sweep_retrieval.py --corpus 哈利波特 \\
        --grid '{"fetch_k":[40,200],"rerank_weight":[0,0.3,1.0]}'
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# 复用建库脚本的环境装填(根 .env),避免三处各写一份。
from scripts.build_corpus_db import load_env  # noqa: E402

QUESTIONS_DIR = ROOT / "eval" / "questions"
DEFAULT_OUT_DIR = ROOT / "eval" / "sweeps"


# --------------------------------------------------------------------------- #
# 预设                                                                          #
# --------------------------------------------------------------------------- #
# 每个预设是一份 ``retrieve_context`` 的 kwargs 覆盖(未列的走函数默认值)。
PRESETS: dict[str, dict] = {
    # 现状:手写多特征线性融合,不重排
    "baseline": {"rerank_enabled": False, "rerank_weight": 0.0, "exact_keyword_first": True},
    # 级联:融合粗排 top-40 → BGE 精排,按 0.3 权重混入
    "cascade30": {"rerank_enabled": True, "rerank_weight": 0.30, "rerank_top_n": 40},
    "cascade50": {"rerank_enabled": True, "rerank_weight": 0.50, "rerank_top_n": 40},
    # 纯重排:blend + w=1.0 等价于"top-N 完全按 BGE 排"
    "rerank_only": {
        "rerank_enabled": True, "rerank_weight": 1.0, "rerank_top_n": 40, "exact_keyword_first": False,
    },
    # 消融:把富化才有的三路特征(summary 来自章节摘要、metadata 来自人/地/物、
    # relation 来自 LLM 抽的关系)权重清零,逼近"没有预处理"的排序信号
    "no_enrich_feat": {
        "dense_weight": 0.75,
        "lexical_weight": 0.25,
        "metadata_weight": 0.0,
        "summary_weight": 0.0,
        "relation_weight": 0.0,
    },
    # 消融 + 纯重排:这就是"不要预处理、只靠 dense 召回 + BGE 精排"的代理
    "no_enrich_rerank": {
        "dense_weight": 0.75,
        "lexical_weight": 0.25,
        "metadata_weight": 0.0,
        "summary_weight": 0.0,
        "relation_weight": 0.0,
        "rerank_enabled": True,
        "rerank_weight": 1.0,
        "rerank_top_n": 40,
    },
    # 放大召回池
    "fetch200": {"fetch_k": 200},
    "fetch400": {"fetch_k": 400},
}

PRESET_GROUPS = {
    # 回答"重排能不能替代现有排序"
    "core": ["baseline", "cascade30", "cascade50", "rerank_only"],
    # 回答"是不是不再需要预处理"
    "enrich": ["baseline", "no_enrich_feat", "no_enrich_rerank"],
    # 回答"召回池多大合适"
    "fetch": ["fetch200", "fetch400"],
    "all": list(PRESETS),
}


# --------------------------------------------------------------------------- #
# 工具                                                                          #
# --------------------------------------------------------------------------- #
def expand_grid(grid: dict[str, list]) -> list[dict]:
    """把 ``{"fetch_k":[40,200], "rerank_weight":[0,1]}`` 展开成 4 个配置。"""
    keys = list(grid)
    combos = itertools.product(*(grid[key] for key in keys))
    return [dict(zip(keys, values, strict=False)) for values in combos]


def config_name(params: dict) -> str:
    if not params:
        return "baseline"
    parts = []
    for key in sorted(params):
        value = params[key]
        short = (
            key.replace("rerank_", "rr_")
            .replace("_weight", "W")
            .replace("fetch_k", "fetch")
            .replace("_enabled", "")
        )
        parts.append(f"{short}={value}")
    return " ".join(parts)


def normalize_params(params: dict) -> dict:
    """关掉重排或权重为 0 时,``rerank_*`` 旋钮对结果没有任何影响——归一化掉。

    否则 ``--grid '{"rerank_enabled":[false,true],"rerank_weight":[0,1]}'`` 这种
    写法会扫出 4 组**逐位等价**的配置,白白多跑一倍的检索,还把结果表搅乱。
    """
    normalized = dict(params)
    if not normalized.get("rerank_enabled") or not normalized.get("rerank_weight"):
        for key in ("rerank_top_n", "rerank_fusion"):
            normalized.pop(key, None)
        # 显式关闭要保留，否则环境默认开启重排时所谓 baseline 也会调用模型。
        if "rerank_enabled" in normalized or "rerank_weight" in normalized:
            normalized["rerank_enabled"] = False
            normalized["rerank_weight"] = 0.0
    return normalized


def dedupe_configs(configs: list[dict]) -> list[dict]:
    seen: set[str] = set()
    unique: list[dict] = []
    for config in configs:
        key = json.dumps(config["params"], sort_keys=True, ensure_ascii=False)
        if key in seen:
            continue
        seen.add(key)
        unique.append(config)
    return unique


def gold_ids_of(question: dict) -> set[str]:
    gold = question.get("gold_chunk_ids") or question.get("gold_chunk_id")
    if isinstance(gold, str):
        return {gold} if gold else set()
    return {g for g in (gold or []) if g}


def evaluate_config(
    db,
    corpus: str,
    questions: list[dict],
    params: dict,
    *,
    top_k: int,
    k_list: list[int],
    query_plans: dict[str, object] | None = None,
    quiet: bool = False,
) -> dict:
    """在题目集上跑一个配置,返回聚合指标 + 每题的命中排名(用于配对比较)。"""
    from retrieval import reranking  # noqa: PLC0415
    from retrieval.ranking import retrieve_context  # noqa: PLC0415 — 延后 import 以免没配好 env 就加载

    # 重排是**静默降级**的:拿不到分就不加分,指标会悄悄变差。这里每次配置
    # 单独清零计数,跑完把"这次有没有降级"一并带出来 —— 没有这个,限流一来
    # 整张对比表就全是脏数据(之前 top_n=0 那几行就是这么被污染的)。
    reranking.reset_stats()

    hits = {k: 0 for k in k_list}
    rr_sum = 0.0
    ndcg10 = 0.0
    latencies: list[float] = []
    evaluated = 0
    final_hits = 0
    ranks: dict[str, int] = {}
    stage_records: dict[str, dict] = {}
    errors: dict[str, str] = {}

    for question in questions:
        gold_set = gold_ids_of(question)
        if not gold_set:
            continue
        evaluated += 1
        kwargs = dict(params)
        if query_plans is not None and question["id"] in query_plans:
            kwargs["query_plan"] = query_plans[question["id"]]
        started = time.perf_counter()
        diagnostics: dict[str, list[str]] = {}
        try:
            result = retrieve_context(
                db,
                question["question"],
                corpus_names=[corpus],
                top_k=top_k,
                use_llm_enrichment=False,
                diagnostics=diagnostics,
                **kwargs,
            )
        except Exception as exc:  # noqa: BLE001 — 单题失败不该中断整个扫描
            print(f"    [ERR] {question['id']}: {type(exc).__name__}: {exc}")
            errors[question["id"]] = type(exc).__name__
            ranks[question["id"]] = 0
            continue
        latencies.append(time.perf_counter() - started)

        chunk_ids = [
            str((getattr(item.document, "metadata", {}) or {}).get("chunk_id") or "")
            for item in (result.chunks or [])
        ]
        rank = 0
        for position, chunk_id in enumerate(chunk_ids, start=1):
            if chunk_id and chunk_id in gold_set:
                rank = position
                break
        ranks[question["id"]] = rank
        # 每个阶段使用实际候选 ID，不能把最终 top-k 当作重排前候选池。
        stage_records[question["id"]] = {
            stage: {
                "count": len(ids),
                "gold_present": bool(gold_set.intersection(ids)),
                "gold_rank": next((i for i, chunk_id in enumerate(ids, 1) if chunk_id in gold_set), 0),
                "chunk_ids": ids,
            }
            for stage, ids in diagnostics.items()
        }
        if rank:
            final_hits += 1
            rr_sum += 1.0 / rank
            if rank <= 10:
                ndcg10 += 1.0 / math.log2(rank + 1)
            for k in k_list:
                if rank <= k:
                    hits[k] += 1

    if not evaluated:
        return {"n": 0, "ranks": {}, "rerank_stats": reranking.stats()}

    metrics = {
        "n": evaluated,
        "mrr": rr_sum / evaluated,
        "ndcg10": ndcg10 / evaluated,
        "p50_s": statistics.median(latencies) if latencies else 0.0,
        "hit": final_hits,
        "final_hit": final_hits,
        "ranks": ranks,
        "errors": errors,
        "stages": stage_records,
        "stage_recall": {
            stage: sum(record.get(stage, {}).get("gold_present", False) for record in stage_records.values())
            / evaluated * 100
            for stage in sorted({stage for record in stage_records.values() for stage in record})
        },
        "rerank_stats": reranking.stats(),
    }
    for k in k_list:
        metrics[f"r{k}"] = hits[k] / evaluated * 100
    metrics["stage_survival"] = {}
    for before, after in (("merged_candidates", "rerank_input"),
                          ("pre_rerank", "post_filter"), ("post_filter", "final_output")):
        eligible = [record for record in stage_records.values() if record.get(before, {}).get("gold_present")]
        survived = sum(record.get(after, {}).get("gold_present", False) for record in eligible)
        metrics["stage_survival"][f"{before}_to_{after}"] = {
            "eligible_questions": len(eligible), "survived_questions": survived,
            "rate": survived / len(eligible) * 100 if eligible else None,
        }
    return metrics


def _rank_value(rank: int) -> float:
    """未命中(0)按无穷处理,这样"未命中 vs 第 30 名"也算后者更好。"""
    return float(rank) if rank else float("inf")


def pairing_table(rows: list[dict]) -> str:
    """逐题配对:各配置相对**第一个配置**(通常是 baseline)的胜负计数。

    为什么比看均值更有说服力:均值提升可能只来自少数几题的剧烈变化(比如某题
    从第 3 掉到第 1、另一题从第 9 掉到第 2),而配对计数看的是"同一批题上谁把
    gold 排得更前",直接回答"这个改动是不是普遍有效"。
    """
    if len(rows) < 2:
        return ""
    base_ranks = rows[0]["metrics"].get("ranks") or {}
    if not base_ranks:
        return ""
    lines = [
        f"| 相对 {rows[0]['name']} | 更好 | 持平 | 更差 | 净胜 |",
        "|---|---|---|---|---|",
    ]
    for row in rows[1:]:
        ranks = row["metrics"].get("ranks") or {}
        better = same = worse = 0
        for qid, rank in ranks.items():
            if qid not in base_ranks:
                continue
            mine, theirs = _rank_value(rank), _rank_value(base_ranks[qid])
            if mine < theirs:
                better += 1
            elif mine > theirs:
                worse += 1
            else:
                same += 1
        total = better + same + worse
        if not total:
            continue
        lines.append(
            f"| {row['name']} | {better} | {same} | {worse} | **{better - worse:+d}** "
            f"|"
        )
    return "\n".join(lines)


def per_type_table(rows: list[dict], question_types: dict[str, str]) -> str:
    """分题型看,避免"总分被某一类题拉高/拖低"却看不出来。单元格是 R@1/R@10。"""
    first_ranks = rows[0]["metrics"].get("ranks") or {}
    if not first_ranks:
        return ""
    types = sorted({question_types.get(qid, "?") for qid in first_ranks})
    header = "| 题型 | n | " + " | ".join(row["name"] for row in rows) + " |"
    lines = [header, "|" + "|".join(["---"] * (len(rows) + 2)) + "|"]
    for qtype in types:
        qids = [qid for qid in first_ranks if question_types.get(qid, "?") == qtype]
        if not qids:
            continue
        cells = []
        for row in rows:
            ranks = row["metrics"].get("ranks") or {}
            at1 = sum(1 for qid in qids if 0 < ranks.get(qid, 0) <= 1)
            at10 = sum(1 for qid in qids if 0 < ranks.get(qid, 0) <= 10)
            cells.append(f"{at1 / len(qids) * 100:.0f}% / {at10 / len(qids) * 100:.0f}%")
        lines.append(f"| {qtype} | {len(qids)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def degraded_note(metrics: dict) -> str:
    """这次配置的重排有没有静默降级?返回空串表示干净。"""
    stats = metrics.get("rerank_stats") or {}
    if not stats:
        return ""
    failed = int(stats.get("failed_batches") or 0)
    missing = int(stats.get("missing_scores") or 0)
    if not failed and not missing:
        return ""
    parts = []
    if failed:
        parts.append(f"{failed} 批重排彻底失败")
    if missing:
        parts.append(f"{missing} 条候选没拿到分")
    return "、".join(parts)


def format_table(rows: list[dict], k_list: list[int]) -> str:
    columns = ["配置", *[f"R@{k}" for k in k_list], "MRR", "nDCG@10", "p50(s)", "命中数", "重排异常"]
    header = "| " + " | ".join(columns) + " |"
    divider = "|" + "|".join(["---"] * len(columns)) + "|"
    lines = [header, divider]
    for row in rows:
        metrics = row["metrics"]
        if not metrics.get("n"):
            lines.append("| " + row["name"] + " | " + " | ".join(["—"] * (len(columns) - 1)) + " |")
            continue
        cells = [row["name"]]
        cells.extend(f"{metrics[f'r{k}']:.1f}" for k in k_list)
        cells.append(f"{metrics['mrr']:.4f}")
        cells.append(f"{metrics['ndcg10']:.4f}")
        cells.append(f"{metrics['p50_s']:.2f}")
        cells.append(f"{metrics['hit']}/{metrics['n']}")
        cells.append(degraded_note(metrics) or "—")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 入口                                                                          #
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description="检索侧参数扫描(零 LLM 成本)")
    parser.add_argument("--corpus", action="append", required=True,
                        help="题目文件名(不含 .json),可重复")
    parser.add_argument("--presets", default="",
                        help=f"内置预设组: {', '.join(PRESET_GROUPS)};或用逗号分隔的预设名")
    parser.add_argument("--grid", default="", help="JSON 笛卡尔积网格,如 '{\"fetch_k\":[40,200]}'")
    parser.add_argument("--limit", type=int, default=0, help="每个语料最多几题(0=全部)")
    parser.add_argument("--top-k", type=int, default=0, help="返回块数;0=取 max(k-list)")
    parser.add_argument("--k-list", default="1,5,10", help="统计的 k 列表")
    parser.add_argument("--out", default="", help="输出目录;默认 eval/sweeps/<时间戳>")
    parser.add_argument("--tag", default="", help="给本次扫描起的名字(写进文件名/标题)")
    args = parser.parse_args()

    load_env(provider="env")

    k_list = sorted({int(part) for part in args.k_list.split(",") if part.strip()})
    top_k = args.top_k or max(k_list)

    configs: list[dict] = []
    if args.presets:
        names: list[str] = []
        for token in args.presets.split(","):
            token = token.strip()
            if token in PRESET_GROUPS:
                names.extend(PRESET_GROUPS[token])
            elif token in PRESETS:
                names.append(token)
            elif token:
                raise SystemExit(f"未知预设: {token}")
        seen: set[str] = set()
        for name in names:
            if name in seen:
                continue
            seen.add(name)
            configs.append({"name": name, "params": dict(PRESETS[name])})
    if args.grid:
        for params in expand_grid(json.loads(args.grid)):
            normalized = normalize_params(params)
            configs.append({"name": config_name(normalized), "params": normalized})
    configs = dedupe_configs(configs)
    if not configs:
        raise SystemExit("至少给一个 --presets 或 --grid")

    from retrieval.vectorstore import load_vector_db

    print("加载向量库 ...", flush=True)
    db = load_vector_db()

    # query embedding 是纯函数(同文本同向量),但 retrieve_context 每次都调 API。
    # 扫描会把同一批题跑 N 遍,这里在**进程内**做个 memo —— 只改本脚本的行为,
    # 不动 production 代码。
    import retrieval.ranking as ranking_module

    original_embed = ranking_module.embed_query_once
    memo: dict[str, list[float]] = {}

    def memoized_embed(vector_db, text: str) -> list[float]:
        cached = memo.get(text)
        if cached is None:
            cached = original_embed(vector_db, text)
            memo[text] = cached
        return cached

    ranking_module.embed_query_once = memoized_embed

    out_dir = Path(args.out) if args.out else DEFAULT_OUT_DIR / time.strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []
    for corpus in args.corpus:
        path = QUESTIONS_DIR / f"{corpus}.json"
        if not path.exists():
            print(f"跳过:找不到 {path}")
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        corpus_name = data.get("corpus") or path.stem
        questions = data["questions"]
        if args.limit:
            questions = questions[: args.limit]
        graded = [q for q in questions if gold_ids_of(q)]
        print(f"\n=== {corpus_name}: {len(questions)} 题(有 gold {len(graded)} 题) ===")

        # 规则解析 query_plan 只依赖问题本身,扫 N 个配置只算 1 次
        from retrieval.query import analyze_query

        query_plans = {
            q["id"]: analyze_query(q["question"], corpus_names=[corpus_name], use_llm_enrichment=False)
            for q in graded
        }

        rows: list[dict] = []
        for index, config in enumerate(configs, start=1):
            print(f"  [{index}/{len(configs)}] {config['name']} ...", flush=True)
            metrics = evaluate_config(
                db,
                corpus_name,
                graded,
                config["params"],
                top_k=top_k,
                k_list=k_list,
                query_plans=query_plans,
            )
            rows.append({"name": config["name"], "params": config["params"], "metrics": metrics})
            if metrics.get("n"):
                print(
                    f"      R@10={metrics['r10']:.1f}  MRR={metrics['mrr']:.4f}  "
                    f"nDCG@10={metrics['ndcg10']:.4f}  p50={metrics['p50_s']:.2f}s"
                )
                note = degraded_note(metrics)
                if note:
                    print(f"      ⚠️  重排降级：{note} —— 这一行不可信，需要重跑")

        table = format_table(rows, k_list)
        pairing = pairing_table(rows)
        question_types = {q["id"]: q.get("question_type", "?") for q in graded}
        by_type = per_type_table(rows, question_types)
        print("\n" + table + "\n")
        dirty = [row["name"] for row in rows if degraded_note(row["metrics"])]
        if dirty:
            print(
                "⚠️  以下配置发生了重排降级，指标偏低但不代表算法更差（多半是限流），"
                "结论请勿采信：\n    " + "\n    ".join(dirty) + "\n"
            )
        if pairing:
            print("逐题配对（相对第一行配置）：\n" + pairing + "\n")
        if by_type:
            print("分题型（R@1 / R@10）：\n" + by_type + "\n")
        all_rows.append(
            {
                "corpus": corpus_name,
                "rows": rows,
                "table": table,
                "pairing": pairing,
                "by_type": by_type,
                "degraded": dirty,
            }
        )

    tag = args.tag or "sweep"
    payload = {
        "tag": tag,
        "k_list": k_list,
        "top_k": top_k,
        "results": all_rows,
    }
    (out_dir / f"{tag}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    markdown = [f"# 检索侧扫描：{tag}", ""]
    for block in all_rows:
        markdown.extend([f"## {block['corpus']}", "", block["table"], ""])
        if block.get("degraded"):
            markdown.extend([
                "> ⚠️ 以下配置发生了重排降级（多半是 TPM 限流），指标偏低但不代表算法更差，"
                "结论请勿采信：",
                "> " + "、".join(f"`{name}`" for name in block["degraded"]),
                "",
            ])
        if block.get("pairing"):
            markdown.extend(["### 逐题配对（相对第一行配置）", "", block["pairing"], ""])
        if block.get("by_type"):
            markdown.extend(["### 分题型（R@1 / R@10）", "", block["by_type"], ""])
    (out_dir / f"{tag}.md").write_text("\n".join(markdown), encoding="utf-8")
    print(f"结果目录：{out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
