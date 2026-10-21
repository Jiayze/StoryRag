"""只读冻结输入、结果和调用账本，生成公开长故事模型对照报告。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "eval/experiments/public_story_models"
CONFIGS = ("raw500", "raw800", "raw1200", "light800")
STAGES = ("dense_pool", "rerank_input", "rerank_output", "threshold_output", "top10", "body4k", "body8k")


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def ledger_summary(ledger, manifest_sha):
    """只汇总实际尝试，缓存复用不另外算请求或 token。"""
    from run_public_story_models import ledger_attempts

    if ledger.get("manifest_sha256") != manifest_sha:
        raise ValueError("调用账本与冻结清单 SHA 不一致")
    result = {kind: {"requests": 0, "complete": 0, "pending": 0, "failed": 0, "recovered": 0,
                     "units": 0, "chars": 0, "seconds": 0.0, "usage_records": 0,
                     "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
              for kind in ("embedding", "rerank", "generation")}
    seen = set()
    for row in ledger_attempts(ledger):
        kind, status = row["kind"], row["status"]
        if kind not in result or status not in {"complete", "pending", "failed", "recovered"}:
            raise ValueError("调用账本包含未知服务或状态")
        key = (kind, row["cache_key"], row.get("attempt_id"))
        if key in seen:
            raise ValueError("调用账本重复缓存键，不能重复统计费用")
        seen.add(key)
        summary = result[kind]
        summary["requests"] += 1
        summary[status] += 1
        for source, target in (("units", "units"), ("input_chars", "chars")):
            value = row[source]
            if type(value) is not int or value < 0:
                raise ValueError("调用数量与字符必须是非负整数")
            summary[target] += value
        seconds = float(row.get("seconds", 0))
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("调用耗时无效")
        summary["seconds"] += seconds
        usage = row.get("usage")
        if isinstance(usage, dict) and usage:
            summary["usage_records"] += 1
            prompt = usage.get("prompt_tokens", usage.get("input_tokens", 0))
            completion = usage.get("completion_tokens", usage.get("output_tokens", 0))
            total = usage.get("total_tokens", prompt + completion)
            for value in (prompt, completion, total):
                if type(value) is not int or value < 0:
                    raise ValueError("API 返回的 token 用量无效")
            summary["prompt_tokens"] += prompt
            summary["completion_tokens"] += completion
            summary["total_tokens"] += total
    return result


def aggregate(rows, stage, metric):
    values = defaultdict(list)
    for row in rows:
        values[row["story_id"]].append(row["stages"][stage][metric])
    return {"micro": statistics.mean(v for group in values.values() for v in group),
            "macro": statistics.mean(statistics.mean(group) for group in values.values())}


def validate_results(result, manifest_sha, manifest, inputs, gold):
    """逐阶段复核原文坐标和字符预算，拒绝部分题量或部分候选池。"""
    from evaluate_public_story_lexical import budget_chunks, evidence_measure
    if result.get("manifest_sha256") != manifest_sha:
        raise ValueError("评测结果与冻结清单 SHA 不一致")
    queries = {q["id"]: q for q in inputs["queries"]}
    golds = {q["id"]: q for q in gold["questions"]}
    if len(queries) != manifest["questions"] or len(queries) != len(inputs["queries"]) or len(golds) != len(gold["questions"]) or set(queries) != set(golds):
        raise ValueError("冻结输入与 gold 题集、题量不一致")
    by_config = {config: {} for config in CONFIGS}
    chunks = {chunk["id"]: chunk for group in inputs["chunks"].values() for chunk in group}
    allowed_by_size = {size: defaultdict(set) for size in inputs["chunks"]}
    for size, members in inputs["chunks"].items():
        for chunk in members:
            allowed_by_size[size][chunk["story_id"]].add(chunk["id"])
    for row in result["rows"]:
        config, qid = row["config"], row["id"]
        if config not in by_config or qid not in queries or qid in by_config[config]:
            raise ValueError("结果含未授权方案、未知题目或重复题目")
        if any(row[key] != queries[qid][key] for key in ("story_id", "length_bucket")):
            raise ValueError("结果上下文或长度档与冻结题目不一致")
        if set(row["stages"]) != set(STAGES):
            raise ValueError("结果缺少必要检索阶段")
        size = config.removeprefix("raw") if config.startswith("raw") else "800"
        allowed = allowed_by_size[size][row["story_id"]]
        for stage, measure in row["stages"].items():
            ids = measure["chunk_ids"]
            if len(ids) != len(set(ids)) or set(ids) - allowed:
                raise ValueError("阶段包含重复块或其他上下文、分块的正文")
            selected = [chunks[key] for key in ids]
            if type(measure["body_chars"]) is not int or measure["body_chars"] != sum(len(c["text"]) for c in selected):
                raise ValueError("阶段正文字符收费与实际块不一致")
            if not isinstance(measure["coverage"], (int, float)) or not math.isfinite(measure["coverage"]) or not 0 <= measure["coverage"] <= 1:
                raise ValueError("证据覆盖比例无效")
            if type(measure["any"]) is not bool or type(measure["full"]) is not bool:
                raise ValueError("任意覆盖、完整覆盖必须是布尔值")
            actual = evidence_measure(golds[qid], selected)
            if any(not math.isclose(measure[key], actual[key], abs_tol=1e-12) for key in ("coverage", "any", "full")):
                raise ValueError("阶段指标与冻结 gold 坐标不符")
        stages = row["stages"]
        ids = {stage: measure["chunk_ids"] for stage, measure in stages.items()}
        if len(ids["dense_pool"]) != min(manifest["fetch_k"], len(allowed)) or ids["rerank_input"] != ids["dense_pool"]:
            raise ValueError("召回池或重排输入不完整")
        if set(ids["rerank_output"]) != set(ids["dense_pool"]) or ids["threshold_output"] != [
            key for key in ids["rerank_output"] if key in set(ids["threshold_output"])
        ] or ids["top10"] != ids["threshold_output"][:10]:
            raise ValueError("重排、阈值或 top10 阶段关系无效")
        ordered = [chunks[key] for key in ids["threshold_output"]]
        for stage, budget in (("body4k", 4000), ("body8k", 8000)):
            if ids[stage] != [chunk["id"] for chunk in budget_chunks(ordered, budget)]:
                raise ValueError("正文预算未从全部排序候选按完整块取到上限")
        by_config[config][qid] = row
    if any(set(rows) != set(queries) for rows in by_config.values()):
        raise ValueError("四组必须各包含完整冻结题集，部分结果不能报告效果")
    return {config: list(rows.values()) for config, rows in by_config.items()}


def _percent(value):
    return f"{value * 100:.2f}%"


def _delta(value):
    return f"{value * 100:+.2f} pp"


def _interval(values):
    if len(values) != 2 or any(not math.isfinite(v) for v in values) or values[0] > values[1]:
        raise ValueError("配对置信区间无效")
    return f"[{_delta(values[0])}, {_delta(values[1])}]"


def usage_lines(summary, manifest):
    lines = ["## 实际调用与成本记录", "",
             "按调用账本汇总；缓存命中不重复计费。失败、pending 和 recovered 原始尝试均计入调用上限。"
             "下表 token 仅为服务实际返回用量，未返回 usage 的请求不能视为零 token。耗时是请求耗时之和，不是全流程墙钟时间。", "",
             "| 服务 | 尝试/上限 | 完成 | pending | 失败 | 已恢复 | 文本/对数 | 输入字符 | 已知输入/输出/总 tokens | 未返回usage | 请求耗时秒 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|"]
    budget = manifest["scope_budgets"]["raw-light"]
    for kind, label in (("embedding", "SiliconFlow embedding"), ("rerank", "SiliconFlow rerank"), ("generation", "文档LLM生成")):
        row = summary[kind]
        lines.append(f"| {label} | {row['requests']:,}/{budget[kind + '_requests']:,} | {row['complete']} | "
                     f"{row['pending']} | {row['failed']} | {row['recovered']} | {row['units']:,} | {row['chars']:,} | "
                     f"{row['prompt_tokens']:,}/{row['completion_tokens']:,}/{row['total_tokens']:,} | "
                     f"{row['requests'] - row['usage_records']} | {row['seconds']:.1f} |")
    lines.extend(["", f"文档生成实际请求 **{summary['generation']['requests']}**；本执行器未提供回答生成阶段，"
                  f"冻结清单的回答请求为 **{manifest.get('answer_model_requests', 0)}**。本报告不推算货币费用。", ""])
    return lines


def gold_limit_lines(gold):
    from evaluate_public_story_lexical import _merged_intervals
    required = [min(sum(end - start for start, end in _merged_intervals(group))
                    for group in q["gold_evidence_sets"]) for q in gold["questions"]]
    return ["## 证据标注与结论边界", "",
            f"本题集最短可用替代证据组的最长区间并集为 **{max(required):,} 字符**；其中 **{sum(n > 4000 for n in required)}** "
            f"题超过 4K，**{sum(n > 8000 for n in required)}** 题超过 8K。证据组本身长于正文预算时，该预算下的完整覆盖率存在结构性上限。",
            "CLongEval 的 gold 多为参考段落，可能包含很多与最终答案无关的文字。字符覆盖与完整覆盖衡量这段参考证据，"
            "不能等同于答案准确率，也不能把没有完整覆盖整段解释为一定答错。重叠块按实际发送字符重复收费，"
            "因此即使 gold 长度低于预算，也可能因块边界或重叠而容纳不下。", "",
            "固定候选块数不等于固定候选字符数；主判断采用固定 8K 正文预算，4K 为次指标。较大块更容易完整容纳参考段落，"
            "不能单凭 full 更高判定生产 chunk_size 最优。", "",
            "这是公开开发评测，长度档不是留出划分；200 个上下文未必来自 200 本独立小说。"
            "本报告不采用先前 BM25 词法数字作为 BGE 模型结果；词法 light 是检索表示替换，本轮 light 是原文40加邻文辅助16，机制不同。", "",
            "本次独立实验没有修改生产数据库、processed 或配置，也没有将任何策略上线。重度预处理未运行，"
            "不能据此宣布其有效或无效；本次结论只涉及原文分块和确定性的邻文辅助表示。", ""]


def make_report(directory=OUT):
    directory = Path(directory)
    manifest = read_json(directory / "manifest.json")
    manifest_sha = sha256(directory / "manifest.json")
    result_path = directory / "results.json"
    if result_path.exists():
        for name in ("inputs", "gold"):
            if sha256(directory / (name + ".json")) != manifest[name + "_sha256"]:
                raise ValueError("冻结输入或 gold SHA 不一致")
    ledger_path = directory / "attempts.json"
    ledger = read_json(ledger_path) if ledger_path.exists() else {"manifest_sha256": manifest_sha, "attempts": []}
    summary = ledger_summary(ledger, manifest_sha)
    if summary["generation"]["requests"]:
        raise ValueError("原文轻量报告不能混入重度生成请求")
    lines = [f"# {manifest['questions']}题公开长故事：原文与轻量模型对照", "",
             f"生成时间：{datetime.now(timezone.utc).isoformat()}；冻结清单 SHA-256：`{manifest_sha}`。", ""]
    if not result_path.exists():
        log = directory / "model_run.log"
        traceback_seen = False
        if log.exists():
            with log.open("rb") as handle:
                handle.seek(max(0, log.stat().st_size - 16384))
                traceback_seen = b"Traceback (most recent call last)" in handle.read()
        api_failed = any(row["failed"] for row in summary.values())
        failed = api_failed or traceback_seen
        if api_failed:
            status_line = "模型请求失败，执行已停止，尚无有效模型效果结果"
        elif traceback_seen:
            status_line = "执行异常停止，尚无有效模型效果结果"
        else:
            status_line = "模型效果评测尚未完成"
        lines.extend([f"**状态：{status_line}。以下是实际执行进度，不包含有效效果结论。**", "",
                      f"冻结范围：{manifest['questions']}题、{manifest['contexts']}个上下文，四组 raw500/raw800/raw1200/light800。", "",
                      "步骤：向量编码 → 故事内召回 → 原文重排 → 证据覆盖评估。"
                      "请求数只能衡量当前服务阶段的进度，不能当作整体完成百分比。", ""])
        lines.extend(usage_lines(summary, manifest))
        status = "failed" if failed else "progress"
    else:
        if any(row["pending"] or row["failed"] for row in summary.values()):
            raise ValueError("仍有 pending 或失败调用，不能将结果宣称为有效完整评测")
        inputs, gold, result = read_json(directory / "inputs.json"), read_json(directory / "gold.json"), read_json(result_path)
        by_config = validate_results(result, manifest_sha, manifest, inputs, gold)
        lines.extend(["**状态：四组完整冻结题集的模型检索评测完成；指标为证据覆盖，不是回答准确率。**", "",
                      f"数据：{manifest['questions']}题、{manifest['contexts']}个上下文。各组共用 BGE-M3 查询向量，"
                      "每题只在已知故事内做精确余弦检索，候选最多56块；只用原文交给 BGE-reranker-v2-m3，关键词优先关闭、阈值0。", "",
                      "raw500/raw800/raw1200 分别使用500/800/1200字符分块、固定120字符重叠，并按句末调整边界。"
                      "light800 保留40个原文召回块，再加入最多16个前后各200字符邻文表示召回的父原块；去重后用原文补齐56。"
                      "邻文仅用于召回，输出与 gold 坐标仍对应800核心块。", "",
                      "4K/8K从全部重排候选取完整正文块，下一块放不下即停止；没有先截取top10。", "",
                      "## 主指标：8K字符覆盖的配对差异", "",
                      "主判定事先固定为8K字符覆盖的上下文宏平均；以raw800为基线，同题配对、上下文整组、长度档内分层bootstrap。"
                      "四个预定比较的家族95%保证只适用于这一主指标；题微平均及其他4K/full指标属于次指标，"
                      "不能将它们合称12或16项比较的整体家族95%保证。pp为百分点。", "",
                      "| 方案 | 题微平均差 | 家族95% CI | 上下文宏平均差 | 家族95% CI |",
                      "|---|---:|---|---:|---|"])
        for config in CONFIGS:
            if config == "raw800":
                continue
            comparison = next((c for c in result["comparisons"][config] if c["metric"] == "body8k_coverage"), None)
            if not comparison or comparison.get("questions") != manifest["questions"] or comparison.get("family_comparisons") != 4:
                raise ValueError("缺少完整题集的主指标家族校正配对统计")
            actual = {key: aggregate(by_config[config], "body8k", "coverage")[key] -
                      aggregate(by_config["raw800"], "body8k", "coverage")[key] for key in ("micro", "macro")}
            if any(not math.isclose(actual[key], comparison[key + "_delta"], abs_tol=1e-12) for key in actual):
                raise ValueError("配对差异与逐题结果不一致")
            lines.append(f"| {config} | {_delta(actual['micro'])} | {_interval(comparison['micro_ci_family95'])} | "
                         f"{_delta(actual['macro'])} | {_interval(comparison['macro_ci_family95'])} |")
        lines.extend(["", "## 各阶段覆盖：全题集与长度档", "",
                      "每格以题微平均/上下文宏平均表示；完整覆盖要求任一完整替代证据组全部覆盖。", "",
                      "| 长度档 | 方案 | 阶段 | 题数 | 字符覆盖 微/宏 | 完整覆盖 微/宏 | 任意覆盖 微/宏 | 正文字符 均值/中位数 |",
                      "|---|---|---|---:|---|---|---|---|"])
        for bucket in ("all", *sorted({q["length_bucket"] for q in inputs["queries"]})):
            for config, rows in by_config.items():
                selected = rows if bucket == "all" else [row for row in rows if row["length_bucket"] == bucket]
                for stage in ("dense_pool", "rerank_input", "body4k", "body8k"):
                    values = [aggregate(selected, stage, metric) for metric in ("coverage", "full", "any")]
                    cells = [f"{_percent(value['micro'])}/{_percent(value['macro'])}" for value in values]
                    used_chars = [row["stages"][stage]["body_chars"] for row in selected]
                    cells.append(f"{statistics.mean(used_chars):.1f}/{statistics.median(used_chars):.1f}")
                    lines.append(f"| {bucket} | {config} | {stage} | {len(selected)} | " + " | ".join(cells) + " |")
        count800 = defaultdict(int)
        for chunk in inputs["chunks"]["800"]:
            count800[chunk["story_id"]] += 1
        within = {story for story, count in count800.items() if count <= manifest["fetch_k"]}
        outside = set(count800) - within
        within_questions = sum(q["story_id"] in within for q in inputs["queries"])
        base_pool = {row["id"]: set(row["stages"]["dense_pool"]["chunk_ids"]) for row in by_config["raw800"]}
        changed = sum(set(row["stages"]["dense_pool"]["chunk_ids"]) != base_pool[row["id"]] for row in by_config["light800"])
        lines.extend(["", "## 候选变化与条件描述", "",
                      f"800分块后，**{len(within)}**个上下文不超过56块，涉及**{within_questions}**题；"
                      "raw800与light800都必须召回这些上下文的全部块，候选集合必相同。"
                      "因此它们共用原文重排缓存，差异不应来自重排前的候选集合。", "",
                      f"超过56块的上下文有**{len(outside)}**个，涉及**{manifest['questions'] - within_questions}**题。"
                      f"全题集中light800实际改变候选集合的题数为**{changed}**。以下只是该预先声明条件下的描述，"
                      "不另选题改写主结论；主比较仍保留完整冻结题集。", "",
                      "| 方案 | >56块题数 | 8K字符覆盖 微/宏 | 8K完整覆盖 微/宏 |",
                      "|---|---:|---|---|"])
        for config in ("raw800", "light800"):
            selected = [row for row in by_config[config] if row["story_id"] in outside]
            if selected:
                values = [aggregate(selected, "body8k", metric) for metric in ("coverage", "full")]
                cells = [f"{_percent(value['micro'])}/{_percent(value['macro'])}" for value in values]
                lines.append(f"| {config} | {len(selected)} | " + " | ".join(cells) + " |")
        if not outside:
            lines.extend(["", "本次输入没有超过56块的上下文，条件描述无可用题目。"])
        lines.extend(["", "## 任意证据与完整证据的退化检查", "",
                      "平均字符覆盖提高仍可能伴随个别题完全丢失证据；以下逐题统计有→无和无→有，不把平均收益解释为每题改善。", "",
                      "| 方案 | 正文预算 | any差 微/宏 | 原有证据→无证据 | 原无证据→有证据 | full差 微/宏 |",
                      "|---|---|---|---:|---:|---|"])
        base = {row["id"]: row for row in by_config["raw800"]}
        for config in CONFIGS:
            if config == "raw800":
                continue
            for stage in ("body4k", "body8k"):
                changes = {metric: {key: aggregate(by_config[config], stage, metric)[key] -
                                    aggregate(by_config["raw800"], stage, metric)[key] for key in ("micro", "macro")}
                           for metric in ("any", "full")}
                lost = sum(base[row["id"]]["stages"][stage]["any"] and not row["stages"][stage]["any"] for row in by_config[config])
                gained = sum(not base[row["id"]]["stages"][stage]["any"] and row["stages"][stage]["any"] for row in by_config[config])
                cells = {metric: f"{_delta(change['micro'])}/{_delta(change['macro'])}" for metric, change in changes.items()}
                lines.append(f"| {config} | {stage} | {cells['any']} | {lost} | {gained} | {cells['full']} |")
        lines.extend(["", *gold_limit_lines(gold), *usage_lines(summary, manifest)])
        status = "complete"
    report = directory / "report.md"
    temporary = report.with_suffix(".md.tmp")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(report)
    return {"status": status, "report": str(report), "usage": summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    print(json.dumps(make_report(args.out), ensure_ascii=False))
