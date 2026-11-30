"""公开长故事的本地上下文装填消融；只读模型缓存，不请求服务或修改正式库。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval" / "runners"))
MODEL_OUT = ROOT / "eval/experiments/public_story_models"
OUT = ROOT / "eval/experiments/public_story_contexts"
CONFIGS = ("raw800", "raw1200", "light800")
MODES = ("baseline", "dedup", "window200", "neighbors")
BUDGETS = (8000, 12000, 16000)


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def reconstruct_stories(chunks):
    """从完整原块复原唯一正文；不允许缺口或互相冲突的重叠片段。"""
    grouped, result = defaultdict(list), {}
    for chunk in chunks:
        grouped[chunk["story_id"]].append(chunk)
    for story, members in grouped.items():
        pieces, cursor = [], 0
        for chunk in sorted(members, key=lambda item: (item["char_start"], item["char_end"], item["id"])):
            start, end, text = chunk["char_start"], chunk["char_end"], chunk["text"]
            if type(start) is not int or type(end) is not int or start < 0 or end <= start or end - start != len(text) or start > cursor:
                raise ValueError("原块坐标无效或全文存在缺口")
            if end > cursor:
                pieces.append(text[max(0, cursor - start):])
                cursor = end
        text = "".join(pieces)
        if any(text[c["char_start"]:c["char_end"]] != c["text"] for c in members):
            raise ValueError("原块重叠片段不一致")
        result[story] = text
    return result


def _union(segments):
    result = []
    for item in sorted(segments, key=lambda item: (item["char_start"], item["char_end"], item["rank"])):
        if result and item["char_start"] <= result[-1]["char_end"]:
            previous = result[-1]
            previous["char_end"] = max(previous["char_end"], item["char_end"])
            previous["rank"] = min(previous["rank"], item["rank"])
            previous["member_ids"] = list(dict.fromkeys(previous["member_ids"] + item["member_ids"]))
        else:
            result.append(item | {"member_ids": list(item["member_ids"])})
    return result


def _size(segments):
    return sum(item["char_end"] - item["char_start"] for item in segments)


def render_context(row, sources):
    """按冻结证据段顺序呈现原文；正文预算不包含段间分隔和提示包装。"""
    text, pieces = sources[row["story_id"]], []
    for segment in row["segments"]:
        start, end = segment["char_start"], segment["char_end"]
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
            raise ValueError("上下文引用坐标越界")
        piece = text[start:end]
        if "text" in segment and segment["text"] != piece:
            raise ValueError("上下文文本与来源坐标不一致")
        pieces.append(piece)
    if sum(map(len, pieces)) != row["actual_body_chars"]:
        raise ValueError("上下文实际正文字符数不一致")
    return "\n\n".join(pieces)


def assemble_context(ranked_chunks, story_text, mode, budget, all_story_chunks=None):
    """选择只读取排序、正文与坐标；扩展放不下时试核心块，再继续后续候选。"""
    from evaluate_public_story_lexical import budget_chunks
    if mode not in MODES or type(budget) is not int or budget < 0:
        raise ValueError("未知装填模式或无效正文预算")
    stories = {chunk["story_id"] for chunk in [*ranked_chunks, *(all_story_chunks or [])]}
    if len(stories) > 1:
        raise ValueError("不能跨故事组装上下文")
    story = next(iter(stories), "")
    all_chunks = all_story_chunks if all_story_chunks is not None else ranked_chunks
    for chunk in [*ranked_chunks, *all_chunks]:
        start, end = chunk["char_start"], chunk["char_end"]
        if chunk["story_id"] != story or type(start) is not int or type(end) is not int or not 0 <= start < end <= len(story_text):
            raise ValueError("正文块上下文或坐标不符")
        if story_text[start:end] != chunk["text"]:
            raise ValueError("正文块与来源切片不一致")
    if mode == "neighbors" and all_story_chunks is None:
        raise ValueError("完整邻块模式必须提供该故事全部原块")
    ordered_all = sorted(all_chunks, key=lambda item: (item["char_start"], item["char_end"], item["id"]))
    positions = {chunk["id"]: index for index, chunk in enumerate(ordered_all)}
    segments, selected, seen = [], [], set()
    if mode == "baseline":
        for rank, chunk in enumerate(budget_chunks(ranked_chunks, budget)):
            segments.append({"char_start": chunk["char_start"], "char_end": chunk["char_end"],
                             "member_ids": [chunk["id"]], "rank": rank})
            selected.append(chunk["id"])
    else:
        for rank, chunk in enumerate(ranked_chunks):
            if chunk["id"] in seen:
                continue
            seen.add(chunk["id"])
            core = {"char_start": chunk["char_start"], "char_end": chunk["char_end"],
                    "member_ids": [chunk["id"]], "rank": rank}
            bundle = [core]
            if rank < 3 and mode == "window200":
                bundle = [core | {"char_start": max(0, core["char_start"] - 200),
                                  "char_end": min(len(story_text), core["char_end"] + 200)}]
            elif rank < 3 and mode == "neighbors":
                if chunk["id"] not in positions:
                    raise ValueError("锚点不在完整同故事原块中")
                index = positions[chunk["id"]]
                for neighbor_index in (index - 1, index + 1):
                    if 0 <= neighbor_index < len(ordered_all):
                        neighbor = ordered_all[neighbor_index]
                        bundle.append({"char_start": neighbor["char_start"], "char_end": neighbor["char_end"],
                                       "member_ids": [neighbor["id"]], "rank": rank})
            proposed = _union([*segments, *bundle])
            if _size(proposed) > budget:
                proposed = _union([*segments, core])
            if _size(proposed) <= budget:
                segments = proposed
                selected.append(chunk["id"])
        segments.sort(key=lambda item: (item["rank"], item["char_start"]))
    actual = _size(segments)
    unique = _size(_union(segments))
    result = {"story_id": story, "mode": mode, "budget": budget, "actual_body_chars": actual,
              "unique_source_chars": unique, "selected_core_ids": selected,
              "segments": [{key: segment[key] for key in ("char_start", "char_end", "member_ids")} |
                           {"text": story_text[segment["char_start"]:segment["char_end"]]} for segment in segments]}
    result["context_text"] = render_context(result, {story: story_text})
    return result


def evaluate_context(question, context):
    from evaluate_public_story_lexical import evidence_measure
    if context["story_id"] != question["story_id"]:
        raise ValueError("评分题目与上下文来源不同")
    return evidence_measure(question, context["segments"])


def validate_complete_rows(rows, queries, expected_questions=991):
    questions = {query["id"]: query for query in queries}
    if len(questions) != expected_questions or len(questions) != len(queries):
        raise ValueError("完整评估必须包含全部冻结唯一题目")
    grouped = {config: set() for config in CONFIGS}
    for row in rows:
        config, qid = row["config"], row["id"]
        if config not in grouped or qid not in questions or qid in grouped[config]:
            raise ValueError("阶段结果包含未知或重复方案题目")
        if any(row[key] != questions[qid][key] for key in ("story_id", "length_bucket")) or not row.get("complete"):
            raise ValueError("阶段结果身份错位或重排分数不完整")
        grouped[config].add(qid)
    if any(ids != set(questions) for ids in grouped.values()):
        raise ValueError("三个召回组必须覆盖同一完整991题集")


def select_candidate(summaries, complete=True):
    if not complete:
        raise ValueError("部分缓存探索不能冻结候选")
    eligible = [row for row in summaries if row["budget"] == 8000]
    if {(row["config"], row["mode"]) for row in eligible} != {(config, mode) for config in CONFIGS for mode in MODES}:
        raise ValueError("候选选择必须覆盖全部12个8K配置")
    return min(eligible, key=lambda row: (-row["coverage"]["macro"], -row["full"]["macro"],
                                         MODES.index(row["mode"]), 800 if row["config"] != "raw1200" else 1200,
                                         ("raw800", "light800", "raw1200").index(row["config"])))


def _summarize(rows):
    result = {"config": rows[0]["config"], "mode": rows[0]["mode"], "budget": rows[0]["budget"],
              "questions": len(rows), "contexts": len({row["story_id"] for row in rows})}
    for metric in ("coverage", "any", "full"):
        grouped = defaultdict(list)
        for row in rows:
            grouped[row["story_id"]].append(row["metrics"][metric])
        result[metric] = {"micro": statistics.mean(v for values in grouped.values() for v in values),
                          "macro": statistics.mean(statistics.mean(values) for values in grouped.values())}
    for field in ("actual_body_chars", "unique_source_chars"):
        result[field] = {"mean": statistics.mean(row[field] for row in rows),
                         "median": statistics.median(row[field] for row in rows)}
    return result


def paired_comparison(base_rows, variant_rows, family_comparisons=None):
    """同题差值按上下文整组、篇幅档内重采样；家族保证只用于8K宏字符覆盖。"""
    import numpy as np
    base, variant = {r["id"]: r for r in base_rows}, {r["id"]: r for r in variant_rows}
    if not base or len(base) != len(base_rows) or len(variant) != len(variant_rows) or set(base) != set(variant):
        raise ValueError("配对比较必须使用同一非空唯一题集")
    clusters, buckets = defaultdict(list), {}
    for qid, row in base.items():
        other = variant[qid]
        if any(row[key] != other[key] for key in ("story_id", "length_bucket")):
            raise ValueError("配对比较的上下文或篇幅档错位")
        story, bucket = row["story_id"], row["length_bucket"]
        if story in buckets and buckets[story] != bucket:
            raise ValueError("同一上下文不能跨篇幅档抽样")
        buckets[story] = bucket
        value = other["metrics"]["coverage"] - row["metrics"]["coverage"]
        if not math.isfinite(value):
            raise ValueError("配对差值不是有限数")
        clusters[story].append(value)
    strata = defaultdict(list)
    for story in sorted(clusters):
        values = clusters[story]
        strata[buckets[story]].append((sum(values), len(values), statistics.mean(values)))
    # 相同种子和相同聚类顺序保证所有配置使用相同重采样，实现配对。
    rng, iterations = random.Random(20261004), 10_000
    sums, counts, averages = np.zeros(iterations), np.zeros(iterations), np.zeros(iterations)
    for bucket in sorted(strata):
        group = strata[bucket]
        draws = np.array([rng.choices(range(len(group)), k=len(group)) for _ in range(iterations)])
        values = np.asarray(group, dtype=float)
        sampled = values[draws].sum(axis=1)
        sums += sampled[:, 0]
        counts += sampled[:, 1]
        averages += sampled[:, 2]
    micro_samples, macro_samples = sums / counts, averages / len(clusters)
    result = {"questions": len(base), "contexts": len(clusters), "bootstrap_iterations": iterations,
              "seed": 20261004, "contexts_by_length_bucket": {b: len(g) for b, g in strata.items()},
              "micro_delta": sum(sum(v) for v in clusters.values()) / len(base),
              "macro_delta": statistics.mean(statistics.mean(v) for v in clusters.values()),
              "micro_ci95": np.quantile(micro_samples, [0.025, 0.975]).tolist(),
              "macro_ci95": np.quantile(macro_samples, [0.025, 0.975]).tolist()}
    if family_comparisons is not None:
        tail = 0.05 / (2 * family_comparisons)
        result.update(family_comparisons=family_comparisons,
                      macro_ci_family95=np.quantile(macro_samples, [tail, 1 - tail]).tolist(),
                      family_endpoint="8K coverage context macro")
    return result


def load_model_rows(directory, inputs, manifest_sha, partial=False):
    """完整结果优先；探索模式只接受三组都具有全部成对缓存的同题交集。"""
    from run_public_story_models import rerank_key
    rerank_path = directory / "rerank.json"
    manifest = read_json(directory / "manifest.json")
    if rerank_path.exists():
        stored = read_json(rerank_path)
        if stored["manifest_sha256"] != manifest_sha:
            raise ValueError("重排结果与冻结输入不符")
        rows = [row for row in stored["rows"] if row["config"] in CONFIGS]
    else:
        if not partial:
            raise ValueError("完整重排结果尚不存在，不能冻结上下文候选")
        stored = read_json(directory / "dense.json")
        if stored["manifest_sha256"] != manifest_sha:
            raise ValueError("候选池与冻结输入不符")
        query_texts = {q["id"]: q["question"] for q in inputs["queries"]}
        chunks = {chunk["id"]: chunk for group in inputs["chunks"].values() for chunk in group}
        cached, rows = {}, []
        for row in stored["rows"]:
            if row["config"] not in CONFIGS:
                continue
            scores, complete = {}, True
            for chunk_id in row["candidate_ids"]:
                key = rerank_key(manifest["endpoints"]["rerank"], manifest["models"]["rerank"],
                                 query_texts[row["id"]], chunks[chunk_id]["text"])
                if key not in cached:
                    path = directory / "cache/pairs" / (key + ".json")
                    value = read_json(path) if path.exists() else None
                    if value is not None and (value["cache_key"] != key or not math.isfinite(value["score"])):
                        raise ValueError("重排成对缓存无效")
                    cached[key] = value["score"] if value else None
                if cached[key] is None:
                    complete = False
                    break
                scores[chunk_id] = cached[key]
            rows.append(row | {"scores": scores if complete else None, "complete": complete})
    if partial:
        qsets = [{row["id"] for row in rows if row["config"] == config and row["complete"]} for config in CONFIGS]
        shared = set.intersection(*qsets)
        selected = [row for row in rows if row["id"] in shared]
        if shared:
            validate_complete_rows(selected, [q for q in inputs["queries"] if q["id"] in shared], len(shared))
        return selected
    validate_complete_rows(rows, inputs["queries"])
    return rows


def evaluate_rows(model_rows, inputs, gold, sources):
    chunks = {chunk["id"]: chunk for group in inputs["chunks"].values() for chunk in group}
    questions = {q["id"]: q for q in gold["questions"]}
    all_by_size = {size: defaultdict(list) for size in ("800", "1200")}
    for size, grouped in all_by_size.items():
        for chunk in inputs["chunks"][size]:
            grouped[chunk["story_id"]].append(chunk)
    output = []
    for row in model_rows:
        scores = row["scores"]
        if not row["complete"] or scores is None or set(scores) != set(row["candidate_ids"]) or any(not math.isfinite(v) for v in scores.values()):
            raise ValueError("重排缺分或非有限，不能评估上下文")
        allowed = all_by_size["1200" if row["config"] == "raw1200" else "800"][row["story_id"]]
        allowed_ids = {chunk["id"] for chunk in allowed}
        ids = row["candidate_ids"]
        if len(ids) != len(set(ids)) or set(ids) - allowed_ids or len(ids) != min(56, len(allowed_ids)):
            raise ValueError("重排候选不完整、重复或跨故事分块")
        ordered = sorted((chunks[key] for key in ids if scores[key] >= 0), key=lambda c: (-scores[c["id"]], c["id"]))
        for mode in MODES:
            for budget in BUDGETS:
                context = assemble_context(ordered, sources[row["story_id"]], mode, budget, allowed)
                metrics = evaluate_context(questions[row["id"]], context)
                output.append({key: row[key] for key in ("id", "story_id", "length_bucket", "config")} | {
                    key: context[key] for key in ("mode", "budget", "actual_body_chars", "unique_source_chars", "selected_core_ids")} | {
                    "segments": [{key: s[key] for key in ("char_start", "char_end", "member_ids")} for s in context["segments"]],
                    "metrics": metrics})
    return output


def run(directory=MODEL_OUT, output=OUT, partial=False):
    directory, output = Path(directory), Path(output)
    manifest = read_json(directory / "manifest.json")
    manifest_sha = sha256(directory / "manifest.json")
    for name in ("inputs", "gold"):
        if sha256(directory / (name + ".json")) != manifest[name + "_sha256"]:
            raise ValueError("冻结输入或 gold 摘要不符")
    inputs, gold = read_json(directory / "inputs.json"), read_json(directory / "gold.json")
    model_rows = load_model_rows(directory, inputs, manifest_sha, partial)
    if not model_rows:
        raise ValueError("三组共同的完整缓存题集为空")
    sources = reconstruct_stories(inputs["chunks"]["800"])
    rows = evaluate_rows(model_rows, inputs, gold, sources)
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["config"], row["mode"], row["budget"])].append(row)
    summaries = [_summarize(members) for members in grouped.values()]
    bucket_summaries = []
    for members in grouped.values():
        for bucket in sorted({row["length_bucket"] for row in members}):
            selected = [row for row in members if row["length_bucket"] == bucket]
            bucket_summaries.append(_summarize(selected) | {"length_bucket": bucket})
    comparisons = []
    # 新实验8K主端点对应11个预定比较；其他预算只保留普通探索区间。
    for (config, mode, budget), members in grouped.items():
        if config == "raw800" and mode == "neighbors":
            continue
        comparison = paired_comparison(grouped[("raw800", "neighbors", budget)], members,
                                       family_comparisons=11 if budget == 8000 else None)
        comparisons.append({"config": config, "mode": mode, "budget": budget, **comparison})
    candidate = None if partial else select_candidate(summaries)
    candidate_meta = None if candidate is None else {key: candidate[key] for key in ("config", "mode")}
    prefix = "partial_" if partial else ""
    write_json(output / (prefix + "contexts.json"), {"source_manifest_sha256": manifest_sha, "complete": not partial,
               "candidate": candidate_meta, "sources": sources, "rows": rows})
    write_json(output / (prefix + "results.json"), {"source_manifest_sha256": manifest_sha, "complete": not partial,
               "candidate": candidate, "summaries": summaries, "summaries_by_length_bucket": bucket_summaries,
               "comparisons": comparisons})
    lines = ["# 小说QA上下文组装对照", "", f"状态：{'部分缓存探索，禁止冻结候选' if partial else '三个来源完整991题'}。",
             "原文来源raw800/raw1200/light800；四种装填方式；8K/12K/16K，共36个配置。新增模型请求为0。", "",
             "baseline保留原公开实验的整块收费及遇到装不下即停止；dedup按原文坐标并集去重并跳过装不下的块；"
             "window200/完整neighbors只扩展前三个排序锚点。扩展放不下时保留核心块，继续后续候选，扩展不重排。", "",
             "正文字符按实际发送片段收费；baseline重叠仍重复，其他方式唯一正文只计一次。段间分隔和提示包装另外计入回答调用预算。", "",
             "主选择固定8K官方参考证据字符覆盖的上下文宏平均，其次完整覆盖，再模式复杂度、800优先和固定来源顺序。"
             "这是公开开发选择，没有独立留出保证；配对区间按context整组、长度档内分层10000次抽样。"
             "8K宏字符覆盖相对raw800/neighbors基线的11个预定比较使用Bonferroni家族95%区间；"
             "微平均、12K/16K及full/any是次指标探索，未宣称全部配置的家族保证。", "",
             f"候选：{candidate_meta if candidate_meta else '未冻结'}。回答对照基线采用raw800/neighbors/8K，复现正式应用邻文意图，"
             "不是正式应用全部检索流程。gold为参考段落，覆盖不是答案准确率，未修改应用或数据库。", "",
             "| 来源 | 模式 | 预算 | 题数 | 字符覆盖 微/宏 | 完整覆盖 微/宏 | 任意覆盖 微/宏 | 正文均值/中位 | 唯一正文均值 |",
             "|---|---|---:|---:|---|---|---|---|---:|"]
    for summary in summaries:
        metrics = [f"{summary[m]['micro']:.2%}/{summary[m]['macro']:.2%}" for m in ("coverage", "full", "any")]
        used = summary["actual_body_chars"]
        lines.append(f"| {summary['config']} | {summary['mode']} | {summary['budget']} | {summary['questions']} | " +
                     " | ".join(metrics) + f" | {used['mean']:.1f}/{used['median']:.1f} | {summary['unique_source_chars']['mean']:.1f} |")
    lines.extend(["", "## 8K主字符覆盖相对raw800/neighbors的同题配对差异", "",
                  "pp表示百分点。仅上下文宏平均主端点的11个预定比较提供家族95%保证。", "",
                  "| 来源 | 模式 | 宏平均差pp | 普通95% CI pp | 家族95% CI pp | 微平均差pp | 普通95% CI pp |",
                  "|---|---|---:|---|---|---:|---|"])
    def interval(values):
        return f"[{values[0] * 100:+.2f}, {values[1] * 100:+.2f}]"
    for comparison in comparisons:
        if comparison["budget"] == 8000:
            lines.append(f"| {comparison['config']} | {comparison['mode']} | {comparison['macro_delta'] * 100:+.2f} | "
                         f"{interval(comparison['macro_ci95'])} | {interval(comparison['macro_ci_family95'])} | "
                         f"{comparison['micro_delta'] * 100:+.2f} | {interval(comparison['micro_ci95'])} |")
    report = output / (prefix + "report.md")
    report.write_text("\n".join(lines), encoding="utf-8")
    return {"complete": not partial, "questions": len({r["id"] for r in model_rows}), "configurations": len(summaries),
            "candidate": candidate_meta, "report": str(report)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-out", type=Path, default=MODEL_OUT)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.model_out, args.out, args.partial), ensure_ascii=False))
