"""公开长故事的本地词法辅助诊断；不调用模型，不读取生产索引或密钥。"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import random
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREPARED = ROOT / "eval/datasets/storyrag_public_benchmarks/clongeval"
OUT = ROOT / "eval/experiments/public_story_lexical"
BUCKETS = ("small", "medium", "large")
VARIANTS = {"raw500": 500, "raw800": 800, "raw1200": 1200, "light800": 800}
STAGES = ("pool56", "top10", "budget4k", "budget8k")
BOOTSTRAP_ITERATIONS = 10_000
BOOTSTRAP_SEED = 20261003


def chunks_for(text, size, overlap=120):
    """保留原样字符坐标，优先在窗口后半段的句末结束；无句末时固定窗口。"""
    if not isinstance(size, int) or not isinstance(overlap, int) or overlap < 0 or size <= overlap:
        raise ValueError("分块大小必须是大于非负 overlap 的整数")
    boundaries = [match.end() for match in re.finditer(r"[。！？!?；;\n]|\.(?=\s|$)", text)]
    result, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            minimum_end = start + max(overlap + 1, size // 2)
            index = bisect.bisect_right(boundaries, end) - 1
            if index >= 0 and boundaries[index] >= minimum_end:
                end = boundaries[index]
        result.append({"id": f"c{len(result) + 1:04d}", "text": text[start:end],
                       "char_start": start, "char_end": end})
        if end == len(text):
            break
        start = end - overlap
    return result


def light_text(chunk, text):
    """检索表示增加前后各 200 字符邻文，核心正文和证据坐标不变。"""
    start, end = chunk["char_start"], chunk["char_end"]
    if start < 0 or end > len(text) or text[start:end] != chunk["text"]:
        raise ValueError("块坐标与原文不一致")
    return text[max(0, start - 200):min(len(text), end + 200)]


def _merged_intervals(items):
    intervals = []
    for item in items:
        start, end = item["char_start"], item["char_end"]
        if not isinstance(start, int) or not isinstance(end, int) or start < 0 or end <= start:
            raise ValueError("证据和正文块必须使用有效的半开字符区间")
        intervals.append((start, end))
    result = []
    for start, end in sorted(intervals):
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((start, end))
    return result


def evidence_measure(question, chunks):
    """按区间并集计字符覆盖；多跳组需合计，重复出现位置取最佳替代组。"""
    selected = _merged_intervals(chunks)
    best = {"coverage": 0.0, "any": False, "full": False}
    for group in question.get("gold_evidence_sets", []):
        gold = _merged_intervals(group)
        total = sum(end - start for start, end in gold)
        if not total:
            continue
        covered = sum(max(0, min(gold_end, end) - max(gold_start, start))
                      for gold_start, gold_end in gold for start, end in selected)
        measure = {"coverage": covered / total, "any": covered > 0, "full": covered == total}
        if measure["coverage"] > best["coverage"]:
            best = measure
    return best


def budget_chunks(ordered, budget):
    """按排名发送完整块，下一唯一块放不下就停止；重叠正文照实际字符收费。"""
    if not isinstance(budget, int) or budget < 0:
        raise ValueError("正文预算必须是非负整数")
    selected, seen, used = [], set(), 0
    for chunk in ordered:
        if chunk["id"] in seen:
            continue
        seen.add(chunk["id"])
        length = len(chunk["text"])
        if used + length > budget:
            break
        selected.append(chunk)
        used += length
    return selected


def _quantile(values, probability):
    position = (len(values) - 1) * probability
    low = int(position)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (position - low)


def cluster_comparison(base_rows, variant_rows, metric):
    """同题配对、上下文整组抽样；在长度档内重采样，禁止把题目当独立样本。"""
    def indexed(rows):
        mapped = {}
        for row in rows:
            if row["id"] in mapped:
                raise ValueError("比较中的题目 ID 重复")
            value = float(row[metric])
            if not math.isfinite(value):
                raise ValueError("比较指标不是有限数值")
            mapped[row["id"]] = row
        return mapped

    base, variant = indexed(base_rows), indexed(variant_rows)
    if not base or set(base) != set(variant):
        raise ValueError("配对比较必须包含同一批非空题目 ID")
    clusters, story_buckets = defaultdict(list), {}
    for qid, row in base.items():
        other = variant[qid]
        if row["story_id"] != other["story_id"] or row["length_bucket"] != other["length_bucket"]:
            raise ValueError("配对题目的 story 或长度档不一致")
        story_id, bucket = row["story_id"], row["length_bucket"]
        if story_id in story_buckets and story_buckets[story_id] != bucket:
            raise ValueError("同一上下文不能跨多个长度档参与分层抽样")
        story_buckets[story_id] = bucket
        clusters[story_id].append(float(other[metric]) - float(row[metric]))
    strata = defaultdict(list)
    for story_id in sorted(clusters):
        values = clusters[story_id]
        strata[story_buckets[story_id]].append((sum(values), len(values), statistics.mean(values)))
    groups = [strata[bucket] for bucket in sorted(strata)]
    rng, micro_samples, macro_samples = random.Random(BOOTSTRAP_SEED), [], []
    for _ in range(BOOTSTRAP_ITERATIONS):
        delta_sum, question_count, macro_sum, story_count = 0.0, 0, 0.0, 0
        for group in groups:
            for _ in group:
                delta, count, average = group[rng.randrange(len(group))]
                delta_sum += delta
                question_count += count
                macro_sum += average
                story_count += 1
        micro_samples.append(delta_sum / question_count)
        macro_samples.append(macro_sum / story_count)
    micro_samples.sort()
    macro_samples.sort()
    return {"metric": metric, "questions": len(base), "contexts": len(clusters),
            "contexts_by_length_bucket": {bucket: len(group) for bucket, group in sorted(strata.items())},
            "micro_delta": sum(sum(values) for values in clusters.values()) / len(base),
            "micro_ci95": [_quantile(micro_samples, 0.025), _quantile(micro_samples, 0.975)],
            "micro_ci_family95": [_quantile(micro_samples, 0.00625), _quantile(micro_samples, 0.99375)],
            "macro_delta": statistics.mean(statistics.mean(values) for values in clusters.values()),
            "macro_ci95": [_quantile(macro_samples, 0.025), _quantile(macro_samples, 0.975)],
            "macro_ci_family95": [_quantile(macro_samples, 0.00625), _quantile(macro_samples, 0.99375)],
            "family_comparisons": 4,
            "bootstrap_iterations": BOOTSTRAP_ITERATIONS, "seed": BOOTSTRAP_SEED,
            "resampling_unit": "story_id 整组，在 length_bucket 内分层，同题配对差值"}


def lexical_tokens(text):
    """中文按连续汉字二元组，单个汉字保留；英文和数字使用小写词作为备用。"""
    tokens = []
    for match in re.finditer(r"[\u3400-\u4dbf\u4e00-\u9fff]+|[a-zA-Z0-9]+", text):
        term = match.group()
        if term[0].isascii():
            tokens.append("en:" + term.lower())
        elif len(term) == 1:
            tokens.append("zh:" + term)
        else:
            tokens.extend("zh:" + term[index:index + 2] for index in range(len(term) - 1))
    return tokens


class BM25Index:
    """索引仅接收正文检索表示；不接收题目答案或 gold 证据。"""

    def __init__(self, chunks, representations=None):
        self.chunks = chunks
        self.postings = defaultdict(list)
        self.lengths = []
        representations = representations if representations is not None else [chunk["text"] for chunk in chunks]
        if len(chunks) != len(representations):
            raise ValueError("检索表示数量与正文块数量不同")
        for index, text in enumerate(representations):
            terms = Counter(lexical_tokens(text))
            self.lengths.append(sum(terms.values()))
            for term, count in terms.items():
                self.postings[term].append((index, count))
        self.average_length = statistics.mean(self.lengths) if self.lengths else 0.0

    def rank(self, query, limit=56):
        scores = [0.0] * len(self.chunks)
        for term in sorted(set(lexical_tokens(query))):
            postings = self.postings.get(term, [])
            if not postings:
                continue
            inverse_frequency = math.log1p((len(self.chunks) - len(postings) + 0.5) / (len(postings) + 0.5))
            for index, frequency in postings:
                length_ratio = self.lengths[index] / self.average_length if self.average_length else 0.0
                scores[index] += inverse_frequency * frequency * 2.5 / (frequency + 1.5 * (0.25 + 0.75 * length_ratio))
        order = sorted(range(len(self.chunks)), key=lambda index: (-scores[index], self.chunks[index]["id"]))[:limit]
        return [self.chunks[index] for index in order], [scores[index] for index in order]


def evaluate_question(question, index):
    pool, scores = index.rank(question["question"])
    selected = {"pool56": pool, "top10": pool[:10], "budget4k": budget_chunks(pool, 4000),
                "budget8k": budget_chunks(pool, 8000)}
    row = {key: question[key] for key in ("id", "story_id", "length_bucket")}
    row["pool56_scores"] = scores
    for stage, chunks in selected.items():
        row.update({f"{stage}_{key}": value for key, value in evidence_measure(question, chunks).items()})
        row[f"{stage}_ids"] = [chunk["id"] for chunk in chunks]
        row[f"{stage}_usedchars"] = sum(len(chunk["text"]) for chunk in chunks)
    return row


def summarize_rows(rows):
    groups = {"all": rows}
    groups.update({bucket: [row for row in rows if row["length_bucket"] == bucket] for bucket in BUCKETS})
    result = {}
    for bucket, selected in groups.items():
        if not selected:
            continue
        summary = {"questions": len(selected), "contexts": len({row["story_id"] for row in selected})}
        for stage in STAGES:
            for metric in ("coverage", "any", "full"):
                key = f"{stage}_{metric}"
                summary[key] = statistics.mean(row[key] for row in selected)
            summary[f"{stage}_mean_usedchars"] = statistics.mean(row[f"{stage}_usedchars"] for row in selected)
            summary[f"{stage}_mean_chunks"] = statistics.mean(len(row[f"{stage}_ids"]) for row in selected)
        result[bucket] = summary
    return result


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _percent(value):
    return f"{value * 100:.2f}%"


def _delta(value):
    return f"{value * 100:+.2f} pp"


def write_report(result, directory):
    lines = ["# 991 题公开长故事词法辅助诊断", "",
             "本报告是单故事内的本地 BM25 词法检索实验，未使用 BGE、重排模型、LLM 或生产索引。"
             "指标衡量官方参考证据字符覆盖，不是回答准确率，也不能据此判定重度预处理无效。", "",
             "## 冻结实验条件", "",
             "- 数据：CLongEval LStQA 全部 991 题、200 个不同上下文；small 294 / medium 398 / large 299 题。",
             "- 200 个上下文不等于 200 本独立小说；上游未提供书籍身份。长度档不是训练、验证、测试划分。",
             "- raw500 / raw800 / raw1200 按原文分块，overlap 固定 120 字符，窗口后半段向前选句末。",
             "- light800 只给每个核心块的检索表示追加前后各 200 字符原文邻文；返回仍是 800 核心块。",
             "- 未运行 heavy 组；不能用词法变换冒充已有 LLM 富化或重度预处理。",
             "- BM25 k1=1.5、b=0.75；中文连续汉字二元组，英文词备用，同分按块 ID 排序。",
             "- 每题只在其官方上下文检索；候选最多 56 块、top10；4k/8k 从全部排序候选按完整块加入。",
             "- 字符预算包含块间重叠的实际发送字符，重复块 ID 不重复发送；下一完整块放不下即停止。",
             "- gold 只参与检索后的评分，索引不使用答案、参考证据或生成文本。",
             "- coverage 按原文字符区间并集计分，full 要求一组官方参考证据全部覆盖；重复位置是替代组。",
             "- 与 raw800 同题配对；按上下文整组、长度档分层 bootstrap 10,000 次，保留单比较 95% 区间。",
             "- 主要差异表使用四个预定方案比较的 Bonferroni 家族 95% 区间（分位数 0.00625 / 0.99375）。"
             "本地只跑三个比较也保守按四比较家族，不把未经校正的区间当正式决策依据。",
             "- 新增模型 API 调用 0；未改生产数据库、processed 或项目配置。", "",
             "## 主指标：固定正文预算", "",
             "| 长度档 | 方案 | 题数 | 4k 字符覆盖 | 4k 完整覆盖率 | 8k 字符覆盖 | 8k 完整覆盖率 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for bucket in ("all", *BUCKETS):
        for variant in VARIANTS:
            values = result["summaries"][variant][bucket]
            lines.append(f"| {bucket} | {variant} | {values['questions']} | {_percent(values['budget4k_coverage'])} | "
                         f"{_percent(values['budget4k_full'])} | {_percent(values['budget8k_coverage'])} | "
                         f"{_percent(values['budget8k_full'])} |")
    lines.extend(["", "## 与 raw800 的配对差异", "",
                  "以下为全 991 题的题目微平均和 200 个上下文等权宏平均差值；pp 表示百分点。", "",
                  "| 方案 | 指标 | 题微平均差 | 家族 95% CI（4 比较） | 上下文宏平均差 | 家族 95% CI（4 比较） |",
                  "|---|---|---:|---|---:|---|"])
    for variant, comparisons in result["comparisons"].items():
        for comparison in comparisons:
            low, high = comparison["micro_ci_family95"]
            macro_low, macro_high = comparison["macro_ci_family95"]
            lines.append(f"| {variant} | {comparison['metric']} | {_delta(comparison['micro_delta'])} | "
                         f"[{_delta(low)}, {_delta(high)}] | {_delta(comparison['macro_delta'])} | "
                         f"[{_delta(macro_low)}, {_delta(macro_high)}] |")
    lines.extend(["", "## 各阶段覆盖与实际预算", "",
                  "| 方案 | 阶段 | 字符覆盖 | 任意覆盖率 | 完整覆盖率 | 平均发送字符 | 平均块数 |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for variant in VARIANTS:
        values = result["summaries"][variant]["all"]
        for stage in STAGES:
            lines.append(f"| {variant} | {stage} | {_percent(values[stage + '_coverage'])} | "
                         f"{_percent(values[stage + '_any'])} | {_percent(values[stage + '_full'])} | "
                         f"{values[stage + '_mean_usedchars']:.1f} | {values[stage + '_mean_chunks']:.2f} |")
    lines.extend(["", "## 解释边界", "",
                  "CLongEval 的 gold 常是比答案所在句更长的参考段落，coverage/full 衡量该参考段落的完整性，"
                  "不能直接等价为答案是否可回答。轻量邻文表示只改变召回评分，未增加返回正文预算。",
                  "词法结果可用于排查预算、分块和邻文策略，但需要后续使用同一模型的语义召回与重排对照，"
                  "才能迁移到当前 RAG；本轮不提供重度预处理收益、embedding 优劣或最优生产 chunk_size 的结论。", "",
                  "## 可复核产物与哈希", "",
                  "- 每题各阶段候选 ID、字符预算和覆盖：`rows_raw500.json`、`rows_raw800.json`、"
                  "`rows_raw1200.json`、`rows_light800.json`。",
                  "- 每个上下文的核心块坐标：各方案 `chunks_*.json`，不包含答案或 gold。",
                  "- 汇总及配对区间：`results.json`；输入文件及代码 SHA-256：`manifest.json`。",
                  f"- 问题文件 SHA-256：`{result['questions_sha256']}`。",
                  f"- 评测脚本 SHA-256：`{result['code_sha256']}`。", ""])
    (directory / "report.md").write_text("\n".join(lines), encoding="utf-8")


def run(prepared=PREPARED, directory=OUT):
    prepared, directory = Path(prepared), Path(directory)
    question_path = prepared / "questions/CLongEval-LStQA-full.json"
    questions = json.loads(question_path.read_text(encoding="utf-8"))["questions"]
    if len(questions) != 991 or len({q["id"] for q in questions}) != 991:
        raise ValueError("正式评测必须保留全部 991 个唯一官方题目")
    by_story = defaultdict(list)
    for question in questions:
        by_story[question["story_id"]].append(question)
    if len(by_story) != 200:
        raise ValueError("正式评测必须保留全部 200 个不同上下文")
    documents, input_files = {}, [{"path": str(question_path.relative_to(ROOT)), "sha256": sha256(question_path)}]
    for story_id in sorted(by_story):
        path = prepared / "docs/CLongEval-LStQA-full" / (story_id + ".txt")
        text = path.read_text(encoding="utf-8")
        if "ce_story_" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:20] != story_id:
            raise ValueError("正文身份与准备阶段不同")
        documents[story_id] = text
        input_files.append({"path": str(path.relative_to(ROOT)), "sha256": sha256(path)})
        for question in by_story[story_id]:
            if not question["gold_evidence_sets"]:
                raise ValueError("存在无 gold 的正式题目")
            for group in question["gold_evidence_sets"]:
                for span in group:
                    if text[span["char_start"]:span["char_end"]] != question["gold_evidence"]:
                        raise ValueError("gold 与正文坐标不一致")
    directory.mkdir(parents=True, exist_ok=True)
    all_rows, summaries = {}, {}
    for variant, size in VARIANTS.items():
        rows, chunk_metadata = [], {}
        for number, story_id in enumerate(sorted(by_story), 1):
            text = documents[story_id]
            chunks = chunks_for(text, size)
            representations = [light_text(chunk, text) for chunk in chunks] if variant == "light800" else None
            index = BM25Index(chunks, representations)
            rows.extend(evaluate_question(question, index) for question in by_story[story_id])
            chunk_metadata[story_id] = [{key: value for key, value in chunk.items() if key != "text"} for chunk in chunks]
            if number % 50 == 0:
                print(f"{variant}: {number}/200 个上下文完成", flush=True)
        rows.sort(key=lambda row: row["id"])
        all_rows[variant] = rows
        summaries[variant] = summarize_rows(rows)
        write_json(directory / f"rows_{variant}.json", rows)
        write_json(directory / f"chunks_{variant}.json", chunk_metadata)
    comparisons = {}
    for variant in VARIANTS:
        if variant == "raw800":
            continue
        print(f"配对 bootstrap: {variant}", flush=True)
        comparisons[variant] = [cluster_comparison(all_rows["raw800"], all_rows[variant], metric)
                               for metric in ("budget4k_coverage", "budget4k_full", "budget8k_coverage", "budget8k_full")]
    code_hash = sha256(__file__)
    manifest = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "input_files": input_files,
                "code_sha256": code_hash, "new_model_api_calls": 0, "questions": 991, "contexts": 200,
                "variants": VARIANTS, "overlap": 120, "light_neighbor_chars_each_side": 200,
                "bm25": {"k1": 1.5, "b": 0.75}, "pool_size": 56, "top_k": 10,
                "body_budgets": [4000, 8000], "heavy_status": "未运行，不能用词法方案伪造重度预处理"}
    result = {"evaluation_type": "单故事内 BM25 词法辅助诊断，不是模型或回答准确率评测",
              "questions_sha256": input_files[0]["sha256"], "code_sha256": code_hash,
              "summaries": summaries, "comparisons": comparisons, "new_model_api_calls": 0}
    write_json(directory / "manifest.json", manifest)
    write_json(directory / "results.json", result)
    write_report(result, directory)
    print(f"完成：{directory}", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    run(directory=args.output)
