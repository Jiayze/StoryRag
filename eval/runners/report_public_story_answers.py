"""全部四组回答及独立盲审完整后，生成配对回答效果报告；不会补发请求。"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval" / "runners"))
from eval.runners.evaluate_public_story_contexts import paired_comparison
from eval.runners.prepare_public_story_answer_run import CONFIGS, OUT, digest, write_json
from eval.runners.run_public_story_answers import AnswerRun, qa_f1_zh_score

REVIEW_FIELDS = ("core_correct", "core_supported", "all_claims_supported", "quote_supports_answer",
                 "source_locations_valid", "appropriate_abstention")


def reviewed_rows(run, answers, payload, blind_key):
    """复核盲审身份、不可编辑内容及全部人工评分，防止部分样本或映射错位。"""
    if payload.get("manifest_sha256") != run.manifest_sha256 or payload.get("primary") != "core_correct_and_supported":
        raise ValueError("盲审文件与冻结清单或主指标不符")
    ordered = sorted(answers["rows"], key=lambda row: digest(["blind-review", row["id"], row["config"]]))
    expected_key = {f"blind-{index+1:04d}": {k: row[k] for k in ("id", "config", "cache_key")}
                    for index, row in enumerate(ordered)}
    if blind_key != expected_key:
        raise ValueError("盲审映射与全部冻结回答不符")
    items = payload.get("items", [])
    if len(items) != len(ordered) or {item.get("blind_id") for item in items} != set(expected_key):
        raise ValueError("必须完成全部四组同题盲审，不能用部分题目生成主指标")
    inputs = {(row["id"], row["config"]): row for row in run.rows}
    outputs = {(row["id"], row["config"]): row for row in answers["rows"]}
    gold = {row["id"]: row for row in run.gold}
    result, core_by_payload = [], {}
    for item in items:
        identity = expected_key[item["blind_id"]]
        qid, config = identity["id"], identity["config"]
        source, answer, reference = inputs[(qid, config)], outputs[(qid, config)], gold[qid]
        references = reference.get("gold_answers") or [reference["gold_answer"]]
        expected = {"question": source["question"], "reference_answers": references,
                    "reference_evidence": reference["gold_evidence"], "context_text": source["context_text"],
                    "segments": [{k: segment[k] for k in ("char_start", "char_end", "text")}
                                 for segment in source["segments"]],
                    "response": answer["response"], "model_answer": answer["model_answer"]}
        if set(item) != set(expected) | {"blind_id", "review"} or any(item[k] != value for k, value in expected.items()):
            raise ValueError("盲审只能填写review，问题、参考答案、上下文及最终回答不能修改")
        review = item["review"]
        if not isinstance(review, dict) or set(review) != set(REVIEW_FIELDS) | {"notes"} or any(
            type(review[field]) is not bool for field in REVIEW_FIELDS
        ) or not isinstance(review["notes"], list) or any(not isinstance(note, str) for note in review["notes"]):
            raise ValueError("全部六项盲审必须填写布尔值，notes必须是字符串列表")
        if review["source_locations_valid"] and not answer["source_locations_valid"]:
            raise ValueError("人工来源有效评分与原文坐标校验矛盾：无引用正答或跨断片引用不能记为有效")
        payload_identity = (qid, identity["cache_key"])
        core = (review["core_correct"], review["core_supported"])
        if payload_identity in core_by_payload and core_by_payload[payload_identity] != core:
            raise ValueError("同题同完整payload的核心盲审判定不一致，请复核后再生成报告")
        core_by_payload[payload_identity] = core
        result.append({"id": qid, "config": config, "story_id": source["story_id"],
                       "length_bucket": source["length_bucket"],
                       "primary": review["core_correct"] and review["core_supported"], "review": review,
                       "qa_f1": max(qa_f1_zh_score(answer["response"]["answer"], ref) for ref in references),
                       "raw_model_qa_f1": max(qa_f1_zh_score(answer["model_answer"], ref) for ref in references),
                       "is_blocked": answer["response"]["is_blocked"],
                       "source_locations_valid": answer["source_locations_valid"]})
    return result


def summarize(rows):
    """同时保留按题平均及先按context平均，篇幅档用同一口径。"""
    result = {"questions": len(rows), "contexts": len({row["story_id"] for row in rows})}
    for field in ("primary", "qa_f1", "raw_model_qa_f1"):
        contexts = defaultdict(list)
        for row in rows:
            contexts[row["story_id"]].append(row[field])
        result[field] = {"micro": statistics.mean(row[field] for row in rows),
                         "macro": statistics.mean(statistics.mean(values) for values in contexts.values())}
    result.update(primary_correct_and_supported=sum(row["primary"] for row in rows),
                  blocked_count=sum(row["is_blocked"] for row in rows),
                  invalid_source_count=sum(not row["source_locations_valid"] for row in rows),
                  review_counts={field: sum(row["review"][field] for row in rows) for field in REVIEW_FIELDS})
    return result


def primary_comparison(base_rows, variant_rows):
    """复用按context整组、篇幅档内重采样；三个预定候选共享Bonferroni家族校正。"""
    converted = [[{k: row[k] for k in ("id", "story_id", "length_bucket")} |
                  {"metrics": {"coverage": float(row["primary"])}} for row in rows]
                 for rows in (base_rows, variant_rows)]
    result = paired_comparison(*converted, family_comparisons=3)
    result["family_endpoint"] = "core_correct_and_supported context macro"
    result["paired_counts"] = paired_transitions(base_rows, variant_rows)["counts"]
    lo, hi = result["macro_ci_family95"]
    result["evidence"] = "improvement" if lo > 0 else "harm" if hi < 0 else "inconclusive"
    return result


def paired_transitions(base_rows, variant_rows):
    """保留同题变对和变错的四格表及题号，作为长上下文影响的解释性诊断。"""
    base, variant = {row["id"]: row for row in base_rows}, {row["id"]: row for row in variant_rows}
    if not base or len(base) != len(base_rows) or len(variant) != len(variant_rows) or set(base) != set(variant):
        raise ValueError("转移统计必须使用同一非空唯一题集")
    counts = {key: 0 for key in ("both_correct", "both_wrong", "baseline_correct_variant_wrong",
                                 "baseline_wrong_variant_correct")}
    became_wrong, became_correct = [], []
    for qid in sorted(base):
        before, after = base[qid], variant[qid]
        if any(before[key] != after[key] for key in ("story_id", "length_bucket")):
            raise ValueError("转移统计的上下文或篇幅档错位")
        a, b = before["primary"], after["primary"]
        key = "both_correct" if a and b else "both_wrong" if not a and not b else (
            "baseline_correct_variant_wrong" if a else "baseline_wrong_variant_correct")
        counts[key] += 1
        if a != b:
            (became_wrong if a else became_correct).append({k: before[k] for k in ("id", "story_id", "length_bucket")})
    return {"questions": len(base), "counts": counts, "became_wrong": became_wrong, "became_correct": became_correct}


def report(out=OUT, reviews_path=None):
    """只读完整缓存及盲审输入；校验全部通过后才写最终报告。"""
    run = AnswerRun(out)
    answers = run.complete_answers()
    reviews_path = Path(reviews_path) if reviews_path else run.out / "blind_review.json"
    payload = json.loads(reviews_path.read_text(encoding="utf-8"))
    blind_key = json.loads((run.out / "blind_key.json").read_text(encoding="utf-8"))
    rows = reviewed_rows(run, answers, payload, blind_key)
    grouped = {config: [row for row in rows if row["config"] == config] for config in CONFIGS}
    groups = {config: summarize(values) for config, values in grouped.items()}
    by_bucket = {bucket: {config: summarize([row for row in values if row["length_bucket"] == bucket])
                          for config, values in grouped.items()}
                 for bucket in sorted({row["length_bucket"] for row in rows})}
    comparisons = {config: primary_comparison(grouped["baseline8k"], grouped[config]) for config in CONFIGS[1:]}
    long_context_transitions = paired_transitions(grouped["candidate8k"], grouped["candidate16k"])
    attempts = run.ledger["attempts"]
    usage = {"logical_answers": len(rows), "unique_payloads": run.manifest["unique_payloads"],
             "cached_unique": answers["cached_unique"], "new_requests": 0,
             "attempted_requests": len(attempts), "attempt_status_counts": dict(Counter(row["status"] for row in attempts)),
             "input_chars_attempted": sum(row["input_chars"] for row in attempts),
             "completion_tokens_recorded": sum((row.get("usage") or {}).get("completion_tokens", 0) for row in attempts),
             "requests_without_returned_usage": sum(row.get("usage") is None for row in attempts)}
    result = {"manifest_sha256": run.manifest_sha256, "complete": True,
              "primary": {"metric": "core_correct_and_supported", "target": "最终交付response.answer",
                          "groups": groups, "comparisons": comparisons},
              "by_length_bucket": by_bucket, "usage": usage, "rows": rows,
              "long_context_diagnostic": {"comparison": "candidate8k_to_candidate16k",
                                          "status": "解释性诊断，不新增显著端点", **long_context_transitions},
              "method": {"unit": "fraction", "primary_estimand": "context macro",
                         "secondary_estimand": "question micro", "bootstrap_iterations": 10000,
                         "bootstrap_seed": 20261004, "resampling": "同题差值按context整组、篇幅档内分层重采样",
                         "family_comparisons": 3, "family_correction": "三个候选对同一baseline的宏主指标Bonferroni区间",
                         "qa_f1_target": "最终交付response.answer", "raw_model_qa_f1_target": "guard前model_answer，仅诊断",
                         "grounding_rule": "保持原应用交付规则；独立坐标审计判跨断片引用无效，不新增阻断",
                         "candidate_selection": run.manifest["candidate_selection"],
                         "generalization": "本轮991题调参与回答对照，不能声称独立留出泛化"}}
    lines = ["# 991题四组回答效果报告", "",
             f"全部{groups['baseline8k']['questions']}题、{groups['baseline8k']['contexts']}个context及四组独立盲审均完整。",
             "主指标只判断最终交付回答的核心正确且获提供原文支持；F1为辅助指标，guard前原模型F1仅用于诊断。", "",
             "| 方案 | 主指标宏平均% | 主指标按题% | 正确有据题数 | 交付F1% | 原模型F1%（诊断） | 被guard标记 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for config, summary in groups.items():
        lines.append(f"| {config} | {summary['primary']['macro']*100:.2f} | {summary['primary']['micro']*100:.2f} | "
                     f"{summary['primary_correct_and_supported']} | {summary['qa_f1']['micro']*100:.2f} | "
                     f"{summary['raw_model_qa_f1']['micro']*100:.2f} | {summary['blocked_count']} |")
    lines += ["", "| 对baseline8k的配对比较 | 主指标宏增益（百分点） | 家族校正95%区间 | 统计证据 |",
              "| --- | ---: | ---: | --- |"]
    evidence = {"improvement": "可观察提升", "harm": "可观察下降", "inconclusive": "区间跨零，无法确定变化方向"}
    for config, comparison in comparisons.items():
        lo, hi = comparison["macro_ci_family95"]
        lines.append(f"| {config} | {comparison['macro_delta']*100:+.2f} | [{lo*100:+.2f}, {hi*100:+.2f}] | "
                     f"{evidence[comparison['evidence']]} |")
    transitions = long_context_transitions["counts"]
    lines += ["", "同一候选来源和装填方式，8K增至16K的同题转移（解释性诊断）：",
              f"两者均正确有据{transitions['both_correct']}题，两者均未达主指标{transitions['both_wrong']}题；",
              f"8K正确有据、16K变错或无据{transitions['baseline_correct_variant_wrong']}题，",
              f"8K未达主指标、16K变正确有据{transitions['baseline_wrong_variant_correct']}题。",
              "两类变动题号及篇幅档保留在JSON，可检查更长上下文救回与损害的具体原因；不新增显著性端点。"]
    lines += ["", "| 方案 | 来源坐标有效（自动） | 引用支持最终答案（盲审） | 全部断言有据（盲审） |",
              "| --- | ---: | ---: | ---: |"]
    for config, summary in groups.items():
        lines.append(f"| {config} | {summary['questions']-summary['invalid_source_count']}/{summary['questions']} | "
                     f"{summary['review_counts']['quote_supports_answer']}/{summary['questions']} | "
                     f"{summary['review_counts']['all_claims_supported']}/{summary['questions']} |")
    lines += ["", "来源有效与核心事实有据分开统计；引用文字存在不自动代表支持答案。无引用拒答的来源可记不适用通过。",
              "本轮保留原应用guard；跨断片拼接引用即使被原guard放行，独立来源坐标审计仍判无效。", "",
              "按context整组、篇幅档内分层抽样10,000次，相同种子保证配对。三个预定候选的宏主指标区间做家族校正；",
              "各篇幅档及按题结果保留在JSON中，用于解释变化，不能再将筛出的最好子组当独立显著结果。",
              "8K/12K/16K是否改善回答由主指标判断；召回覆盖提升或更长输入不能代替该结论。", "",
              f"逻辑回答{len(rows):,}，唯一payload {usage['unique_payloads']:,}，实际尝试{usage['attempted_requests']:,}次。",
              f"尝试输入正文字符{usage['input_chars_attempted']:,}，已记录输出{usage['completion_tokens_recorded']:,} tokens；",
              f"未返回usage的请求{usage['requests_without_returned_usage']:,}次，其输出量未知；报告新增API请求0。",
              "筛选与本轮回答使用同一991题，不声称独立留出泛化效果。", "",
              f"冻结manifest SHA256：`{run.manifest_sha256}`。"]
    write_json(run.out / "final_report.json", result)
    (run.out / "final_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--reviews", type=Path)
    args = parser.parse_args()
    result = report(args.out, args.reviews)
    print(json.dumps({"complete": result["complete"], "new_requests": 0,
                      "comparisons": result["primary"]["comparisons"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
