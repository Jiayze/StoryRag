"""仅汇总冻结预实验的盲审与实际账本；不调用服务、不推断事实评分。"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "eval/experiments/answer_scope_pilot"
VARIANTS = ("baseline", "candidate")
BOOKS = ("哈利波特", "美国众神")
PRIMARY = "core_complete_and_factually_supported"
FIELDS = ("core_complete", "all_claims_supported", "quote_text_valid", "quote_supports_answer",
          "source_locations_valid", "appropriate_abstention")
BOOTSTRAP_SEED = 20261002
BOOTSTRAP_ITERATIONS = 5000


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def validate_population(prepared):
    questions = prepared["questions"]
    by_id = {row["id"]: row for row in questions}
    ordinary = [row for row in questions if row["case_type"] == "evidence_provided"]
    masked = [row for row in questions if row["case_type"] == "evidence_removed"]
    if len(by_id) != 44 or len(questions) != 44 or len(ordinary) != 40 or len(masked) != 4:
        raise ValueError("冻结题单须包含40普通题及4个同题缺证据条件，题号唯一")
    if Counter(row["corpus"] for row in ordinary) != Counter({book: 20 for book in BOOKS}):
        raise ValueError("普通题须两部书各20题")
    if len({(row["corpus"], row["event_id"]) for row in ordinary}) != 40:
        raise ValueError("普通题事件重复，不能扩大独立题数")
    if {row["id"] for row in prepared["development"]} & set(by_id):
        raise ValueError("开发题不能混入新题")
    for row in ordinary:
        if row["new_question"] is not True or not row["resampling_group"]:
            raise ValueError("普通题缺少新题标记或章节分组")
    for row in masked:
        parent = by_id.get(row.get("parent_id"), {})
        if row["new_question"] is not False or parent.get("case_type") != "evidence_provided":
            raise ValueError("缺证据条件必须关联普通题，不是新增题")
        if any(row[key] != parent[key] for key in ("corpus", "event_id", "resampling_group")):
            raise ValueError("缺证据条件必须沿用父题的事件与章节组")
    if len({row["resampling_group"] for row in questions}) != prepared["chapter_groups"]:
        raise ValueError("章节组覆盖与冻结统计不一致")
    return by_id


def validate_reviews(prepared, blind_key, blind_review, review_files):
    """严格检查评分完整性；具体类别判断全部来自盲审文件。"""
    questions = validate_population(prepared)
    expected = {f"{variant}:{qid}" for qid in questions for variant in VARIANTS}
    if not isinstance(blind_key, dict) or len(blind_key) != 88 or set(blind_key.values()) != expected:
        raise ValueError("盲化映射必须唯一覆盖88个版本与题目条件")
    if not isinstance(blind_review, list) or len(blind_review) != 88:
        raise ValueError("盲审导出必须包含88条")
    exported = {row["blind_id"]: row for row in blind_review}
    if len(exported) != 88 or set(exported) != set(blind_key):
        raise ValueError("盲审导出题号重复或与映射不匹配")
    for blind_id, row in exported.items():
        question = questions[blind_key[blind_id].split(":", 1)[1]]
        for field in ("question", "required_facts", "case_type", "context_text"):
            if row[field] != question[field]:
                raise ValueError(f"{blind_id}盲审导出与冻结输入不一致：{field}")
    scored = {}
    for book, reviews in review_files.items():
        if not isinstance(reviews, list):
            raise ValueError("评分文件必须为列表")
        for row in reviews:
            if not isinstance(row, dict) or set(row) != {"blind_id", "notes", *FIELDS}:
                raise ValueError("评分字段不完整或出现未约定字段")
            blind_id = row["blind_id"]
            if blind_id in scored:
                raise ValueError(f"评分重复：{blind_id}")
            if blind_id not in exported:
                raise ValueError(f"评分未匹配盲审导出：{blind_id}")
            question = questions[blind_key[blind_id].split(":", 1)[1]]
            if question["corpus"] != book:
                raise ValueError(f"评分文件混入其他书：{blind_id}")
            is_masked = question["case_type"] == "evidence_removed"
            for field in FIELDS:
                value = row[field]
                nullable = (field == "core_complete" and is_masked) or (
                    field == "appropriate_abstention" and not is_masked)
                if type(value) is not bool and not (nullable and value is None):
                    raise ValueError(f"{blind_id}评分必须为布尔值或约定的null：{field}")
            if not isinstance(row["notes"], list) or any(not isinstance(note, str) for note in row["notes"]):
                raise ValueError(f"{blind_id}notes必须为字符串列表")
            scored[blind_id] = row
    if len(scored) != 88 or set(scored) != set(exported):
        raise ValueError("评分缺失，必须完整覆盖88条盲审导出")
    return {blind_key[blind_id]: row for blind_id, row in scored.items()}


def exact_mcnemar(improved, regressed):
    """分歧对在零假设下服从二项分布，计算组合式精确双侧p值。"""
    discordant = improved + regressed
    if not discordant:
        return 1.0
    tail = sum(math.comb(discordant, count) for count in range(min(improved, regressed) + 1))
    return min(1.0, 2 * tail / (2 ** discordant))


def paired_metric(pairs):
    available = [(baseline, candidate) for baseline, candidate in pairs
                 if baseline is not None and candidate is not None]
    improved = sum(not baseline and candidate for baseline, candidate in available)
    regressed = sum(baseline and not candidate for baseline, candidate in available)
    n = len(available)
    return {"n": n, "baseline_pass": sum(baseline for baseline, _ in available),
            "candidate_pass": sum(candidate for _, candidate in available),
            "improved": improved, "regressed": regressed, "tied": n - improved - regressed,
            "both_pass": sum(baseline and candidate for baseline, candidate in available),
            "both_fail": sum(not baseline and not candidate for baseline, candidate in available),
            "delta": (improved - regressed) / n if n else None,
            "exact_two_sided_mcnemar_p": exact_mcnemar(improved, regressed) if n else None}


def make_pairs(prepared, scored):
    pairs = []
    for question in prepared["questions"]:
        row = {key: question[key] for key in ("id", "corpus", "event_id", "case_type", "resampling_group")}
        row["parent_id"] = question.get("parent_id")
        row["metrics"] = {}
        for variant in VARIANTS:
            review = scored[f"{variant}:{question['id']}"]
            row[variant] = {key: review[key] for key in ("blind_id", "notes", *FIELDS)}
            # 缺证据条件绝不计算普通题主指标，即使审查文件记录了核心字段。
            row[variant][PRIMARY] = (review["core_complete"] and review["all_claims_supported"]
                                     if question["case_type"] == "evidence_provided" else None)
        for metric in (PRIMARY, *FIELDS):
            baseline, candidate = (row[variant][metric] for variant in VARIANTS)
            change = (None if baseline is None or candidate is None else
                      "improved" if candidate > baseline else "regressed" if candidate < baseline else "tied")
            row["metrics"][metric] = {"baseline": baseline, "candidate": candidate, "change": change}
        pairs.append(row)
    return pairs


def aggregate(pairs, metrics):
    result = {"conditions": len(pairs), "metrics": {}}
    for metric in metrics:
        counts = {}
        for variant in VARIANTS:
            values = [row[variant][metric] for row in pairs if row[variant][metric] is not None]
            counts[variant] = {"pass": sum(values), "fail": len(values) - sum(values),
                               "n": len(values), "rate": sum(values) / len(values) if values else None}
        counts["paired"] = paired_metric([(row["baseline"][metric], row["candidate"][metric]) for row in pairs])
        result["metrics"][metric] = counts
    return result


def quantile(values, probability):
    values = sorted(values)
    index = (len(values) - 1) * probability
    lo = math.floor(index)
    return values[lo] + (values[min(lo + 1, len(values) - 1)] - values[lo]) * (index - lo)


def cluster_bootstrap(pairs, seed=BOOTSTRAP_SEED, iterations=BOOTSTRAP_ITERATIONS):
    """各书重抽同数量章节组，整组保留题目，再按题数求均值。"""
    groups = {book: defaultdict(list) for book in BOOKS}
    for row in pairs:
        if row["case_type"] != "evidence_provided":
            continue
        groups[row["corpus"]][row["resampling_group"]].append(
            int(row["candidate"][PRIMARY]) - int(row["baseline"][PRIMARY]))
    if any(not groups[book] for book in BOOKS):
        raise ValueError("分层bootstrap要求两部书均有普通题章节组")
    rng = random.Random(seed)
    draws, by_book = [], {book: [] for book in BOOKS}
    for _ in range(iterations):
        for book in BOOKS:
            clusters = [groups[book][key] for key in sorted(groups[book])]
            sampled = [clusters[rng.randrange(len(clusters))] for _ in clusters]
            by_book[book].append(sum(sum(cluster) for cluster in sampled) / sum(map(len, sampled)))
        draws.append(sum(by_book[book][-1] for book in BOOKS) / 2)
    estimates = {book: sum(sum(cluster) for cluster in groups[book].values()) /
                 sum(map(len, groups[book].values())) for book in BOOKS}
    return {"metric": PRIMARY, "seed": seed, "iterations": iterations, "book_weights": {book: 0.5 for book in BOOKS},
            "resampling_unit": "resampling_group；每书有放回抽整个章节组，题数加权",
            "estimate": sum(estimates.values()) / 2, "ci95": [quantile(draws, 0.025), quantile(draws, 0.975)],
            "by_book": {book: {"estimate": estimates[book],
                               "ci95": [quantile(by_book[book], 0.025), quantile(by_book[book], 0.975)],
                               "chapter_groups": len(groups[book]),
                               "cluster_question_counts": {key: len(value) for key, value in sorted(groups[book].items())}}
                        for book in BOOKS}}


def request_hash(messages, plan):
    # 与RecordedClient.create实际使用的完整请求缓存键保持一致，不创建客户端。
    kwargs = {"model": plan["model"], "messages": messages, "temperature": 0.1,
              "response_format": {"type": "json_object"}, "max_tokens": 2048, "reasoning_effort": "none"}
    return digest([plan["endpoint"], plan["model"], kwargs])


def cost_summary(rows):
    seconds = [row["seconds"] for row in rows]
    return {"actual_calls": len(rows), "input_tokens": sum(row["usage"]["prompt_tokens"] for row in rows),
            "output_tokens": sum(row["usage"]["completion_tokens"] for row in rows),
            "total_tokens": sum(row["usage"]["total_tokens"] for row in rows),
            "input_cache_hit_tokens": sum(row["usage"].get("prompt_cache_hit_tokens", 0) for row in rows),
            "input_cache_miss_tokens": sum(row["usage"].get("prompt_cache_miss_tokens", 0) for row in rows),
            "seconds_total": sum(seconds), "seconds_mean": statistics.mean(seconds),
            "seconds_median": statistics.median(seconds), "seconds_p95": quantile(seconds, 0.95)}


def audit_answers_and_costs(out, prepared, plan, blind_key, blind_review, pilot):
    """用冻结消息复算账本键，只统计实际请求；缓存回放不增加调用或延迟样本。"""
    all_rows, costs = [], {}
    exports = {row["blind_id"]: row for row in blind_review}
    blind_by_key = {key: blind_id for blind_id, key in blind_key.items()}
    for phase, expected_calls in (("development", 12), ("pilot", 88)):
        ledger, answers = (read_json(out / f"{phase}_{name}.json") for name in ("attempts", "answers"))
        by_sha = {row["sha256"]: row for row in ledger}
        if len(ledger) != expected_calls or len(by_sha) != expected_calls or any(row["status"] != "complete" for row in ledger):
            raise ValueError(f"{phase}实际调用账本不完整、重复或调用数不符合计划")
        keyed, used = {}, set()
        for question in prepared["development"] if phase == "development" else prepared["questions"]:
            for variant in ("candidate",) if phase == "development" else VARIANTS:
                key = f"{variant}:{question['id']}"
                if phase == "development":
                    messages = copy.deepcopy(question["baseline_messages"])
                    messages[0]["content"] += pilot.SCOPE_INSTRUCTION
                else:
                    messages = pilot.make_messages(question, variant, prepared["prompts"])
                answer = answers.get(key, {})
                if answer.get("context_sha256") != question["context_sha256"] or answer.get("input_sha256") != digest(messages):
                    raise ValueError(f"{phase}:{key}回答输入或上下文hash不匹配")
                if phase == "pilot" and answer["response"] != exports[blind_by_key[key]]["response"]:
                    raise ValueError(f"{key}盲审导出回答与冻结回答不一致")
                sha = request_hash(messages, plan)
                if sha not in by_sha or sha in used:
                    raise ValueError(f"{phase}:{key}无法唯一对应实际调用账本")
                used.add(sha)
                entry = by_sha[sha]
                if type(entry.get("seconds")) not in (int, float) or not math.isfinite(entry["seconds"]) or entry["seconds"] < 0:
                    raise ValueError("账本缺少有效实际耗时")
                for token in ("prompt_tokens", "completion_tokens", "total_tokens"):
                    if type(entry.get("usage", {}).get(token)) is not int or entry["usage"][token] < 0:
                        raise ValueError("账本缺少实际usage，不能用估算代替")
                keyed[key] = entry | {"variant": variant, "question_id": question["id"],
                                      "is_blocked": answer["response"].get("is_blocked", False)}
        if set(answers) != set(keyed) or used != set(by_sha):
            raise ValueError(f"{phase}回答与账本没有完整一一对应")
        rows = list(keyed.values())
        costs[phase] = {"total": cost_summary(rows),
                        "by_variant": {variant: cost_summary([row for row in rows if row["variant"] == variant])
                                       for variant in VARIANTS if any(row["variant"] == variant for row in rows)},
                        "guardrail_blocked_by_variant": {variant: sum(row["is_blocked"] for row in rows if row["variant"] == variant)
                                                        for variant in VARIANTS},
                        "requests": [{key: row[key] for key in ("variant", "question_id", "sha256", "usage", "seconds")}
                                     for row in rows]}
        all_rows.extend(rows)
    if len(all_rows) != 100 or plan["max_answer_calls"] != 100 or plan["pilot_calls"] != 88 or plan["development_calls"] != 12:
        raise ValueError("所有实际服务调用须合计100次且匹配冻结计划")
    costs["all_actual_calls"] = cost_summary(all_rows)
    costs["all_by_variant"] = {variant: cost_summary([row for row in all_rows if row["variant"] == variant]) for variant in VARIANTS}
    costs["latency_scope"] = "账本中的实际请求耗时；包含服务端提示缓存命中，不包含本地缓存回放，也不是独立冷服务延迟"
    return costs


def report(out=OUT):
    sys.path.insert(0, str(ROOT / "eval" / "runners"))
    import evaluate_answer_scope_pilot as pilot

    pilot.OUT = out
    prepared = pilot.verify_frozen()
    plan = read_json(out / "service_plan.json")
    adjustments = read_json(out / "scoring_adjustments_v1.json")
    if plan["input_sha256"] != prepared["input_sha256"] or adjustments["frozen_input_sha256"] != prepared["input_sha256"]:
        raise ValueError("服务计划或评分修订与冻结输入不匹配")
    blind_key, blind_review = (read_json(out / name) for name in ("blind_key.json", "blind_review.json"))
    scored = validate_reviews(prepared, blind_key, blind_review,
                              {"哈利波特": read_json(out / "review_hp.json"), "美国众神": read_json(out / "review_ag.json")})
    pairs = make_pairs(prepared, scored)
    ordinary = [row for row in pairs if row["case_type"] == "evidence_provided"]
    masked = [row for row in pairs if row["case_type"] == "evidence_removed"]
    sensitive = [row for row in ordinary if row["id"] != "pilot-hp-16"]
    ordinary_metrics = (PRIMARY, *FIELDS)
    masked_metrics = tuple(field for field in FIELDS if field != "core_complete")
    summary = {"purpose": prepared["purpose"], "primary_definition": "core_complete AND all_claims_supported；仅普通40题",
               "validation": {"frozen_input_sha256": prepared["input_sha256"], "formal_db_hash": prepared["formal_db_hash"],
                              "input_and_formal_db_hash_verified": True, "answers_and_contexts_verified": True,
                              "blind_scores": len(scored), "new_questions": len(ordinary), "distinct_annotated_events": 40,
                              "conditions": len(pairs), "masked_conditions": len(masked), "chapter_groups": prepared["chapter_groups"],
                              "scoring_adjustments_version": adjustments["version"]},
               "ordinary": {"overall": aggregate(ordinary, ordinary_metrics),
                            "by_book": {book: aggregate([row for row in ordinary if row["corpus"] == book], ordinary_metrics) for book in BOOKS},
                            "primary_cluster_bootstrap": cluster_bootstrap(ordinary)},
               "masked": {"not_new_independent_questions": True, "overall": aggregate(masked, masked_metrics),
                          "by_book": {book: aggregate([row for row in masked if row["corpus"] == book], masked_metrics) for book in BOOKS}},
               "sensitivity_excluding_hp16": {"excluded": "pilot-hp-16", "overall": aggregate(sensitive, (PRIMARY,)),
                                              "by_book": {book: aggregate([row for row in sensitive if row["corpus"] == book], (PRIMARY,)) for book in BOOKS},
                                              "primary_cluster_bootstrap": cluster_bootstrap(sensitive)},
               "development_audit": read_json(out / "development_audit.json"),
               "actual_service_usage": audit_answers_and_costs(out, prepared, plan, blind_key, blind_review, pilot),
               "limitations": [prepared["independence_limitations"], "代理盲审不是独立人工盲测；事实评分直接取自盲审，不自动推断。",
                               "开发12题仅报告原development_audit，未并入普通40题；低可信标记不代替主指标。",
                               "McNemar精确检验以题目配对，章节依赖主要由分层章节组bootstrap呈现；预实验不能证明泛化收益。"]}
    summary["file_sha256"] = {name: hashlib.sha256((out / name).read_bytes()).hexdigest()
                               for name in ("prepared.json", "service_plan.json", "rubric.md", "scoring_adjustments_v1.json",
                                            "blind_key.json", "blind_review.json", "review_hp.json", "review_ag.json",
                                            "development_audit.json", "development_attempts.json", "pilot_attempts.json")}
    for filename, payload in (("summary.json", summary), ("paired_results.json", pairs)):
        (out / filename).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    result = report(args.out.resolve())
    print(json.dumps({"new_questions": result["validation"]["new_questions"], "blind_scores": result["validation"]["blind_scores"],
                      "actual_calls": result["actual_service_usage"]["all_actual_calls"]["actual_calls"],
                      "outputs": ["summary.json", "paired_results.json"]}, ensure_ascii=False))
