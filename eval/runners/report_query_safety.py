"""生成查询与护栏修复报告，区分核心完整度、附加句错误和引用标记。"""

from __future__ import annotations

import collections
import json
import re

import evaluate_lightweight_scheme as experiment
import evaluate_query_safety as safety
from evaluate_retrieval_optimization import write_json

BASE, OUT = safety.BASE, safety.OUT


def grade_counts(answers, exceptions, default):
    grades = collections.Counter(exceptions.get(key, {}).get("grade", default) for key in answers)
    return {"complete_core": grades["complete_core_answer"],
            "partial": sum(n for key,n in grades.items() if key.startswith("partial")),
            "other_failure": sum(n for key,n in grades.items() if key != "complete_core_answer" and not key.startswith("partial")),
            "low_confidence": sum(r["response"]["is_blocked"] for r in answers.values())}


def main():
    def read(name):
        return safety.read(OUT, name)
    prior = safety.read(BASE, "query_results.json")
    final = read("query_results.json")
    audit, answers, preliminary = read("answer_audit.json"), read("answers_refined.json"), read("answers.json")
    qids = set(audit["reviewed_ids"])
    if set(answers) != qids or set(preliminary) != qids or len(qids) != 49 or not all(r["valid"] for r in final):
        raise ValueError("完整检索、回答和审查未完成")
    for row in final:
        for qid, record in row["records"].items():
            if answers[qid]["context_sha256"] != experiment.digest(record["context_text"]):
                raise ValueError("回答上下文不一致")
    if experiment.formal_hash() != read("prepared.json")["formal_db_hash"]:
        raise ValueError("正式库指纹变化")
    test_log = (OUT / "tests.log").read_text(encoding="utf-8-sig")
    passed = re.search(r"(\d+) passed", test_log)
    if not passed or re.search(r"\d+ (?:failed|error)", test_log):
        raise ValueError("回归未通过")
    if "All checks passed!" not in (OUT / "lint.log").read_text(encoding="utf-8-sig"):
        raise ValueError("静态检查未通过")
    old_audit = safety.read(BASE, "answer_audit.json")
    old_answers = {key:value for key,value in safety.read(BASE, "answers.json").items() if key.startswith("on:")}
    baseline_grades = old_audit["exceptions"] | audit["baseline_adjustments"]
    stats = {"prior_on": grade_counts(old_answers, baseline_grades, old_audit["default_grade_after_review"]),
             "preliminary": grade_counts(preliminary, audit["preliminary_exceptions"], audit["default_grade"]),
             "final": grade_counts(answers, audit["final_exceptions"], audit["default_grade"])}
    replay = read("validation_replay.json")
    replay_stats = {mode: {"before": sum(v["previous_blocked"] for k,v in replay.items() if k.startswith(mode+":")),
                          "after": sum(v["response"]["is_blocked"] for k,v in replay.items() if k.startswith(mode+":"))}
                    for mode in ("off", "on")}
    costs = {}
    for phase in ("embedding", "rerank"):
        records, old = read(f"{phase}_attempts.json"), safety.read(BASE, f"{phase}_attempts.json")
        if not all(r["status"] == "complete" for r in records) or any(r.get("missing",0) for r in records):
            raise ValueError("服务分数未完整返回")
        keys = ("texts", "chars") if phase == "embedding" else ("pairs", "chars")
        costs[phase] = {key: {"added": sum(r[key] for r in records)-sum(r[key] for r in old),
                             "cumulative": sum(r[key] for r in records)} for key in keys}
    if costs["embedding"]["texts"]["cumulative"] > 3000 or costs["embedding"]["chars"]["cumulative"] > 2000000 or costs["rerank"]["pairs"]["cumulative"] > 10000 or costs["rerank"]["chars"]["cumulative"] > 6000000:
        raise ValueError("累计授权范围超限")
    costs["official"] = {}
    for phase in ("query", "answer", "answer_refined", "format_retry", "quote_retry"):
        records = read(f"{phase}_attempts.json")
        if not all(r["status"] == "complete" for r in records):
            raise ValueError("官方请求失败，不作为质量结果")
        costs["official"][phase] = {"calls": len(records),
            "input_tokens": sum(r["usage"].get("prompt_tokens",0) for r in records),
            "output_tokens": sum(r["usage"].get("completion_tokens",0) for r in records)}
    paired = {field: experiment.paired(prior, final, field) for field in ("rr", "full8k")}
    stages = {stage: {
        "any_gold": sum(round(r["metrics"]["stages_any_gold"][stage] * r["metrics"]["n"]) for r in final),
        "full_gold": sum(round(r["metrics"]["stages_full"][stage] * r["metrics"]["n"]) for r in final),
        "questions": 49,
    } for stage in ("merged_candidates", "rerank_input", "post_filter", "selected_top_k")}
    summary = {"date": "2026-10-02", "tests_passed": int(passed.group(1)), "lint_passed": True,
        "formal_sqlite_unchanged": True, "retrieval_comparison": paired, "stage_gold_counts": stages, "answer_review": stats,
        "validation_replay": replay_stats, "additional_answer_error": audit["final_answer_errors"],
        "format_retry_blocked": read("format_retry.json")["response"]["is_blocked"],
        "quote_retry_blocked": read("quote_retry.json")["response"]["is_blocked"], "costs": costs}
    write_json(OUT / "summary.json", summary)
    lines = ["# 查询与回答护栏定向修复报告", "", "日期：2026-10-02。", "",
        "保留500/80、BGE-M3原文与关键词召回、BGE-reranker-v2-m3和邻块，文档LLM关闭、查询LLM开启。本轮修复查询对象错置、额外问题、部分引用误报和有限纠错。支持已知问题的局部改善，不能宣称整体回答准确率已被证明提高。", "",
        "## 最终修改", "",
        "- 子问题须为原题连续问句；改名、新增文字或包含他/她/它/这/那时回到完整问题检索。此检查保守，名字或其他中包含这些字也可能回退；完整问题仍被检索。模型标签不再扩张回答目标。",
        "- 查询提示和缓存版本更新至v5；教师名单不再额外问每位教师的魔法。剩余两道明确子句的分路检索保留原题上下文，最终回答只处理原题所问。",
        "- 引用统一逗号、问号、冒号等明确等价标点及两端引号；不删除文字、不模糊匹配、不统一姓名中点与连字符。原文支持的直接引语中的我知道不再误判为模型先验，引用外的同类断言仍检查。",
        "- 回答提示要求阅读全部证据、区分先后场景、对话姓名与后来身份、角色自述与他人介绍。",
        "- 沿用已有的一次重试：结构错误给JSON纠错提示，连续引用失败要求重新复制原句。第二次仍不合格继续标低可信度，不自动修补或放宽引用。", "",
        "## 同题检索结果", "", "本轮仍为两部书49道已有调优题，实际预处理与正文向量完全复用，正式库未重建。查询模型新增49次，先冻结结果，再在同一批输出上单独应用最终指代回退；不重新抽取一批较好的查询计划。", "",
        "|方案|语料|MRR@10|R10|8K完整覆盖|平均正文字符|", "|---|---|---:|---:|---:|---:|"]
    for label, rows in (("上一轮查询开",prior),("本轮最终",final)):
        for row in rows:
            m=row["metrics"]
            lines.append(f"|{label}|{row['book']}|{m['mrr']:.4f}|{m['r10']:.2%}|{m['budget_full']['8000']:.2%}|{m['mean_context_chars']:.0f}|")
    rr=paired["rr"]
    lines += ["", f"8K完整覆盖两组均48/49，逐题相同。MRR按书宏平均差值{rr['macro_delta']:+.4f}，95%配对区间[{rr['ci95'][0]:.4f}, {rr['ci95'][1]:.4f}]，{rr['improved']}题改善、{rr['worsened']}题退步，区间跨0。分路题从旧组12道降至2道。检索排名有正向信号，尚无泛化或统计显著结论。", "",
        "8K指按检索顺序在8000个正文字符预算内核算gold覆盖的离线指标，不是8000 tokens。后面的实际回答使用该题完整检索上下文，没有应用这一预算截断。gold仍混合精确引文与旧块代理，覆盖不等于事实正确率。", "",
        "|本轮阶段|至少一个gold命中|全部gold覆盖|", "|---|---:|---:|"]
    for stage,label in (("merged_candidates", "合并召回池"), ("rerank_input", "进入重排"),
                        ("post_filter", "阈值过滤后"), ("selected_top_k", "最终主块top-k")):
        lines.append(f"|{label}|{stages[stage]['any_gold']}/49|{stages[stage]['full_gold']}/49|")
    lines += ["", "主块top-k之外再补邻块，8000正文字符预算内的完整覆盖为48/49。上述召回池指标单独取实际候选阶段，未用最终返回结果冒充gold_in_pool。", "",
        "初版将整题加到所有子问题前，候选池丢了ag-12/ag-24的gold；随后对指代子句回退单路，ag-24恢复。初版未补齐重排时的结果valid=false，仅作定位，未用于效果结论。最终ag-12仍缺旧第十章gold，但第九章替代证据足以正确回答化名和叔侄关系。", "",
        "## 引用回放与实际回答", "",
        f"原98份模型文本完全不变，只回放校验：关闭组低可信标记{replay_stats['off']['before']}→{replay_stats['off']['after']}，开启组{replay_stats['on']['before']}→{replay_stats['on']['after']}。这说明误报减少，不表示答案内容变好。开放式问题按原实验开关保留，未改其既有低强度校验。", "",
        "随后同样49题生成初版49份；逐题发现hp-15时间错置、ag-07漏称呼、ag-19错说话者，增加提示约束后再生成49份。两轮各题均单次生成、非思考2048输出上限、temperature=0.1，不重试、不从同一提示多次样本中挑较好结果。保留初版与全部账本。", "",
        "本次主代理及Codex只读子agent审查，不是人工盲测或留出集。核心完整度、附加句错误、引用标记独立统计。追加复核将旧on:ag-17也改记类别回答不足，旧组核心完整度由上份报告46变为45，两组同样收紧口径。", "",
        "|方案|完整核心回答|部分核心回答|其他核心失败|低可信度标记|", "|---|---:|---:|---:|---:|"]
    for name,label in (("prior_on","上一轮查询开"),("preliminary","本轮初版"),("final","本轮最终")):
        s=stats[name]
        lines.append(f"|{label}|{s['complete_core']}|{s['partial']}|{s['other_failure']}|{s['low_confidence']}|")
    lines += ["", "关键案例：", "",
        "- hp-14：名单题保持单路，不再要求额外魔法清单。",
        "- ag-07：不再错问影子的称呼，最终答出詹姆斯·奥格曼/詹米并区分奥丁；引用仍删掉星期三说，一次引用纠错也没恢复，保留低可信标记。",
        "- hp-19：最终合法JSON且飞行摩托车回答正确；回放原破损JSON另做一次纠错成功。两个各1次的纠错示例不能估算普遍恢复率。",
        "- hp-15：第15章缺证据和担心不被相信为主，第16章主动求助为后续变化；对不愿意措辞仍略过度纠正。",
        "- ag-19：区分南西先生介绍与年轻人自称，姓名、七世纪均有依据。",
        "- ag-05：康沃尔郡正确，类别分问缺自称证据，旧gold也缺；ag-17：献祭时间正确，类别仍只泛称神，没有清楚答家神。",
        "- hp-23：地址核心正确，但新增猫头鹰送信到小屋的错误补充；实际是海格交信、后来放飞回信猫头鹰。这是明确退步，引用校验通过不能证明其他句子正确。",
        "- 部分回答把chunk编号当段号；未计入核心完整度，不能把整份回答都视作可靠。", "",
        "## 成本与验证", ""]
    emb,rank=costs["embedding"],costs["rerank"]
    lines += [f"续接原授权账本：新增向量文本{emb['texts']['added']}条/{emb['chars']['added']:,}字符，累计{emb['texts']['cumulative']:,}条/{emb['chars']['cumulative']:,}字符；新增重排{rank['pairs']['added']:,}对/{rank['chars']['added']:,}正文字符，累计{rank['pairs']['cumulative']:,}对/{rank['chars']['cumulative']:,}字符。累计均在3000条/200万、10000对/600万上限内，未重复发送正文向量。", "",
        "|官方阶段|新增请求|输入tokens|输出tokens|", "|---|---:|---:|---:|"]
    for phase,v in costs["official"].items():
        lines.append(f"|{phase}|{v['calls']}|{v['input_tokens']:,}|{v['output_tokens']:,}|")
    lines += ["", f"本轮新增14项测试，全套{passed.group(1)}项通过，Ruff通过。测试包括错指代、超出问句、指代回退、合法拆分、等价标点、删词/改名/拼接拒绝、先验信号边界、JSON纠错及引用纠错的有限次数。正式SQLite指纹一致，无文档LLM调用、无正式重建、无新Git提交。", "",
        "相关代码：retrieval/query.py、retrieval/query_enrichment.py、qa/decomposition.py、llm/validation.py、llm/answering.py、llm/prompts.py。此前排序和分块配置未改。", "",
        "复核材料：query_plans_initial.json、query_plans.json、query_results_initial.json（无效探测）、query_results.json、validation_replay.json、answers.json、answers_refined.json、answer_audit.json、format_retry.json、quote_retry.json、summary.json、各attempts.json、tests.log、lint.log。脚本evaluate_query_safety.py分阶段执行，失败不自动重发，prepare不能重置预算；report_query_safety.py读取结果出报告。", "",
        "建议保留本轮定向修复，继续停止全量文档LLM处理。后续优先约束无必要背景扩写、核对附加句与类别分问，并建立独立验证集；本轮不再对同题反复生成取更好结果，不扩展late chunking、模型维度或全库分块实验。", ""]
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
