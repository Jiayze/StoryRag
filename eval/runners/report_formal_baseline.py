"""汇总正式库缓存回放，所有阶段均显示实际可用分母。"""

from __future__ import annotations

from collections import Counter

from evaluate_formal_baseline import BOOKS, OUT, file_hash, read, write

STAGES = {
    "merged_candidates": "合并召回池", "pre_rerank": "进入排序的候选",
    "rerank_input": "重排输入", "post_rerank": "重排后", "post_filter": "阈值过滤后",
    "post_priority": "关键词规则后", "selected_top_k": "最终主块", "final_output": "主块输出",
}


def counts(values):
    return {"n": len(values), "any": sum(v["any"] for v in values), "full": sum(v["full"] for v in values)}


def aggregate(records):
    result = {"questions": len(records), "valid": sum(r["valid"] for r in records), "stages": {}}
    for stage in STAGES:
        result["stages"][stage] = counts([r["metrics"]["stages"][stage] for r in records
                                          if stage in r["metrics"]["stages"]])
    result["expanded"] = counts([r["metrics"]["expanded"] for r in records if "expanded" in r["metrics"]])
    result["body_budgets"] = {str(k): counts([r["metrics"]["body_budgets"][str(k)] for r in records
                                             if "body_budgets" in r["metrics"]]) for k in (4000, 8000)}
    return result


def main():
    baseline = read(OUT / "replays/run_1/results.json")
    repeat = read(OUT / "replays/run_2/results.json")
    missing = read(OUT / "replays/run_1/missing_cache.json")
    gold = read(OUT / "gold_v2.json")
    mapping = read(OUT / "sidecar.json")
    records = baseline["records"]
    trace_audit = read(OUT / "retrieval_trace_audit.json")
    summaries = {name: aggregate([r for r in records.values() if r["corpus"] == name]) for name in BOOKS}
    summaries["全部"] = aggregate(list(records.values()))
    strict = aggregate([r for r in records.values() if r["answerability"] == "answerable"])
    failures = [{"id": qid, "corpus": r["corpus"], "routes": [route.get("blocked_reason")
                 for route in r["routes"] if not route["valid"]]} for qid, r in records.items() if not r["valid"]]
    deficits = {}
    for stage in STAGES:
        deficits[stage] = [qid for qid, r in records.items() if stage in r["metrics"]["stages"]
                           and not r["metrics"]["stages"][stage]["full"]]
    annotation_summary = {
        "questions": len(gold), "answerability": dict(Counter(a["answerability"] for a in gold)),
        "evidence_sets": sum(len(a["evidence_sets"]) for a in gold),
        "quotes": sum(len(g["evidence"]) for a in gold for g in a["evidence_sets"]),
        "flagged_questions": [a["id"] for a in gold if a["answerability"] != "answerable"],
    }
    summary = {"scope": baseline["scope"], "summaries": summaries, "answerable_only": strict,
               "annotations": annotation_summary, "failures": failures, "evidence_deficits": deficits,
               "missing_embedding_texts": len(missing["embedding"]), "missing_rerank_pairs": len(missing["rerank"]),
               "missing_rerank_document_chars": sum(p["document_chars"] for p in missing["rerank"].values()),
               "missing_rerank_pair_input_chars": sum(p["query_chars"] + p["document_chars"] for p in missing["rerank"].values()),
               "new_api_calls": 0, "reproducible_records": repeat["reproducible_records"],
               "production_and_snapshot_unchanged": baseline["production_and_snapshot_unchanged"]
                    and repeat["production_and_snapshot_unchanged"]}
    write(OUT / "summary.json", summary)
    lines = ["# 正式库隔离诊断报告（第一批）", "", "日期：2026-10-03。", "",
             f"本批完成完整快照、可信坐标映射、49题标注修订和两次仅缓存回放。可完整回放 {baseline['valid_questions']}/49 题。",
             "", "本轮是建立正式库基线，没有上线新策略，因此不声称本轮提高了回答效果。", "",
             "## 范围与安全边界", "",
             "原始Chroma整个目录及匹配的processed一起复制；集合原有8296条记录、5本书、HNSW索引、向量、块ID及语义字段均保留。"
             "复制前后逐文件SHA256相同。回放只打开新的工作副本，并在结束时再次校验生产与冻结快照。",
             "", f"外部API新增调用：0。两次记录完全一致：{repeat['reproducible_records']}。"
             f"生产与冻结快照未变：{summary['production_and_snapshot_unchanged']}。", "",
             "主QueryPlan使用query_safety中已冻结的49条计划；拆分题的子查询用正式processed重新作规则分析。"
             "查询向量按原始批次与输入文本复算缓存键，模型为BGE-M3（1024维）。"
             "这是冻结查询计划条件下的正式HNSW检索基线，不包含重新请求查询LLM或生成答案。", "",
             "每路记录实际collection.query/get参数、返回ID与原始距离；排序使用生产retrieve_context，未改成精确余弦搜索。"
             "分别保存阶段ID、邻块来源及实际context_text。书籍processed缺失时禁止全局回退，缓存缺失时停止该路并标无效。", "",
             f"本轮51路检索实际执行{trace_audit['query_calls']}次向量query和{trace_audit['get_calls']}次get；"
             f"全部{trace_audit['scoped_query_calls']}次query都带对应书籍过滤。合并候选每路56—195块，重排输入最多120块。"
             f"{len(trace_audit['role_index_in_pool_questions'])}/49题的召回池包含正式库的合成人物索引，"
             "这说明旧预处理产物确实参与召回；是否提高证据覆盖仍需独立消融。", "",
             "## 原文映射与标注", "",
             f"933个正文块均唯一映射；6个人物索引块单独标为synthetic。坐标只写sidecar，旧ID、旧元数据及邻接关系保持原样。"
             f"本轮 {sum(m['status'] in ('missing', 'ambiguous') for m in mapping.values())} 个正文映射缺失或歧义。", "",
             f"49题包含{annotation_summary['evidence_sets']}套替代证据、{annotation_summary['quotes']}段唯一连续原文引用，"
             f"可回答性：{annotation_summary['answerability']}。问题原文逐字保留。"
             "旧的整块代理标签改为原文证据；必要事实和可选细节分开记录。", "",
             "标注需要明确保留的边界：hp-03原计划/实际入学学校；hp-23不同录取信场景；ag-07自报名/神祇身份；"
             "ag-05籍贯可答，但其自称的精灵类别没有充分原文。hp-09旧答案的记忆球事件顺序也已更正。", "",
             "## 分阶段结果", "",
             "“有证据”指所取正文坐标与至少一套标注证据有交集；“完整”指完整覆盖至少一套充分替代证据的全部引用。"
             "它们是检索证据指标，不是回答准确率。每格均给出实际走到该阶段的分母，缺缓存的最终结果不计入。", "",
             "| 阶段 | 哈利波特：有/完整/分母 | 美国众神：有/完整/分母 | 合计：有/完整/分母 |",
             "|---|---:|---:|---:|"]
    for stage, label in STAGES.items():
        cells = [summaries[name]["stages"][stage] for name in (*BOOKS, "全部")]
        lines.append(f"| {label} | " + " | ".join(f"{v['any']} / {v['full']} / {v['n']}" for v in cells) + " |")
    for key, label in (("expanded", "含邻块的完整上下文"), ("4000", "4K正文预算"), ("8000", "8K正文预算")):
        cells = [summaries[name][key] if key == "expanded" else summaries[name]["body_budgets"][key]
                 for name in (*BOOKS, "全部")]
        lines.append(f"| {label} | " + " | ".join(f"{v['any']} / {v['full']} / {v['n']}" for v in cells) + " |")
    lines += ["", "4K/8K预算按实际顺序累加完整正文块，包含拆分各路的重复量，但不含提示词和上下文头部；"
              "不可把它解释为整个LLM请求长度。完整context_text另存于逐题记录中。", "",
              f"45道无歧义、可回答题的单独统计见summary.json的answerable_only。"
              f"合并召回池不完整题：{', '.join(deficits['merged_candidates']) or '无'}。", "",
              "## 缓存缺口", "",
              f"查询向量缺失：{len(missing['embedding'])}条；重排缺失：{len(missing['rerank'])}个唯一(query, document, model)对，"
              f"涉及{len(failures)}道题。缺失正文共{summary['missing_rerank_document_chars']:,}字符；"
              f"逐对重复查询后输入共{summary['missing_rerank_pair_input_chars']:,}字符。", "",
              "缺口清单含确切文本及缓存键，位于replays/run_1/missing_cache.json；本批没有补发这些请求。"
              "需要缓存的题仍可报告已经完成的召回/重排输入阶段，但不能给出其完整排序或回答效果。", ""]
    if failures:
        lines += ["| 无效题 | 原因 |", "|---|---|"]
        lines.extend(f"| {f['id']} | {'；'.join(f['routes'])} |" for f in failures)
    lines += ["", "## 与前一轮方案的差异及下一步", "",
              "本地已提交版本为0580f24（修复事件问答关键证据召回）。下表将其代码默认值/能力与本轮有效配置比较；"
              ".env未进入Git，因此旧提交的历史运行配置不能仅凭代码默认值反推。", "",
              "| 项目 | 已提交版本0580f24 | 当前隔离基线 |", "|---|---|---|",
              "| 关键词优先 | 代码默认开启 | 有效配置关闭 |",
              "| 排序 | 融合分及事件/关键词规则，无cross-encoder重排接口 | BGE-reranker-v2-m3，weight=1，blend，top_n=120；旧融合仍决定重排候选 |",
              "| 检索数量 | 默认top_k=3、fetch_k=40 | top_k=10、fetch_k=56；拆分子路top_k=4 |",
              "| 分块 | 代码默认800/120 | 当前配置500/80，但保留历史正式块：HP500/80、AG800/120 |",
              "| 证据统计 | 无本轮分阶段诊断 | 独立记录召回池、重排输入、阈值、主块、邻块及预算覆盖 |",
              "| 重度预处理 | 正式库已有历史语义产物 | 新处理配置关闭LLM，但旧语义产物仍原样参与本轮基线 |", "",
              "本轮新增的是诊断脚本、测试和实验产物；没有把这些配置变化或基线结果再次上线。"
              "关闭新处理的LLM选项也不会自动删除正式库的历史人物、摘要、关系及角色索引。", "",
              "前一轮轻量实验重建集合并用精确搜索，人物名单来自规则产物，关系索引被置空，且两书按同一试验分块配置比较。"
              "本批保留正式集合的原始HNSW拓扑、原向量、各书历史分块及已有语义字段，并仅用sidecar纠正评测坐标。"
              "因此两轮数字不能当作只有一个变量变化的A/B效果比较。", "",
              "下一批先以缺口清单补齐必要的缓存范围，再分别消融旧语义信息在查询分析、候选排序、上下文头部中的影响。"
              "只有单独变量的收益稳定可见，才保留相应预处理；分块调整、重建索引和新的回答实验继续独立评估。"
              "当前基线既不能证明重度预处理有收益，也不能据此判定所有预处理都应删除。", "",
              "49题与此前40题均属于开发/预实验；该结果不构成新留出集证据。计划冻结仍限制了查询端的结论，"
              "未重新生成答案限制了回答端的结论；存在缓存缺口时还不能给出两本书全样本的最终覆盖率。", "",
              "## 验证记录", "",
              "测试及Ruff结果另见validation.json。输入清单、代码哈希、快照文件哈希、两次逐题记录都保存在同一实验目录。", ""]
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print({"valid": baseline["valid_questions"], "missing_pairs": len(missing["rerank"]),
           "repeat": repeat["reproducible_records"], "report_sha256": file_hash(OUT / "report.md")})


if __name__ == "__main__":
    main()
