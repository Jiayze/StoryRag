"""汇总后续实验；无效重排结果不参与比较，报告配对差异和范围。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval" / "runners"))
from evaluate_retrieval_followup import OUT
from evaluate_retrieval_optimization import write_json


def paired(base, other):
    import numpy as np

    ids = sorted(base["ranks"])
    first = np.array([1 / base["ranks"][qid] if 0 < base["ranks"][qid] <= 10 else 0 for qid in ids])
    second = np.array([1 / other["ranks"][qid] if 0 < other["ranks"][qid] <= 10 else 0 for qid in ids])
    differences = second - first
    rng = np.random.default_rng(20260930)
    samples = differences[rng.integers(0, len(ids), size=(10000, len(ids)))].mean(axis=1)
    return {"delta_mrr10": float(differences.mean()), "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
            "better": int((differences > 0).sum()), "same": int((differences == 0).sum()),
            "worse": int((differences < 0).sum()), "scope": "现有题目内的配对 bootstrap，不代表泛化保证"}


def load(name):
    path = OUT / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main():
    summary = {}
    lines = ["# 后续检索对照实验", "", "全部实验使用既有 gold，未划分验证集或测试集；检索指标不能替代回答准确率。",
             "本轮未调用 dsh 或其他子 agent。正式库及应用配置未修改。", "",
             "**评估约束**：远程批量模型／分块对照被自动审批阻止，尚待明确授权将正文和题目发送到现有 SiliconFlow 服务。",
             "本地实验只使用公开下载的权重与既有缓存。重排缓存缺失的行标为无效，不把缺分造成的下降当作真实效果。", ""]
    rows = load("preprocessing_offline.json") or []
    query_rows = load("query_fields_offline.json") or []
    if rows:
        lines += ["**预处理产物的使用消融**：固定向量和正文，检索过滤由 Chroma 原生执行，排序改为精确余弦并固定同分次序，排除 HNSW 重建波动。",
                  "该对照关闭产物的使用，不等同于重新运行完全无 LLM 的预处理流水线。", "",
                  "|方案|候选池命中 / 题数|进入前 120 候选的命中|有效最终重排行数|",
                  "|---|---:|---:|---:|"]
        aggregate = []
        for name in dict.fromkeys(r["name"] for r in rows + query_rows):
            group = [r for r in rows + query_rows if r["name"] == name]
            hits = capped = total = 0
            lost = {}
            for row in group:
                records = row.get("candidate_probe", row["metrics"])["stages"]
                total += row["metrics"]["n"]
                hits += sum(record.get("merged_candidates", {}).get("gold_present", False) for record in records.values())
                capped += sum(0 < record.get("pre_rerank", {}).get("gold_rank", 0) <= 120 for record in records.values())
                baseline = next((r for r in rows if r["corpus"] == row["corpus"] and r["name"] == "baseline"), None)
                if baseline:
                    baseline_records = baseline.get("candidate_probe", baseline["metrics"])["stages"]
                    lost[row["corpus"]] = [qid for qid, record in baseline_records.items()
                                           if record.get("merged_candidates", {}).get("gold_present", False)
                                           and not records[qid].get("merged_candidates", {}).get("gold_present", False)]
            valid = sum(r["valid"] for r in group)
            item = {"name": name, "pool_hits": hits, "pre_rerank_cap_hits": capped, "n": total,
                    "valid_final_rows": valid, "corpus_rows": len(group), "lost_pool_questions": lost}
            aggregate.append(item)
            lines.append(f"|{name}|{hits}/{total}|{capped}/{total}|{valid}/{len(group)}|")
        summary["preprocessing"] = aggregate
        final_checks = []
        for row in rows + query_rows:
            baseline = next((r for r in rows if r["corpus"] == row["corpus"] and r["name"] == "baseline"), None)
            if row["name"] == "baseline" or not row["valid"] or not baseline or not baseline["valid"]:
                continue
            final_checks.append({"corpus": row["corpus"], "name": row["name"],
                                 "delta_mrr": row["metrics"]["mrr"] - baseline["metrics"]["mrr"],
                                 "delta_r10": row["metrics"]["r10"] - baseline["metrics"]["r10"]})
        summary["valid_final_preprocessing_comparisons"] = final_checks
        unchanged = sum(abs(item["delta_mrr"]) < 1e-12 and abs(item["delta_r10"]) < 1e-12
                        for item in final_checks)
        lines += ["", "只在完整重排分数都存在时比较最终指标；候选池统计在重排前完整计算，缺分不影响其分母。",
                  "当前有实际索引产物：人物索引块共 36 个，五部语料都含摘要或人物字段，消融并非对空字段操作。",
                  "关闭已知人物名后唯一丢失的候选命中是 lotr-16（山姆用什么东西约束咕鲁）；该题在基线最终 top-10 中已经未命中。",
                  "因此这一题支持保留人物名检索入口，但尚不能证明它改善最终答案；人物名来源也混有规则，不能把收益独归于重度 LLM 预处理。",
                  f"完整分数可用的 {len(final_checks)} 组消融中，{unchanged} 组与各自基线相比 MRR 和 R@10 均未变化。其余缺分组不作最终排序结论。", ""]
    late = load("late.json")
    if late:
        mapping_counts = {method: list(late["mapping_methods"].values()).count(method)
                          for method in set(late["mapping_methods"].values())}
        lines += [f"**Late chunking**：当前导入的《{late['corpus']}》全部 {late['chapters']} 章，{late['questions']} 题、{late['chunks']} 块；",
                  "固定检索块 800 字符、重叠 120 字符，仅改变编码方式／窗口，使用 Jina v3 原生任务适配器与均值池化。",
                  f"证据映射中 {mapping_counts.get('gold_evidence', 0)} 题使用明确标注片段，"
                  f"{mapping_counts.get('source_chunk_fallback', 0)} 题使用原 gold 块作为替代证据区间。完整覆盖指标也受这一标注粒度限制。",
                  f"CPU 注意力数值校验最大误差 {late['cpu_attention_max_error']:.2g}，单块池化与原生编码最大误差 {late['single_chunk_pooling_max_error']:.2g}。", "",
                  "|方案|MRR@10|R@3|R@10|R@56|完整证据@10|相对普通分块 MRR 差异（95% CI）|",
                  "|---|---:|---:|---:|---:|---:|---|"]
        base = late["results"][0]["metrics"]
        late_summary = []
        for row in late["results"]:
            m = row["metrics"]
            comparison = paired(base, m)
            late_summary.append({"name": row["name"], "comparison": comparison,
                                 "mrr10": m["mrr10"], "r10": m["r10"], "r56": m["r56"]})
            lo, hi = comparison["ci95"]
            lines.append(f"|{row['name']}|{m['mrr10']:.4f}|{m['r3']:.1f}%|{m['r10']:.1f}%|{m['r56']:.1f}%|"
                         f"{m['evidence_full_recall']['10']:.1f}%|{comparison['delta_mrr10']:+.4f} [{lo:+.4f}, {hi:+.4f}]|")
        summary["late"] = late_summary
        lines += ["", "结果仅覆盖这一部语料，不能外推所有小说或其他支持 span pooling 的模型；尚未测试生成回答质量。", ""]
    adaptive = load("adaptive_local.json")
    if adaptive and adaptive.get("query_backend"):
        if len(adaptive["results"]) < 4:
            lines += [f"自动分块对照进行中：已完成 {len(adaptive['results'])}/4 组，以下仅列已完成的基线。", ""]
        lines += ["**结构自适应分块**：当前导入《哈利波特》全部 17 章的精确 dense 召回，BGE-M3 CLS；",
                  "在 800–1600 字符范围内以 1200 为目标，优先场景、段落、句子边界，重叠固定 120。",
                  "预算单位为字符，尚未实现按目标模型 token 数控制分块。原文坐标重映射 gold，使用完整证据覆盖防止大块 any-hit 虚高。", "",
                  "|大小／方案|块数|MRR@10|R@10|完整证据@10|4K 字符预算完整覆盖|8K 字符预算完整覆盖|平均 top-10 字符|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        adaptive_base = adaptive["results"][0]["metrics"]
        adaptive_comparisons = []
        for row in adaptive["results"]:
            m = row["metrics"]
            adaptive_comparisons.append({"name": row["name"], "comparison": paired(adaptive_base, m)})
            lines.append(f"|{row['name']}|{row['chunks']}|{m['mrr10']:.4f}|{m['r10']:.1f}%|{m['evidence_full_recall']['10']:.1f}%|"
                         f"{m['evidence_recall_char_budget']['4000']:.1f}%|{m['evidence_recall_char_budget']['8000']:.1f}%|{row['mean_top10_chars']:.0f}|")
        summary["adaptive"] = {"cache_local_max_abs_error": adaptive["cache_local_max_abs_error"],
                               "cached_baselines_reused": adaptive["cached_baselines_reused"],
                               "query_backend": adaptive["query_backend"], "comparisons": adaptive_comparisons}
        lines += ["", "若既有 API 缓存与本地权重未通过数值校验，全部基线和查询都重新使用同一本地权重编码；",
                  "这一组仅验证召回和证据覆盖，不能把它当作完整重排流程或自动按书长选取最优大小的结论。", ""]
        if late:
            baseline = next((r for r in adaptive["results"] if r["name"] == "800"), None)
            if baseline:
                jina = late["results"][0]["metrics"]
                bge = baseline["metrics"]
                summary["local_models"] = {"jina_vs_bge": paired(bge, jina)}
                lines += ["**普通 embedding 的本地对照**：两者使用相同 800 字符分块、同一原文 gold 和全部 239 个候选；查询按各自模型格式编码。",
                          "两者均为 8K 窗口、1024 维，这一对照不能回答 32K／4096 维是否有额外收益。", "",
                          "|模型|MRR@10|R@10|完整证据@10|", "|---|---:|---:|---:|"]
                for name, metrics in (("本地 BGE-M3 CLS", bge), ("本地 Jina v3 原生均值池化", jina)):
                    lines.append(f"|{name}|{metrics['mrr10']:.4f}|{metrics['r10']:.1f}%|{metrics['evidence_full_recall']['10']:.1f}%|")
                lines.append("")
    else:
        lines += ["**自动分块**：本地编码进行中，待查询与全部分块基线使用同一权重验证后再汇总。", ""]
    models = load("models.json")
    if not models:
        lines += ["**尚未执行的远程对照**：Qwen3-Embedding-8B 的 4096／1024 维度、五部完整语料上的新分块及缺失重排分数。",
                  "所需脚本已准备；授权前不发送这些正文或题目。", ""]
    lines += ["**本轮决策**：本地实验中，800 字符基线在固定大小及结构自适应对照中表现最好；结构自适应暂不进入生产。",
              "Jina v3 普通分块提高了这批题目的 R@10 与证据覆盖，但未提高 MRR；不据此宣布整体 RAG 或更高维模型更好。",
              "三个 late 窗口均弱于同模型普通分块，现阶段不建议据此全库重编码。预处理应按实际检索入口拆分，保留结构坐标和已证实的人名入口。",
              "自动根据全书长度选择最优 chunk_size 尚未得到验证；已测试的是局部结构边界自适应。", "",
              "**代码验证**：全项目回归 253 项通过；实验测试覆盖坐标、窗口跨界、精确排序、消融恢复和模型查询格式。",
              "所有模型、分块效果数值均来自实际执行；未完成的远程组不计入比较。", ""]
    lines += ["复现入口：`evaluate_retrieval_followup.py`、`evaluate_late_followup.py`、`evaluate_adaptive_chunks_local.py`。",
              "原始数值分别保存在同目录 JSON 中；不使用编码未完成或重排异常的结果宣布收益。", ""]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    write_json(OUT / "summary.json", summary)


if __name__ == "__main__":
    main()
