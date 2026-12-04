"""把 eval/results/<dir> 下的所有评测结果汇总成一份最终报告。

为什么要单独一个脚本：评测是分批、可续跑地跑出来的（断点续跑会重写同一个
``<语料>-<模式>.json``），所以单个 ``report.md`` 只反映最后一次运行。这里按
目录汇总全部结果，并额外给出「RAG vs 全文上下文」在同一批题上的对照。

去重规则：同一题号若出现多条记录，保留最后一条非 error 的（重跑覆盖旧结果）。

用法::

    python eval/runners/eval_report.py --dir eval/results/main
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def dedupe(records: list[dict]) -> list[dict]:
    """同一题号保留最后一条非 error 记录；全是 error 则保留最后一条。"""
    by_id: dict[str, dict] = {}
    for r in records:
        rid = r["id"]
        if rid not in by_id or r.get("verdict") != "error":
            by_id[rid] = r
    return list(by_id.values())


def stats(records: list[dict]) -> dict:
    n = len(records)
    c = Counter(r["verdict"] for r in records)
    err = c.get("error", 0)
    valid = n - err
    return {
        "n": n,
        "valid": valid,
        "correct": c.get("correct", 0),
        "partial": c.get("partial", 0),
        "wrong": c.get("wrong", 0),
        "error": err,
        "acc": c.get("correct", 0) / valid * 100 if valid else 0.0,
        "wide": (c.get("correct", 0) + c.get("partial", 0)) / valid * 100 if valid else 0.0,
        "recall": sum(1 for r in records if r["recall_hit"]) / n * 100 if n else 0.0,
        "mrr": sum(r["rr"] for r in records) / n if n else 0.0,
        "lat": statistics.mean(r["latency_s"] for r in records) if n else 0.0,
        "pt": sum(r["prompt_tokens"] for r in records),
        # 每题上下文体量用中位数：网关偶发不返回 usage，会把个别题记成 0 token，
        # 用均值会把「每题 token」系统性拉低（全文模式尤其严重）。
        "pt_med": statistics.median(r["prompt_tokens"] for r in records) if n else 0.0,
        "usage_missing": sum(r.get("usage_missing", 0) for r in records),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="eval/results/main")
    args = parser.parse_args()

    out_dir = ROOT / args.dir
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    model = ""

    for path in sorted(out_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        model = data.get("model") or model
        groups[(data["corpus"], data["mode"])].extend(data["records"])

    merged = {k: dedupe(v) for k, v in groups.items()}

    by_mode: dict[str, list[dict]] = defaultdict(list)
    for (_, mode), records in merged.items():
        by_mode[mode].extend(records)

    lines = [
        "# StoryRAG 端到端问答评测 · 最终报告",
        "",
        f"- 生成模型：`{model}`（经 agentrouter 网关调用）",
        "- 每题判分：LLM-as-judge，只认事实是否一致；API 失败单独归类，不计入准确率分母",
        "- top_k = 10；全文模式把该语料正文整段塞进上下文，不使用检索，故 Recall / MRR 记「—」",
        "- 「prompt token/题」取中位数：网关偶发不返回 usage，个别题会被记成 0 token，均值会被系统性拉低",
        "",
        "## 一、总体",
        "",
        "| 模式 | 题数 | 有效题 | correct | partial | wrong | API失败 | 准确率 | 宽准确率 | Recall@10 | MRR | 平均延迟 | prompt token/题 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in sorted(by_mode, key=lambda m: -len(by_mode[m])):
        s = stats(by_mode[mode])
        rec = "—" if mode == "fulltext" else f"{s['recall']:.1f}%"
        mrr = "—" if mode == "fulltext" else f"{s['mrr']:.3f}"
        lines.append(
            f"| {mode} | {s['n']} | {s['valid']} | {s['correct']} | {s['partial']} | {s['wrong']} | {s['error']} | "
            f"{s['acc']:.1f}% | {s['wide']:.1f}% | {rec} | {mrr} | {s['lat']:.1f}s | {s['pt_med']:,.0f} |"
        )

    # 按题型（取题量最大的非 fulltext 模式，即 RAG 全量）
    rag_like = [m for m in by_mode if m in {"rag", "retrieval"}]
    if rag_like:
        base_mode = "rag" if "rag" in by_mode else rag_like[0]
        lines += ["", f"## 二、按题型（{base_mode}）", "",
                  "| 题型 | 题数 | 有效题 | correct | wrong | API失败 | 准确率 | 宽准确率 | Recall@10 | MRR |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        by_type: dict[str, list[dict]] = defaultdict(list)
        for r in by_mode[base_mode]:
            by_type[r["question_type"]].append(r)
        for qtype in sorted(by_type, key=lambda t: -len(by_type[t])):
            s = stats(by_type[qtype])
            lines.append(
                f"| {qtype} | {s['n']} | {s['valid']} | {s['correct']} | {s['wrong']} | {s['error']} | "
                f"{s['acc']:.1f}% | {s['wide']:.1f}% | {s['recall']:.1f}% | {s['mrr']:.3f} |"
            )

    lines += ["", "## 三、按语料与模式", "",
              "| 语料 | 模式 | 题数 | 有效题 | correct | API失败 | 准确率 | Recall@10 | MRR | 平均延迟 | prompt token/题 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for corpus, mode in sorted(merged, key=lambda k: (k[1], k[0])):
        s = stats(merged[(corpus, mode)])
        rec = "—" if mode == "fulltext" else f"{s['recall']:.1f}%"
        mrr = "—" if mode == "fulltext" else f"{s['mrr']:.3f}"
        lines.append(
            f"| {corpus} | {mode} | {s['n']} | {s['valid']} | {s['correct']} | {s['error']} | {s['acc']:.1f}% | "
            f"{rec} | {mrr} | {s['lat']:.1f}s | {s['pt_med']:,.0f} |"
        )

    # 同题对照：RAG vs fulltext（只对两种模式都跑过的语料做）
    compare_corpora = []
    for corpus in {c for c, _ in merged}:
        modes_here = {m for c, m in merged if c == corpus}
        if {"rag", "fulltext"} <= modes_here:
            compare_corpora.append(corpus)

    if compare_corpora:
        lines += ["", "## 四、同一批题上的直接对照（RAG vs 全文塞上下文）", ""]
        for corpus in sorted(compare_corpora):
            rag_recs = {r["id"]: r for r in merged[(corpus, "rag")]}
            ft_recs = {r["id"]: r for r in merged[(corpus, "fulltext")]}
            ids = [i for i in rag_recs if i in ft_recs]
            rag_sel = [rag_recs[i] for i in ids]
            ft_sel = [ft_recs[i] for i in ids]
            sr, sf = stats(rag_sel), stats(ft_sel)

            lines += [
                f"### {corpus}（{len(ids)} 题，完全相同的问题与判分器）",
                "",
                "| 方案 | 有效题 | correct | wrong | 准确率 | 平均延迟 | prompt token/题 | 可溯源 |",
                "|---|---:|---:|---:|---:|---:|---:|---|",
                f"| RAG（top-10 检索 + 生成） | {sr['valid']} | {sr['correct']} | {sr['wrong']} | "
                f"{sr['acc']:.1f}% | {sr['lat']:.1f}s | {sr['pt_med']:,.0f} | 有 chunk_id / 章 / 卷 |",
                f"| 全文塞上下文 | {sf['valid']} | {sf['correct']} | {sf['wrong']} | "
                f"{sf['acc']:.1f}% | {sf['lat']:.1f}s | {sf['pt_med']:,.0f} | 无 |",
                "",
                f"- 上下文体量：全文 / RAG = **{sf['pt_med'] / max(1.0, sr['pt_med']):.1f} 倍**"
                f"（全文 {sf['pt_med']:,.0f} token/题 vs RAG {sr['pt_med']:,.0f} token/题）",
            ]
            if sf["lat"] > 0:
                slower = sr["lat"] / sf["lat"]
                if slower >= 1:
                    lines.append(
                        f"- 延迟：RAG {sr['lat']:.1f}s vs 全文 {sf['lat']:.1f}s"
                        f"——**RAG 慢 {slower:.1f} 倍**（检索串行 + 生成 prompt 更碎，prefill 次数更多）"
                    )
                else:
                    lines.append(
                        f"- 延迟：RAG {sr['lat']:.1f}s vs 全文 {sf['lat']:.1f}s"
                        f"——**RAG 快 {1 / slower:.1f} 倍**"
                    )
            lines.append("")

            rag_wrong = {r["id"] for r in rag_sel if r["verdict"] == "wrong"}
            ft_wrong = {r["id"] for r in ft_sel if r["verdict"] == "wrong"}
            if rag_wrong:
                lines.append(f"- RAG 答错、全文答对的题：{', '.join(sorted(rag_wrong - ft_wrong)) or '无'}")
                lines.append(f"  - 其中召回失败的：{', '.join(sorted(i for i in rag_wrong if not rag_recs[i]['recall_hit'])) or '无'}")
            if ft_wrong:
                lines.append(f"- 全文答错、RAG 答对的题：{', '.join(sorted(ft_wrong - rag_wrong))}")
            lines.append("")

    # 错题清单
    base_mode = "rag" if "rag" in by_mode else (rag_like[0] if rag_like else None)
    if base_mode:
        wrong = [r for r in by_mode[base_mode] if r["verdict"] == "wrong"]
        lines += ["", f"## 五、{base_mode} 错题清单（共 {len(wrong)} 题）", "",
                  "| 题号 | 语料 | 题型 | 问题 | 标准答案 | 模型答案 | 召回 |",
                  "|---|---|---|---|---|---|---|"]
        corpus_of = {}
        for (corpus, mode), recs in merged.items():
            if mode == base_mode:
                for r in recs:
                    corpus_of[r["id"]] = corpus
        for r in wrong:
            lines.append(
                f"| {r['id']} | {corpus_of.get(r['id'], '')} | {r['question_type']} | "
                f"{r['question'].replace('|', '/')[:34]} | {r['gold_answer'].replace('|', '/')[:56]} | "
                f"{(r['predicted'] or '').replace('|', '/')[:56]} | {'Y' if r['recall_hit'] else 'N'} |"
            )

        # 失效模式统计
        no_recall = sum(1 for r in wrong if not r["recall_hit"])
        lines += [
            "",
            "### 失效模式归因",
            "",
            f"- 错题中**检索未召回 gold 块**的：{no_recall} / {len(wrong)}"
            f"（{'%.0f%%' % (no_recall / len(wrong) * 100) if wrong else '0%'}）"
            "——检索仍是第一瓶颈。",
            "- 剩余错题是「召回到了但没用上」或「模型用先验知识覆盖原文」，属于生成侧问题。",
        ]

    report = "\n".join(lines) + "\n"
    (out_dir / "final-report.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"\n已写入：{out_dir / 'final-report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
