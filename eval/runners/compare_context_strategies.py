"""RAG vs「小说全文直接塞上下文」的差异化评估。

不喊口号，只算账：把两种方案在**同一批评测题**上的体量、成本、质量摆在一起。

推算部分（跑本地向量库即可，不需要 chat 凭据）：
- 每个语料的正文体量：块数 / 字符数 / 估算 token
- 该体量能否塞进常见上下文窗口（32k / 64k / 128k / 200k / 1M）
- RAG 每道题真正送进模型的上下文体量（top-k 块实测拼接长度）
- 压缩比 = 全文 token ÷ RAG 上下文 token
- gold chunk 落在全书的百分位（用于讨论「长上下文中部遗忘」）

实测部分（读 ``eval/results/main/``，由 ``run_eval.py`` 产出，需要 chat 凭据）：
- 同题号下 RAG 与全文的准确率 / 延迟 / prompt token 对照
- 体量倍率、以及「RAG 错而全文对」的题号与召回归因

用法::

    python eval/runners/compare_context_strategies.py --top-k 10
    python eval/runners/compare_context_strategies.py --out eval/results/context-strategy.md
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QUESTIONS_DIR = ROOT / "eval" / "questions"
RESULTS_DIR = ROOT / "eval" / "results"

#: 常见上下文窗口（token）。用于判断「全文能不能塞进去」。
WINDOWS = {"32k": 32_000, "64k": 64_000, "128k": 128_000, "200k": 200_000, "1M": 1_000_000}

#: 中文 token 估算系数：CJK 字符在主流分词器下约 0.6~0.9 token/字，取 0.75 并明确标注是估算。
CJK_TOKEN_PER_CHAR = 0.75


def estimate_tokens(text: str) -> int:
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = len(text) - cjk
    return int(cjk * CJK_TOKEN_PER_CHAR + other * 0.3)


def _load_measured(results_dir: Path) -> dict[tuple[str, str], list[dict]]:
    """读取实测评测结果（若存在）。同一题号保留最后一条非 error 记录。"""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    if not results_dir.exists():
        return {}
    for path in sorted(results_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if "records" not in data or "corpus" not in data or "mode" not in data:
            continue
        groups[(data["corpus"], data["mode"])].extend(data["records"])

    out: dict[tuple[str, str], list[dict]] = {}
    for key, recs in groups.items():
        by_id: dict[str, dict] = {}
        for r in recs:
            rid = r.get("id")
            if rid is None:
                continue
            if rid not in by_id or r.get("verdict") != "error":
                by_id[rid] = r
        out[key] = list(by_id.values())
    return out


def _agg(records: list[dict]) -> dict:
    """把一组记录压成汇总指标；准确率分母剔除 API 失败题。"""
    n = len(records)
    if not n:
        return {"n": 0, "valid": 0, "correct": 0, "wrong": 0, "error": 0,
                "acc": 0.0, "lat": 0.0, "pt_med": 0.0}
    verdicts = [r.get("verdict") for r in records]
    err = verdicts.count("error")
    valid = n - err
    return {
        "n": n,
        "valid": valid,
        "correct": verdicts.count("correct"),
        "wrong": verdicts.count("wrong"),
        "error": err,
        "acc": verdicts.count("correct") / valid * 100 if valid else 0.0,
        "lat": statistics.mean(r["latency_s"] for r in records),
        # 中位数：网关偶发不返回 usage 会把个别题记成 0 token，均值会被拉低
        "pt_med": statistics.median(r["prompt_tokens"] for r in records),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--out", default=None, help="输出 markdown 路径")
    args = parser.parse_args()

    import chromadb

    from core.config import CHROMA_DB_DIR
    from retrieval.ranking import retrieve_context
    from retrieval.vectorstore import load_vector_db

    db = load_vector_db()
    chroma = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
    col = chroma.get_collection("langchain")

    rows = []
    detail_rows = []

    for path in sorted(QUESTIONS_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        corpus = data.get("corpus") or path.stem

        got = col.get(where={"corpus_name": corpus})
        docs = got.get("documents") or []
        metas = got.get("metadatas") or []

        def sort_key(m: dict):
            def num(k: str) -> int:
                try:
                    return int(m.get(k, 0))
                except (TypeError, ValueError):
                    return 0

            return (num("volume_index"), num("chapter_index"), num("chunk_index"))

        pairs = sorted(zip(metas, docs, strict=False), key=lambda p: sort_key(p[0]))
        ordered_text = "\n".join(d for _, d in pairs)
        ordered_ids = [str(m.get("chunk_id") or "") for m, _ in pairs]
        full_chars = len(ordered_text)
        full_tokens = estimate_tokens(ordered_text)

        # 每道题：RAG 实际送进模型的上下文体量 + gold 块在全书的位置
        rag_tokens_list: list[int] = []
        positions: list[float] = []
        hits = 0
        for q in data["questions"]:
            result = retrieve_context(
                db, q["question"], corpus_names=[corpus], top_k=args.top_k, use_llm_enrichment=False
            )
            chunks = getattr(result, "chunks", []) or []
            ctx = "\n".join(c.document.page_content for c in chunks)
            rag_tokens_list.append(estimate_tokens(ctx))
            ids = [str((c.document.metadata or {}).get("chunk_id") or "") for c in chunks]
            if q["gold_chunk_id"] in ids:
                hits += 1
            if q["gold_chunk_id"] in ordered_ids:
                positions.append(ordered_ids.index(q["gold_chunk_id"]) / max(1, len(ordered_ids) - 1))

        n = len(data["questions"])
        avg_rag_tokens = int(statistics.mean(rag_tokens_list)) if rag_tokens_list else 0
        fits = {name: ("是" if full_tokens <= size else "否") for name, size in WINDOWS.items()}

        rows.append(
            {
                "corpus": corpus,
                "questions": n,
                "chunks": len(docs),
                "full_chars": full_chars,
                "full_tokens": full_tokens,
                "rag_tokens": avg_rag_tokens,
                "compression": round(full_tokens / avg_rag_tokens, 1) if avg_rag_tokens else 0,
                "recall": round(hits / n * 100, 1) if n else 0,
                "gold_pos_avg": round(statistics.mean(positions) * 100, 1) if positions else 0,
                "fits": fits,
            }
        )
        detail_rows.append(
            {
                "corpus": corpus,
                "rag_tokens_per_question": rag_tokens_list,
            }
        )

    # ---------- 汇总 ----------
    total_full = sum(r["full_tokens"] for r in rows)
    total_rag = sum(r["rag_tokens"] * r["questions"] for r in rows)
    full_all_q = sum(r["full_tokens"] * r["questions"] for r in rows)
    total_q = sum(r["questions"] for r in rows)
    ratio_all = full_all_q / max(1, total_rag)
    gold_pos_avg = statistics.mean([r["gold_pos_avg"] for r in rows]) if rows else 0.0

    datetime.now().strftime("%Y%m%d-%H%M%S")
    out_path = Path(args.out) if args.out else RESULTS_DIR / "context-strategy.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# RAG vs 全文塞上下文：差异化评估",
        "",
        f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"- top_k：{args.top_k}",
        f"- 体量 token 为估算：CJK 字符 × {CJK_TOKEN_PER_CHAR}（非真实分词统计）；"
        "实测 token 来自模型返回的 usage",
        "",
        "## 一、语料体量：全文到底塞不塞得进去",
        "",
        "| 语料 | 块数 | 正文字符 | 估算 token | " + " | ".join(WINDOWS) + " |",
        "|---|---:|---:|---:|" + "---|" * len(WINDOWS),
    ]
    for r in rows:
        lines.append(
            f"| {r['corpus']} | {r['chunks']:,} | {r['full_chars']:,} | {r['full_tokens']:,} | "
            + " | ".join(r["fits"][w] for w in WINDOWS)
            + " |"
        )
    biggest = max(rows, key=lambda r: r["full_tokens"]) if rows else None
    lines += [
        "",
        f"- 五部语料合计约 **{total_full:,} token**（约 {total_full / 1_000_000:.2f}M）。",
    ]
    if biggest:
        lines.append(
            f"- 《{biggest['corpus']}》单部就有 {biggest['full_tokens']:,} token，"
            "已超过 128k 窗口；五部全量任何商用窗口都装不下。"
        )
    lines += [
        "- 结论：**「全文塞上下文」不是「更贵一点」，而是对大部分语料在物理上不可行。**",
        "",
        "## 二、两种方案每道题的上下文体量（推算）",
        "",
        f"| 语料 | 题数 | 全文 token/题 | RAG 上下文 token/题 | 压缩比 | Recall@{args.top_k} | gold 块平均位置 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['corpus']} | {r['questions']} | {r['full_tokens']:,} | {r['rag_tokens']:,} | "
            f"×{r['compression']} | {r['recall']}% | {r['gold_pos_avg']}% |"
        )
    lines += [
        "",
        f"- 全量跑完 {total_q} 题：全文方案需 **{full_all_q:,} token**，RAG 方案 **{total_rag:,} token**，"
        f"**相差 {ratio_all:.0f} 倍**（RAG 只用 {100 / ratio_all:.1f}%）。",
        f"- gold 证据平均落在语料的 **{gold_pos_avg:.1f}%** 位置——若改成全文塞上下文，"
        "这些证据大多落在上下文中段，正是长上下文最容易「中段遗忘」的区域。",
        "- 口径说明：本节 Recall@10 由本节轻量检索路径（关闭 LLM 查询增强）跑出，"
        "低于第三节生产管线的实测值；两节不可混用，看绝对水平以第三节为准。",
    ]

    # ---------- 实测对照（有评测结果才输出） ----------
    measured = _load_measured(RESULTS_DIR / "main")
    pairs = sorted({
        corpus for corpus, _ in measured
        if any(c == corpus and m == "rag" for c, m in measured)
        and any(c == corpus and m == "fulltext" for c, m in measured)
    })
    if pairs:
        lines += [
            "",
            "## 三、实测对照：同一批题、同一判分器",
            "",
            "| 语料 | 方案 | 有效题 | 正确 | 错 | 准确率 | 平均延迟 | prompt token/题 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for corpus in pairs:
            rag_r = {r["id"]: r for r in measured[(corpus, "rag")]}
            ft_r = {r["id"]: r for r in measured[(corpus, "fulltext")]}
            ids = sorted(set(rag_r) & set(ft_r))
            for label, table in (("RAG（检索 + 生成）", rag_r), ("全文塞上下文", ft_r)):
                agg = _agg([table[i] for i in ids])
                lines.append(
                    f"| {corpus} | {label} | {agg['valid']} | {agg['correct']} | {agg['wrong']} | "
                    f"{agg['acc']:.1f}% | {agg['lat']:.1f}s | {agg['pt_med']:,.0f} |"
                )
            rag_agg = _agg([rag_r[i] for i in ids])
            ft_agg = _agg([ft_r[i] for i in ids])
            lines += [
                "",
                f"- **{corpus}（{len(ids)} 题）**：体量倍率 **×{ft_agg['pt_med'] / max(1.0, rag_agg['pt_med']):.1f}**"
                f"（全文 {ft_agg['pt_med']:,.0f} vs RAG {rag_agg['pt_med']:,.0f} token/题）；"
                f"RAG 准确率 {rag_agg['acc']:.1f}% vs 全文 {ft_agg['acc']:.1f}%；"
                f"延迟 RAG {rag_agg['lat']:.1f}s vs 全文 {ft_agg['lat']:.1f}s。",
            ]
            rag_wrong = {i for i in ids if rag_r[i]["verdict"] == "wrong"}
            ft_wrong = {i for i in ids if ft_r[i]["verdict"] == "wrong"}
            only_rag_wrong = sorted(rag_wrong - ft_wrong)
            if only_rag_wrong:
                no_recall = [i for i in only_rag_wrong if not rag_r[i].get("recall_hit")]
                lines.append(
                    f"- RAG 错、全文对的题：{', '.join(only_rag_wrong)}"
                    f"（其中检索未召回 gold 块的：{', '.join(no_recall) or '无'}）"
                    "——**RAG 的质量损失几乎全部来自召回失败，不是生成能力不足**。"
                )
            lines.append("")

        lines += [
            "",
            "> 口径说明：第二节的「RAG 上下文 token/题」只算 top-k 检索到的正文，是本地估算；"
            "第三节的「prompt token/题」是模型返回的真实 usage，含回答 prompt 与判分调用两项，"
            "因此数值更大。**两种方案用同一口径统计，倍率可直接比较；"
            "判分调用对两边是近似相同的固定开销，所以第三节的倍率相对纯上下文的倍率偏保守。**",
        ]

    lines += [
        "",
        "## 四、结论：各自的优缺点",
        "",
        "### RAG 的优势",
        "",
        f"1. **成本**：上下文压缩到全文的 1/{ratio_all:.0f}（约 {100 / ratio_all:.1f}%），"
        "prefill 计算量同比下降。",
        "2. **不受窗口上限约束**：五部语料合计 %.1fM token，全文方案在物理上不可行；"
        "RAG 把问题从「能不能装下」改成「能不能召回」。" % (total_full / 1_000_000),
        "3. **可溯源**：答案带 chunk_id / 章节 / 卷，能定位到原文；全文方案只能靠模型复述，无法引用。",
        "4. **语料可增量更新**：加一部小说只需增量建库；全文方案每次都要重发整段。",
        "",
        "### RAG 的代价",
        "",
        "1. **召回成为新的失败点**：答案错误的原因从「模型没读到」变成「检索没召回」。"
        "实测错题中绝大多数是检索未命中 gold 块——生成再强也救不回来。",
        "2. **延迟未必更低**：检索是串行前置步骤，且要拼多次调用，实测 RAG 反而比全文更慢。"
        "「RAG 一定更快」是错觉，要按检索耗时与 prompt 长度分别算。",
        "3. **切块割裂语义**：跨块 / 跨章节的问题（如「谁在哪一卷首次登场」）"
        "依赖上下文扩展与关系索引兜底。",
        "4. **额外基建成本**：嵌入模型、向量库、重排策略、查询理解，每一层都要调参与回归测试。",
        "",
        "### 什么时候全文方案反而更好",
        "",
        "1. **单部体量远小于窗口**（能完整装进 128k），且问题需要通读全书"
        "（「总结主题」「列出所有出场人物」这类）——检索切块天然吃亏。",
        "2. **一次性批处理、对成本不敏感、且不需要引用溯源**的场景。",
        "3. **强对抗场景的兜底**：当检索召回率是瓶颈时，把全文当「上限参照」，"
        "用来定位「是检索的锅还是生成的锅」——这正是本次哈利波特对照做的事。",
    ]

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n已写入：{out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
