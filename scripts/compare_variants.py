"""把多批检索扫描结果并排成一张表 —— 回答"换一种库/换一个变量，效果差多少"。

为什么单开一个脚本
------------------
``sweep_retrieval.py`` 一次只能跑一个向量库（``RAG_CHROMA_DB_DIR`` 决定读哪个库），
所以「纯正文 vs 富化进文本 vs 富化进 embedding」必然是**几次独立运行**。
本脚本负责把它们对齐到同一张表上：

* 按**语料**分组（同一部书在不同库里的结果放一起才有意义，跨书不可平均）
* 每个变体在每个配置下取 MRR / R@1 / R@10 / nDCG@10
* 同时给出**相对基准的差值**（Δ），差值比绝对值更抗"这一批题恰好偏易"的干扰
* 把各批的**重排降级**标记一并汇总 —— 降级的格子直接标 ⚠️，不给结论

用法::

    python scripts/compare_variants.py \\
        --variant A1_plain:纯正文 A0_kwtext:富化进文档文本 \\
                  A2_ctx:富化进embedding A3_ctxkw:再加keywords
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SWEEPS_DIR = ROOT / "eval" / "sweeps"

# 每张表要展示的指标(键取自 sweep 的 metrics)
METRICS = [
    ("mrr", "MRR", "{:.4f}"),
    ("r1", "R@1", "{:.1f}"),
    ("r5", "R@5", "{:.1f}"),
    ("r10", "R@10", "{:.1f}"),
    ("ndcg10", "nDCG@10", "{:.4f}"),
]


def find_latest(tag: str) -> Path | None:
    """在 eval/sweeps/ 下找**最新**一次包含该 tag 的结果目录。"""
    matches = sorted(
        (p for p in SWEEPS_DIR.glob(f"*/{tag}.json")),
        key=lambda p: p.parent.name,
        reverse=True,
    )
    return matches[0] if matches else None


def load_tag(tag: str) -> dict[str, dict]:
    """返回 ``{corpus: {config_name: metrics}}``。"""
    path = find_latest(tag)
    if path is None:
        raise SystemExit(f"找不到 tag={tag} 的结果（eval/sweeps/*/{tag}.json）")
    payload = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, dict] = {}
    for block in payload.get("results") or []:
        out[block["corpus"]] = {
            row["name"]: row["metrics"] for row in block.get("rows") or []
        }
    print(f"  {tag:14s} ← {path.parent.name}/{path.name}")
    return out


def degraded_of(metrics: dict) -> bool:
    stats = metrics.get("rerank_stats") or {}
    return bool(stats.get("failed_batches") or stats.get("missing_scores"))


def fmt(value, pattern: str) -> str:
    if value is None:
        return "—"
    try:
        return pattern.format(float(value))
    except (TypeError, ValueError):
        return "—"


def variant_table(
    corpus: str,
    variants: list[tuple[str, str]],
    data: dict[str, dict[str, dict]],
    base_key: str,
) -> str:
    """一个语料一张表:行=指标,列=变体(附 Δ 相对基准)。"""
    configs = sorted({name for tag, _ in variants for name in data.get(tag, {}).get(corpus, {})})
    if not configs:
        return f"### {corpus}\n\n（无数据）\n"
    lines = [f"### {corpus}", ""]
    for config in configs:
        header = "| 指标 | " + " | ".join(label for _, label in variants) + " |"
        lines.append(f"**配置 `{config}`**")
        lines.append("")
        lines.append(header)
        lines.append("|" + "|".join(["---"] * (len(variants) + 1)) + "|")
        base_metrics = data.get(base_key, {}).get(corpus, {}).get(config, {})
        for key, label, pattern in METRICS:
            cells = []
            for tag, _ in variants:
                metrics = data.get(tag, {}).get(corpus, {}).get(config, {})
                if not metrics.get("n"):
                    cells.append("—")
                    continue
                value = metrics.get(key)
                text = fmt(value, pattern)
                if tag != base_key and base_metrics.get(key) is not None and value is not None:
                    delta = float(value) - float(base_metrics[key])
                    if key.startswith("r") or key == "ndcg10":
                        text += f" ({delta:+.1f})"
                    else:
                        text += f" ({delta:+.4f})"
                if degraded_of(metrics):
                    text += " ⚠️"
                cells.append(text)
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="多批扫描结果并排对比")
    parser.add_argument("--variant", nargs="+", required=True,
                        help="tag:标签 形式,可给多个;第一个作为基准")
    parser.add_argument("--out", default="", help="输出 markdown 路径")
    args = parser.parse_args()

    variants: list[tuple[str, str]] = []
    for token in args.variant:
        tag, _, label = token.partition(":")
        variants.append((tag.strip(), (label or tag).strip()))

    print("读取结果：")
    data = {tag: load_tag(tag) for tag, _ in variants}
    base_key = variants[0][0]

    corpora: list[str] = []
    for tag, _ in variants:
        for corpus in data[tag]:
            if corpus not in corpora:
                corpora.append(corpus)

    markdown = [
        "# 检索侧变体对比",
        "",
        "每个格子格式为 `值 (Δ相对基准)`；带 ⚠️ 表示该次重排降级，指标不可信。",
        "",
        "基准：" + f"`{variants[0][1]}`（tag `{base_key}`）",
        "",
    ]
    for corpus in corpora:
        markdown.append(variant_table(corpus, variants, data, base_key))
        markdown.append("")

    text = "\n".join(markdown)
    print()
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"\n已写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
