"""核对 A 批四个变体的均值与逐语料数字（只读原始 JSON）。

回答两个问题:
1. DS 报的「富化后 rerank_only 平均 MRR +0.034 / R@1 +4.0」是否成立?
2. DS 报的「HP 的 A2 rerank_only MRR = 0.6771」是否成立?
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TAGS = {
    "A1_plain": "纯正文",
    "A0_kwtext": "A0 复用正文向量/存富化文本",
    "A2_ctx": "A2 富化重新编码",
    "A3_ctxkw": "A3 再加 keywords+locations",
}


def load(tag: str) -> dict:
    """tag 落在带时间戳的子目录里,按文件名定位而不是猜目录名。"""
    matches = sorted((ROOT / "eval" / "sweeps").glob(f"*/{tag}.json"))
    if not matches:
        raise FileNotFoundError(f"no eval record for tag {tag}")
    return json.loads(matches[-1].read_text(encoding="utf-8"))


def row_metrics(corpus_entry: dict) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for row in corpus_entry.get("rows", []):
        out[row["name"]] = row.get("metrics", {})
    return out


def main() -> int:
    data = {tag: load(tag) for tag in TAGS}
    by_tag: dict[str, dict[str, dict]] = {}
    for tag, payload in data.items():
        by_tag[tag] = {
            entry["corpus"]: row_metrics(entry) for entry in payload["results"]
        }

    corpora = sorted(by_tag["A1_plain"].keys())
    print(f"语料 ({len(corpora)}): {corpora}\n")

    # ---------- 结构自检 ----------
    for tag in TAGS:
        names = sorted({n for c in by_tag[tag].values() for n in c})
        print(f"{tag:12s} 配置名 = {names}")
    print()

    configs = {
        "不重排": "baseline",
        "重排": "rerank_only",
    }

    # ---------- 逐语料 ----------
    for label, cfg in configs.items():
        print(f"===== {label} ({cfg}) =====")
        header = f"{'语料':<12}" + "".join(f"{t:>12}" for t in TAGS)
        print(header)
        for corpus in corpora:
            cells = []
            for tag in TAGS:
                m = by_tag[tag].get(corpus, {}).get(cfg, {})
                cells.append(m.get("mrr"))
            print(f"{corpus:<12}" + "".join(
                f"{c:>12.5f}" if isinstance(c, float) else f"{'—':>12}" for c in cells
            ))
        # 等权平均
        means = {}
        for tag in TAGS:
            vals = [
                by_tag[tag][c][cfg]["mrr"]
                for c in corpora
                if cfg in by_tag[tag].get(c, {}) and "mrr" in by_tag[tag][c][cfg]
            ]
            means[tag] = sum(vals) / len(vals)
        print(f"{'等权均值':<12}" + "".join(f"{means[t]:>12.5f}" for t in TAGS))
        print(f"{'相对 A1':<12}" + "".join(
            f"{means[t] - means['A1_plain']:>+12.5f}" for t in TAGS
        ))
        # R@1
        print("  R@1:")
        r1means = {}
        for tag in TAGS:
            vals = []
            for c in corpora:
                m = by_tag[tag].get(c, {}).get(cfg, {})
                hits = m.get("hits") or {}
                n = m.get("n") or 0
                if "1" in hits and n:
                    vals.append(100.0 * hits["1"] / n)
            r1means[tag] = sum(vals) / len(vals) if vals else float("nan")
        print(f"  {'等权均值':<10}" + "".join(f"{r1means[t]:>12.2f}" for t in TAGS))
        print(f"  {'相对 A1':<10}" + "".join(
            f"{r1means[t] - r1means['A1_plain']:>+12.2f}" for t in TAGS
        ))
        # 加权(按 n)
        num = {t: 0.0 for t in TAGS}
        den = {t: 0 for t in TAGS}
        for tag in TAGS:
            for c in corpora:
                m = by_tag[tag].get(c, {}).get(cfg, {})
                ranks = m.get("ranks") or {}
                for r in ranks.values():
                    den[tag] += 1
                    num[tag] += (1.0 / r) if r else 0.0
        print(f"  {'全部题加权':<10}" + "".join(
            f"{num[t] / den[t]:>12.5f}" if den[t] else f"{'—':>12}" for t in TAGS
        ))
        print()

    # ---------- 逐题核对 ----------
    print("===== 关键单点核对 =====")
    for tag in TAGS:
        for corpus in corpora:
            m = by_tag[tag].get(corpus, {}).get("rerank_only")
            if m:
                print(f"  {tag:10s} {corpus:<12} rerank_only MRR={m.get('mrr'):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
