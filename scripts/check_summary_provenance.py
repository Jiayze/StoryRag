"""核对 summary 的来源：LLM 生成，还是规则截断？（只读）"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def is_prefix_of_text(summary: str, text: str) -> bool:
    head = summary.strip()[:40]
    return bool(head) and head in text[:600]


def main() -> int:
    lines: list[str] = []
    for corpus in ("魔戒", "哈利波特", "冰与火之歌", "美国众神"):
        base = ROOT / "processed" / "corpora" / corpus
        if not base.exists():
            lines.append(f"[{corpus}] 缺失")
            continue
        chapters = [json.loads(x) for x in (base / "chapters.jsonl").open(encoding="utf-8")]
        chunks = [json.loads(x) for x in (base / "chunks.jsonl").open(encoding="utf-8")]

        ch_prefix = sum(1 for c in chapters if is_prefix_of_text(c["summary"], c["text"]))
        ck_prefix = sum(1 for c in chunks if is_prefix_of_text(c["summary"], c["text"]))
        ch_llm = sum(1 for c in chapters if c["metadata"].get("llm_enriched"))
        ck_llm = sum(1 for c in chunks if c["metadata"].get("llm_enriched"))

        lines.append(f"### {corpus}")
        lines.append(
            f"  chapters={len(chapters)}  summary是text前缀={ch_prefix}"
            f" ({ch_prefix / max(1, len(chapters)) * 100:.0f}%)  llm_enriched标记={ch_llm}"
        )
        lines.append(
            f"  chunks  ={len(chunks)}  summary是text前缀={ck_prefix}"
            f" ({ck_prefix / max(1, len(chunks)) * 100:.0f}%)  llm_enriched标记={ck_llm}"
        )
        sample = chunks[5] if len(chunks) > 5 else chunks[0]
        lines.append(f"  chunk.summary = {sample['summary'][:70]!r}")
        lines.append(f"  chunk.text    = {sample['text'][:70]!r}")
        lines.append(f"  chapter.summary = {chapters[2]['summary'][:70]!r}")
        lines.append("")

    out = ROOT / "eval" / "sweeps" / "_summary_provenance.txt"
    out.write_text("\n".join(lines), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
