"""Late chunking 可行性探针（只读，不建库、不调 API）。

回答三个问题:
1. bge-m3 的 8192 token 上限下,一个章节要切成几个窗口?
2. 现有的 chunk 字符区间能不能精确映射到 token 区间并池化(覆盖率)?
3. late-chunking 向量与"整块独立编码"向量的余弦,差多少?(确认它确实带来了不同的表示)

依赖本地权重: 需要 transformers + torch,权重从 HF 拉取。
用法:
    $env:HF_HOME=".../cache/hf"; $env:HF_HUB_DISABLE_SYMLINKS="1"
    .venv/Scripts/python.exe eval/runners/probe_late_chunking.py --corpus 魔戒 --chapters 1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

MODEL_ID = "BAAI/bge-m3"
MAX_SEQ = 8192          # bge-m3 max_position_embeddings = 8194 -> 实际可用 8192
SAFETY = 8              # 给 <s>/</s> 留位置
WINDOW = 7000           # 单窗口 token 预算
OVERLAP = 500           # 窗口重叠,防止块正好压在边界上


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Late chunking feasibility probe")
    p.add_argument("--corpus", default="魔戒")
    p.add_argument("--chapters", type=int, default=1, help="探查前 N 个章节")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", default="eval/sweeps/late_chunking_probe.md")
    return p.parse_args()


def load_corpus(corpus: str) -> tuple[dict[str, dict], list[dict]]:
    base = ROOT / "processed" / "corpora" / corpus
    chapters = {
        json.loads(line)["chapter_id"]: json.loads(line)
        for line in (base / "chapters.jsonl").open(encoding="utf-8")
    }
    chunks = [json.loads(line) for line in (base / "chunks.jsonl").open(encoding="utf-8")]
    return chapters, chunks


def window_spans(tokenizer, text: str) -> list[tuple[int, int]]:
    """把章节切成字符区间窗口,使每个窗口的 token 数 <= WINDOW。"""
    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    if not offsets:
        return []
    if len(offsets) <= WINDOW:
        return [(0, len(text))]
    spans: list[tuple[int, int]] = []
    start_tok = 0
    while start_tok < len(offsets):
        end_tok = min(start_tok + WINDOW, len(offsets))
        char_lo = offsets[start_tok][0]
        char_hi = offsets[end_tok - 1][1]
        spans.append((char_lo, char_hi))
        if end_tok >= len(offsets):
            break
        start_tok = max(start_tok + 1, end_tok - OVERLAP)
    return spans


def encode_window(tokenizer, model, text: str) -> tuple[np.ndarray, np.ndarray]:
    """返回 (token 向量矩阵, token 的字符区间数组)。"""
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = torch.tensor([enc["input_ids"]])
    with torch.no_grad():
        hidden = model(input_ids=ids).last_hidden_state[0].numpy()
    return hidden, np.asarray(enc["offset_mapping"])


def main() -> int:
    args = parse_args()
    torch.set_num_threads(args.threads)

    print(f"加载 {MODEL_ID} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID)
    model.eval()
    print("权重就绪", flush=True)

    chapters, chunks = load_corpus(args.corpus)
    by_chapter: dict[str, list[dict]] = {}
    for chunk in chunks:
        by_chapter.setdefault(chunk["chapter_id"], []).append(chunk)

    # 取正文最长的前 N 个章节——那才是真正考验窗口切分的地方
    picked = sorted(
        (cid for cid in by_chapter if cid in chapters),
        key=lambda cid: -len(chapters[cid]["text"]),
    )[: args.chapters]

    lines: list[str] = [
        "# Late chunking 可行性探针",
        "",
        f"- 语料:`{args.corpus}`,探查 {len(picked)} 个章节(按正文长度取最大者)",
        f"- 模型:`{MODEL_ID}`(max_position_embeddings=8194),窗口 {WINDOW} tok / 重叠 {OVERLAP} tok",
        "",
        "| 章节 | 正文字符 | 整章 token | 窗口数 | 块数 | 池化成功 | 未覆盖 | 编码耗时(s) | tok/s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    total_cos: list[float] = []
    for cid in picked:
        chapter = chapters[cid]
        text = chapter["text"]
        chapter_chunks = sorted(by_chapter[cid], key=lambda c: c["char_start"])
        chapter_start = chapter["char_start"]

        n_all = len(tokenizer(text, add_special_tokens=False)["input_ids"])
        spans = window_spans(tokenizer, text)

        # 每个 chunk 只归属一个窗口:与它重叠最多 token 的那个
        assigned: dict[str, int] = {}
        for idx, (w_lo, w_hi) in enumerate(spans):
            for chunk in chapter_chunks:
                lo = chunk["char_start"] - chapter_start
                hi = chunk["char_end"] - chapter_start
                inter = min(hi, w_hi) - max(lo, w_lo)
                if inter > 0 and inter > assigned.get(chunk["chunk_id"], (0, -1))[0]:
                    assigned[chunk["chunk_id"]] = (inter, idx)  # type: ignore[assignment]

        chunk_vectors: dict[str, np.ndarray] = {}
        t0 = time.time()
        produced_tokens = 0
        for idx, (w_lo, w_hi) in enumerate(spans):
            hidden, offsets = encode_window(tokenizer, model, text[w_lo:w_hi])
            produced_tokens += len(offsets)
            members = [c for c in chapter_chunks if assigned.get(c["chunk_id"], (0, -1))[1] == idx]
            for chunk in members:
                lo = chunk["char_start"] - chapter_start - w_lo
                hi = chunk["char_end"] - chapter_start - w_lo
                sel = (offsets[:, 0] < hi) & (offsets[:, 1] > lo)
                if not int(sel.sum()):
                    continue
                vec = hidden[sel].mean(axis=0)
                chunk_vectors[chunk["chunk_id"]] = vec / max(float(np.linalg.norm(vec)), 1e-9)
        elapsed = time.time() - t0

        # 对照:整块独立编码(即现状),取 CLS 并归一
        sample = chapter_chunks[: min(8, len(chapter_chunks))]
        enc = tokenizer(
            [c["text"] for c in sample],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        with torch.no_grad():
            independent = model(**enc).last_hidden_state[:, 0]
        independent = independent / independent.norm(dim=-1, keepdim=True)
        for i, chunk in enumerate(sample):
            vec = chunk_vectors.get(chunk["chunk_id"])
            if vec is None:
                continue
            total_cos.append(float(np.dot(vec, independent[i].numpy())))

        success = sum(1 for c in chapter_chunks if c["chunk_id"] in chunk_vectors)
        lines.append(
            f"| {chapter['title'][:18]} | {len(text):,} | {n_all:,} | {len(spans)} | "
            f"{len(chapter_chunks)} | {success} | {len(chapter_chunks) - success} | "
            f"{elapsed:.1f} | {produced_tokens / max(elapsed, 1e-9):.0f} |"
        )
        print(lines[-1], flush=True)

    if total_cos:
        lines += [
            "",
            f"同块「late pooling 向量」与「独立 CLS 向量」的余弦相似度:"
            f"均值 **{np.mean(total_cos):.3f}**,范围 {np.min(total_cos):.3f} ~ {np.max(total_cos):.3f}"
            f"(n={len(total_cos)})。",
            "",
            "> 余弦明显低于 1 说明两种表示确实不同 —— late chunking 不是等价改写。",
        ]

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n已写入:{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
