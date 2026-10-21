"""对原始十二块样本分离 token 化、位置和邻文的影响，只写独立诊断产物。"""

from __future__ import annotations

import json
import os
import sys
import time
from bisect import bisect_left, bisect_right
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


def main() -> None:
    import numpy as np
    import torch

    from preprocessing.storage import load_corpus_result
    from retrieval.late_chunking import LateChunkingEmbeddings
    from scripts.build_late_chunking_db import select_chapters

    torch.set_num_threads(4)
    result = select_chapters(load_corpus_result("魔戒", ROOT / "processed"), 3)
    encoder = LateChunkingEmbeddings(
        "BAAI/bge-m3", window_tokens=2048, overlap_tokens=256,
        cache_dir=ROOT / "cache/hf/hub",
    )
    capacity = encoder._ensure_loaded()
    tokenizer = encoder._tokenizer
    question = "波罗莫是怎么死的？"
    query = np.asarray(encoder.embed_query(question))
    ids = [chunk.chunk_id for chunk in result.chunks]
    gold = "chunk_d8113cda37a0cc14aff9c597"
    vectors = {name: [] for name in (
        "independent_text_mean", "independent_source_tokens_mean",
        "source_tokens_position_shift", "nearby_context_128", "nearby_context_512",
    )}
    details = []
    started = time.perf_counter()
    for chapter in result.chapters:
        chunks = [chunk for chunk in result.chunks if chunk.chapter_id == chapter.chapter_id]
        char_spans = encoder._chunk_char_spans(chapter, chunks)
        tokens = tokenizer(chapter.text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = tokens["offset_mapping"]
        token_spans = [(bisect_right([hi for _, hi in offsets], lo),
                        bisect_left([lo for lo, _ in offsets], hi)) for lo, hi in char_spans]
        windows = encoder._assign_windows(
            len(tokens["input_ids"]), [(i, lo, hi) for i, (lo, hi) in enumerate(token_spans)], capacity,
        )
        assignment = {i: window for window, members in windows.items() for i, _, _ in members}
        for index, (chunk, (lo, hi)) in enumerate(zip(chunks, token_spans, strict=True)):
            text_ids = tokenizer(chunk.text, add_special_tokens=False)["input_ids"]
            source_ids = tokens["input_ids"][lo:hi]
            vectors["independent_text_mean"].append(encoder._pool(encoder._encode_window(text_ids)))
            vectors["independent_source_tokens_mean"].append(encoder._pool(encoder._encode_window(source_ids)))
            shift = lo - assignment[index][0]
            # 只检验整体绝对位置偏移的敏感性；这是诊断，不等同于原窗口中的注意力结构。
            template = encoder._special_template
            content = [i for i, special in enumerate(template["special_tokens_mask"]) if not special]
            first, last = content[0], content[-1] + 1
            input_ids = template["input_ids"][:first] + source_ids + template["input_ids"][last:]
            tensor = torch.tensor([input_ids])
            padding_index = encoder._encoder.config.pad_token_id
            positions = torch.arange(len(input_ids)).unsqueeze(0) + padding_index + 1 + shift
            with torch.inference_mode():
                hidden = encoder._encoder(
                    input_ids=tensor, attention_mask=torch.ones_like(tensor), position_ids=positions,
                ).last_hidden_state[0, first:first + len(source_ids)].float()
            vectors["source_tokens_position_shift"].append(encoder._pool(hidden))
            for radius in (128, 512):
                left, right = max(0, lo - radius), min(len(tokens["input_ids"]), hi + radius)
                hidden = encoder._encode_window(tokens["input_ids"][left:right])
                vectors[f"nearby_context_{radius}"].append(encoder._pool(hidden[lo - left:hi - left]))
            details.append({
                "chunk_id": chunk.chunk_id, "chapter": chapter.title,
                "independent_tokens": len(text_ids), "source_span_tokens": hi - lo,
                "token_span": [lo, hi], "window": list(assignment[index]), "local_position": shift,
            })
            print(f"diagnostic {len(details)}/{len(ids)} {time.perf_counter() - started:.1f}s", flush=True)
    if [detail["chunk_id"] for detail in details] != ids:
        raise ValueError("按章节编码后的 chunk 顺序与候选顺序不一致")
    vectors["formal_late_2048"] = encoder.embed_chunks(result.chapters, result.chunks)
    encoder.window_tokens = 4096
    vectors["formal_late_4096"] = encoder.embed_chunks(result.chapters, result.chunks)
    rows = []
    for method, matrix in vectors.items():
        matrix = np.asarray(matrix, dtype=np.float64)
        scores = matrix @ query
        order = np.lexsort((np.asarray(ids), -scores))
        rank = int(np.flatnonzero(order == ids.index(gold))[0]) + 1
        rows.append({
            "method": method, "gold_rank": rank, "gold_similarity": float(scores[ids.index(gold)]),
            "top3": [{"chunk_id": ids[i], "similarity": float(scores[i])} for i in order[:3]],
            "mean_cosine_with_independent_text": float(np.mean(np.sum(
                matrix * np.asarray(vectors["independent_text_mean"]), axis=1,
            ))),
        })
    report = {
        "question": question, "gold_chunk": gold, "candidate_count": len(ids),
        "scope": "固定原十二块候选与mean查询；token化、整体位置偏移及邻文范围消融。位置偏移包含special，不是纯注意力因果分解。",
        "details": details, "results": rows, "seconds": time.perf_counter() - started,
    }
    out = ROOT / "artifacts/late_chunking_expanded"
    out.mkdir(parents=True, exist_ok=True)
    (out / "sample_diagnosis.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(out / "sample_vectors.npz", ids=np.asarray(ids), query=query,
                        **{name: np.asarray(matrix) for name, matrix in vectors.items()})
    print(json.dumps(rows, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
