"""自动分块的本地召回对照：固定 BGE-M3、原文证据和字符预算。"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval" / "runners"))

from evaluate_retrieval_followup import CACHE, OUT, dense_eval, plans_for, structural_rechunk, unit
from evaluate_retrieval_optimization import (
    CACHE as PREVIOUS_CACHE,
    corpus_artifacts,
    evidence_coverage,
    evidence_spans,
    questions,
    rechunk,
    remap_questions,
    snapshot,
    write_json,
)

from scripts.build_corpus_db import load_env


def cached_fixed(payload):
    import numpy as np

    key = hashlib.sha256(("BAAI/bge-m3" + "\0" + "\0".join(payload["documents"])).encode()).hexdigest()
    path = PREVIOUS_CACHE / "embeddings" / f"{key}.npz"
    if not path.exists():
        raise RuntimeError("固定大小基线的已有本地缓存缺失")
    return unit(np.load(path)["vectors"])


def main():
    load_env(provider="env")
    import evaluate_retrieval_followup as followup
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    followup.OFFLINE = True
    torch.set_num_threads(3)
    base = ROOT / "cache/hf/hub/models--BAAI--bge-m3/snapshots"
    weights = next(path for path in sorted(base.iterdir()) if (path / "tokenizer.json").exists()
                   and ((path / "model.safetensors").exists() or (path / "pytorch_model.bin").exists()))
    tokenizer = AutoTokenizer.from_pretrained(str(weights), local_files_only=True)
    model = AutoModel.from_pretrained(str(weights), local_files_only=True, attn_implementation="sdpa").eval()

    def encode(texts):
        key = hashlib.sha256(json.dumps([weights.name, "CLS", texts], ensure_ascii=False).encode()).hexdigest()
        path = CACHE / "adaptive" / f"{key}.npz"
        if path.exists():
            return np.load(path)["vectors"]
        vectors = []
        started = time.perf_counter()
        for lo in range(0, len(texts), 4):
            inputs = tokenizer(texts[lo:lo + 4], padding=True, return_tensors="pt")
            if inputs["input_ids"].shape[1] > 8192:
                raise ValueError("分块超过 BGE-M3 上下文，不能静默截断")
            with torch.inference_mode():
                vectors.extend(model(**inputs).last_hidden_state[:, 0].numpy())
            print(f"本地 BGE 编码 {min(lo + 4, len(texts))}/{len(texts)}，{time.perf_counter() - started:.1f}s", flush=True)
        result = unit(vectors)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, vectors=result)
        return result

    corpus = "哈利波特"
    source = snapshot("chroma_db", corpus)
    chapters, _ = corpus_artifacts(corpus)
    qs = questions(corpus)
    spans, methods = evidence_spans(qs, source, chapters)
    plans = plans_for(corpus, qs)
    payloads = {str(size): rechunk(chapters, size) for size in (800, 1200, 1600)}
    payloads["structural"] = structural_rechunk(chapters)
    sample_indices = [0, len(payloads["800"]["ids"]) // 2, len(payloads["800"]["ids"]) - 1]
    sample = encode([payloads["800"]["documents"][i] for i in sample_indices])
    reference = cached_fixed(payloads["800"])[sample_indices]
    maximum_error = float(np.abs(sample - reference).max())
    maximum_cosine_loss = float((1 - np.sum(sample * reference, axis=1)).max())
    # 缓存与本地编码不一致时，所有基线重新用同一本地权重编码。
    reuse = maximum_error <= 0.0003 and maximum_cosine_loss <= 0.000001
    query_vectors = encode([plans[q["id"]].retrieval_query for q in qs])
    rows = []
    for name, payload in payloads.items():
        payload["embeddings"] = cached_fixed(payload) if name != "structural" and reuse else encode(payload["documents"])
        mapped = remap_questions(qs, spans, payload)
        metrics = dense_eval(payload, mapped, query_vectors, spans=spans)
        metadata = dict(zip(payload["ids"], payload["metadatas"], strict=False))
        lengths = dict(zip(payload["ids"], map(len, payload["documents"]), strict=False))
        budgets = {4000: 0, 8000: 0, 12000: 0}
        for qid, ids in metrics["top_ids"].items():
            for budget in budgets:
                used, chosen = 0, []
                for chunk_id in ids[:10]:
                    if used + lengths[chunk_id] > budget:
                        break
                    used += lengths[chunk_id]
                    chosen.append(chunk_id)
                budgets[budget] += evidence_coverage(spans[qid], metadata, chosen) >= 0.999999
        metrics["evidence_recall_char_budget"] = {str(k): v / len(qs) * 100 for k, v in budgets.items()}
        rows.append({"name": name, "chunks": len(payload["ids"]), "metrics": metrics,
                     "mean_chunk_chars": float(np.mean(list(lengths.values()))),
                     "mean_top10_chars": float(np.mean([sum(lengths[i] for i in ids[:10]) for ids in metrics["top_ids"].values()]))})
        write_json(OUT / "adaptive_local.json", {
            "corpus": corpus, "questions": len(qs), "model": "BAAI/bge-m3", "pooling": "CLS",
            "scope": "完整单书的精确 dense 召回；不含重排及回答判分",
            "mapping_methods": methods, "cached_baselines_reused": reuse,
            "query_backend": "本地同权重 CLS", "local_model_revision": weights.name,
            "completed": len(rows) == len(payloads),
            "cache_local_max_abs_error": maximum_error, "cache_local_max_cosine_loss": maximum_cosine_loss,
            "overlap_chars": 120, "structural_bounds_chars": [800, 1200, 1600], "results": rows,
        })
        print(f"分块 {name}: MRR@10={metrics['mrr10']:.4f}, fullR10={metrics['evidence_full_recall']['10']:.1f}", flush=True)


if __name__ == "__main__":
    main()
