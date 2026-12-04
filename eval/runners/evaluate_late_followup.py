"""本地 Jina v3 对照：完整《哈利波特》候选池，普通分块与 late chunking。

使用模型原生查询/正文任务适配器和均值池化。窗口变化时固定 800 字符
检索块，不调用远程 embedding、重排或 LLM，不改正式索引。
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval" / "runners"))

from evaluate_retrieval_followup import CACHE, OUT, dense_eval, plans_for, unit
from evaluate_retrieval_optimization import (
    corpus_artifacts,
    evidence_spans,
    questions,
    rechunk,
    remap_questions,
    snapshot,
    write_json,
)

from scripts.build_corpus_db import load_env

MODEL_REVISION = "ab036b023d30b4d1138c4c3bfa9f0c445ab455d6"
CODE_REVISION = "bd55a5ec8e6c0fb1d6c26efb4b6a4a74ce8a88d3"


def covering_windows(length: int, capacity: int, spans: list[tuple[int, int]]):
    """以最大块跨度确定重叠，保证每块完整落在至少一个编码窗口中。"""
    widest = max(hi - lo for lo, hi in spans)
    if widest >= capacity:
        raise ValueError("块的 token 跨度不小于窗口容量")
    stride = capacity - widest
    windows = []
    for lo in range(0, length, stride):
        hi = min(lo + capacity, length)
        windows.append((lo, hi))
        if hi == length:
            break
    assignments = []
    for lo, hi in spans:
        options = [i for i, (left, right) in enumerate(windows) if left <= lo and hi <= right]
        if not options:
            raise ValueError("完整块未被编码窗口覆盖")
        assignments.append(max(options, key=lambda i: min(lo - windows[i][0], windows[i][1] - hi)))
    return windows, assignments


def use_cpu_sdpa(model):
    """用等价的 PyTorch CPU 注意力降低长窗口内存；先验证原实现数值。"""
    from types import MethodType

    import torch
    import torch.nn.functional as functional

    modules = [module for module in model.modules() if type(module).__name__ == "SelfAttention"]
    if not modules:
        raise RuntimeError("未找到官方 CPU 注意力实现")

    def forward(self, qkv, causal=None, key_padding_mask=None):
        q, k, v = [value.permute(0, 2, 1, 3) for value in qkv.unbind(dim=2)]
        mask = key_padding_mask[:, None, None, :] if key_padding_mask is not None else None
        output = functional.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=0.0,
            is_causal=self.causal if causal is None else causal, scale=self.softmax_scale,
        )
        return output.permute(0, 2, 1, 3)

    torch.manual_seed(42)
    sample = torch.randn(2, 37, 3, 16, 64)
    mask = torch.ones(2, 37, dtype=torch.bool)
    mask[1, -5:] = False
    with torch.inference_mode():
        expected = modules[0](sample, key_padding_mask=mask)
        actual = forward(modules[0], sample, key_padding_mask=mask)
    maximum_error = float((expected - actual).abs().max())
    if not torch.allclose(expected, actual, atol=2e-6, rtol=1e-5):
        raise RuntimeError(f"CPU 注意力替换数值不一致：{maximum_error}")
    for module in modules:
        module.forward = MethodType(forward, module)
    return maximum_error


def native_vectors(model, texts, task):
    import numpy as np

    key = hashlib.sha256(json.dumps([MODEL_REVISION, CODE_REVISION, task, texts], ensure_ascii=False).encode()).hexdigest()
    path = CACHE / "late" / f"native_{key}.npz"
    if path.exists():
        return np.load(path)["vectors"]
    vectors = []
    started = time.perf_counter()
    for lo in range(0, len(texts), 4):
        vectors.extend(model.encode(texts[lo:lo + 4], task=task, batch_size=4, max_length=8192,
                                    normalize_embeddings=True, show_progress_bar=False))
        print(f"Jina {task} {min(lo + 4, len(texts))}/{len(texts)}，{time.perf_counter() - started:.1f}s", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    result = unit(vectors)
    np.savez_compressed(path, vectors=result)
    return result


def late_vectors(model, tokenizer, chapters, payload, window):
    import numpy as np
    import torch

    result = np.zeros((len(payload["ids"]), 1024), dtype="float32")
    prefix = model._task_instructions["retrieval.passage"]
    adapter = torch.tensor([model._adaptation_map["retrieval.passage"]], dtype=torch.int32)
    windows_count, cache_hits, seconds = 0, 0, 0.0
    for chapter in chapters:
        text = re.sub(r"\s+", "", chapter["text"])
        encoded = tokenizer(prefix + text, add_special_tokens=False, return_offsets_mapping=True)
        cut = next(i for i, (_lo, hi) in enumerate(encoded["offset_mapping"]) if hi > len(prefix))
        prefix_ids = encoded["input_ids"][:cut]
        body_ids = encoded["input_ids"][cut:]
        offsets = np.asarray([(max(0, lo - len(prefix)), hi - len(prefix))
                              for lo, hi in encoded["offset_mapping"][cut:]])
        members = [i for i, meta in enumerate(payload["metadatas"]) if meta["chapter_id"] == chapter["chapter_id"]]
        spans = []
        for i in members:
            meta = payload["metadatas"][i]
            tokens = np.flatnonzero((offsets[:, 0] < meta["compact_end"]) & (offsets[:, 1] > meta["compact_start"]))
            spans.append((int(tokens[0]), int(tokens[-1]) + 1))
        capacity = window - len(prefix_ids) - tokenizer.num_special_tokens_to_add(pair=False)
        windows, assignments = covering_windows(len(body_ids), capacity, spans)
        for j, (lo, hi) in enumerate(windows):
            selected = [(i, span) for i, span, assigned in zip(members, spans, assignments, strict=False) if assigned == j]
            if not selected:
                continue
            windows_count += 1
            key = hashlib.sha256(json.dumps([
                MODEL_REVISION, CODE_REVISION, chapter["chapter_id"], text, window, lo, hi,
                [(payload["ids"][i], span) for i, span in selected],
            ], ensure_ascii=False).encode()).hexdigest()
            path = CACHE / "late" / f"window_{key}.npz"
            if path.exists():
                vectors = np.load(path)["vectors"]
                cache_hits += 1
            else:
                # BOS + 指令 + 正文窗口 + EOS；不截断，不把整章向量当作块向量。
                input_ids = tokenizer.build_inputs_with_special_tokens(prefix_ids + body_ids[lo:hi])
                if len(input_ids) > window:
                    raise ValueError("编码窗口超过指定的 token 上限")
                ids = torch.tensor([input_ids], dtype=torch.long)
                started = time.perf_counter()
                with torch.inference_mode():
                    hidden = model(input_ids=ids, attention_mask=torch.ones_like(ids), adapter_mask=adapter)[0][0].float().numpy()
                seconds += time.perf_counter() - started
                pooled = []
                shift = 1 + len(prefix_ids)
                for _i, (start, end) in selected:
                    first, last = shift + start - lo, shift + end - lo
                    # 与论文一致，首/末块包含各自窗口的前缀及特殊 token。
                    if start == lo:
                        first = 0
                    if end == hi:
                        last = len(input_ids)
                    pooled.append(hidden[first:last].mean(axis=0))
                vectors = unit(pooled)
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, vectors=vectors)
            for (i, _span), vector in zip(selected, vectors, strict=False):
                result[i] = vector
            print(f"late window={window} {chapter['title']} {j + 1}/{len(windows)}，累计推理 {seconds:.1f}s", flush=True)
    if np.any(np.linalg.norm(result, axis=1) == 0):
        raise ValueError("存在未生成向量的块")
    return result, {"windows": windows_count, "cache_hits": cache_hits, "inference_seconds": seconds}


def main():
    load_env(provider="env")
    sys.path.insert(0, str(CACHE / "runtime"))
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    torch.set_num_threads(4)
    weights = ROOT / "cache" / "hf" / "hub" / "models--jinaai--jina-embeddings-v3" / "snapshots" / MODEL_REVISION
    config = AutoConfig.from_pretrained(str(weights), trust_remote_code=True,
                                       code_revision=CODE_REVISION, local_files_only=True)
    config.use_flash_attn = False
    config.fused_bias_fc = config.fused_mlp = config.fused_dropout_add_ln = False
    model = AutoModel.from_pretrained(str(weights), config=config, trust_remote_code=True,
                                     code_revision=CODE_REVISION, local_files_only=True, torch_dtype=torch.float32).eval()
    tokenizer = AutoTokenizer.from_pretrained(str(weights), local_files_only=True)
    attention_error = use_cpu_sdpa(model)
    corpus = "哈利波特"
    source = snapshot("chroma_db", corpus)
    chapters, _ = corpus_artifacts(corpus)
    probe_chapter = chapters[0] | {"text": re.sub(r"\s+", "", chapters[0]["text"])[:200]}
    probe_payload = rechunk([probe_chapter], 800)
    normal_probe = native_vectors(model, probe_payload["documents"], "retrieval.passage")
    late_probe, _ = late_vectors(model, tokenizer, [probe_chapter], probe_payload, 2048)
    pooling_error = float(abs(normal_probe - late_probe).max())
    if pooling_error > 1e-5:
        raise RuntimeError(f"单块 late 池化与原生编码不一致：{pooling_error}")
    qs = questions(corpus)
    spans, methods = evidence_spans(qs, source, chapters)
    payload = rechunk(chapters, 800)
    mapped = remap_questions(qs, spans, payload)
    plans = plans_for(corpus, qs)
    qvectors = native_vectors(model, [plans[q["id"]].retrieval_focus for q in qs], "retrieval.query")
    ordinary = native_vectors(model, payload["documents"], "retrieval.passage")
    rows = [{"name": "jina_v3_independent", "metrics": dense_eval(payload | {"embeddings": ordinary}, mapped, qvectors, spans=spans)}]
    report = {"corpus": corpus, "model": "jinaai/jina-embeddings-v3", "model_revision": MODEL_REVISION,
              "code_revision": CODE_REVISION, "questions": len(qs), "chapters": len(chapters),
              "chunks": len(payload["ids"]), "chunk_size_chars": 800, "overlap_chars": 120,
              "cpu_attention_max_error": attention_error, "single_chunk_pooling_max_error": pooling_error,
              "mapping_methods": methods,
              "scope": "完整单书候选池；全部既有题目；仅 dense 召回，不代表重排或回答准确率", "results": rows}
    write_json(OUT / "late.json", report)
    for window in (2048, 4096, 8192):
        vectors, details = late_vectors(model, tokenizer, chapters, payload, window)
        rows.append({"name": f"jina_v3_late_{window}", "details": details,
                     "metrics": dense_eval(payload | {"embeddings": vectors}, mapped, qvectors, spans=spans)})
        write_json(OUT / "late.json", report)
        print(f"完成 {rows[-1]['name']} MRR@10={rows[-1]['metrics']['mrr10']:.4f} R56={rows[-1]['metrics']['r56']:.1f}", flush=True)


if __name__ == "__main__":
    main()
