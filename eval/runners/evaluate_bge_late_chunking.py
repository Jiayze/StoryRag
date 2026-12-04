"""离线比较 BGE-M3 的独立池化与 late chunking，不访问或修改向量库。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from types import MethodType

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
# 独立池化算法变化时递增此版本；仅修改报告字段不使已有向量失效。
CACHE_VERSION = 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpora", nargs="+", default=["哈利波特", "美国众神"])
    parser.add_argument("--windows", nargs="+", type=int, default=[2048, 4096])
    parser.add_argument("--overlap", type=int, default=256)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", default="artifacts/late_chunking_expanded")
    args = parser.parse_args()
    if args.threads < 1 or not args.windows or any(window <= args.overlap + 2 for window in args.windows):
        parser.error("线程必须为正数，窗口扣除 special tokens 后必须大于重叠量")
    if args.overlap < 0 or len(set(args.corpora)) != len(args.corpora):
        parser.error("重叠量不能为负数，语料名称不能重复")
    return args


def fingerprint(payload: object) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def save_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_cache(path: Path, key: str) -> dict[str, np.ndarray] | None:
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as cached:
        if str(cached["key"].item()) != key:
            return None
        arrays = {name: cached[name] for name in cached.files if name != "key"}
    if any(not np.isfinite(value).all() for name, value in arrays.items() if name != "elapsed_seconds"):
        raise ValueError(f"缓存含无效向量：{path}")
    return arrays


def save_cache(path: Path, key: str, arrays: dict[str, np.ndarray]) -> None:
    # 临时文件在同一个专属目录中；中断不会留下被误认为完整结果的缓存。
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, key=np.asarray(key), **arrays)
    temporary.replace(path)


def gold_ids(question: dict, candidate_ids: set[str]) -> list[str]:
    values = question.get("gold_chunk_ids") or [question.get("gold_chunk_id")]
    if isinstance(values, str) or not values or any(not isinstance(value, str) or not value for value in values):
        raise ValueError(f"问题 {question.get('id')} 没有合法 gold chunk ID")
    missing = sorted(set(values) - candidate_ids)
    if missing:
        raise ValueError(f"问题 {question.get('id')} 的 gold 不在完整候选池：{missing}")
    return list(dict.fromkeys(values))


def rank_questions(vectors: np.ndarray, queries: np.ndarray, questions: list[dict], chunks: list) -> list[dict]:
    if vectors.shape[0] != len(chunks) or queries.shape[0] != len(questions):
        raise ValueError("向量、问题和 chunk 数量不一致")
    ids = [chunk.chunk_id for chunk in chunks]
    indices = {chunk_id: index for index, chunk_id in enumerate(ids)}
    if len(indices) != len(ids):
        raise ValueError("完整候选池存在重复 chunk ID")
    rows = []
    for question, scores in zip(questions, queries @ vectors.T, strict=True):
        gold = gold_ids(question, set(ids))
        gold_positions = [indices[value] for value in gold]
        row = {"id": question["id"], "question": question["question"], "corpus_name": question["corpus"], "gold_chunk_ids": gold}
        for scope in ("corpus", "global"):
            allowed = np.asarray([index for index, chunk in enumerate(chunks) if scope == "global" or chunk.corpus_name == question["corpus"]])
            # 稳定排序使分数相同时的结果可复现。
            order = allowed[np.argsort(-scores[allowed], kind="stable")]
            positions = {int(index): rank for rank, index in enumerate(order, 1)}
            if any(index not in positions for index in gold_positions):
                raise ValueError(f"问题 {question['id']} 的 gold 不属于声明的语料 {question['corpus']}")
            row[scope] = {
                "candidate_count": len(order),
                "gold_rank": min(positions[index] for index in gold_positions),
                "gold_ranks": {ids[index]: positions[index] for index in gold_positions},
                "gold_scores": {ids[index]: float(scores[index]) for index in gold_positions},
                "ranked_ids": [ids[index] for index in order],
                "top10": [
                    {"chunk_id": ids[index], "score": float(scores[index]), "corpus": chunks[index].corpus_name,
                     "chapter_id": chunks[index].chapter_id, "chapter": chunks[index].chapter_title,
                     "preview": chunks[index].text[:160]}
                    for index in order[:10]
                ],
            }
        rows.append(row)
    return rows


def metrics(rows: list[dict], scope: str) -> dict:
    ranks = [row[scope]["gold_rank"] for row in rows]
    if not ranks:
        raise ValueError("不能评测空题集")
    return {
        "question_count": len(ranks),
        **{f"H@{k}": sum(rank <= k for rank in ranks) / len(ranks) for k in (1, 3, 10, 56)},
        "MRR@10": sum(1 / rank if rank <= 10 else 0 for rank in ranks) / len(ranks),
        "median_gold_rank": float(np.median(ranks)),
    }


def distribution(values: np.ndarray) -> dict:
    if not values.size:
        return {"count": 0}
    return {"count": int(values.size), "mean": float(values.mean()), "std": float(values.std()),
            **{f"p{percent}": float(np.percentile(values, percent)) for percent in (10, 50, 90)}}


def geometry(vectors: np.ndarray, chunks: list, independent_mean: np.ndarray | None = None) -> dict:
    similarities = vectors @ vectors.T
    left, right = np.triu_indices(len(chunks), k=1)
    same_chapter = np.asarray([chunks[a].chapter_id == chunks[b].chapter_id for a, b in zip(left, right, strict=True)], dtype=bool)
    result = {"off_diagonal": distribution(similarities[left, right]),
              "same_chapter": distribution(similarities[left[same_chapter], right[same_chapter]]),
              "norms": distribution(np.linalg.norm(vectors, axis=1))}
    if independent_mean is not None:
        result["cosine_to_independent_mean"] = distribution(np.sum(vectors * independent_mean, axis=1))
    return result


def independent_embeddings(model, texts: list[str], label: str, batch_size: int = 4) -> dict[str, np.ndarray]:
    """一次 forward 同时得到 CLS 与排除 special/padding 的 mean 表示。"""
    model._ensure_loaded()
    tokenizer, encoder, torch = model._tokenizer, model._encoder, model._torch
    tokenized = tokenizer(texts, add_special_tokens=True, truncation=False, return_special_tokens_mask=True)
    limits = [value for value in (tokenizer.model_max_length, encoder.config.max_position_embeddings)
              if isinstance(value, int) and value < 1_000_000]
    limit = min(limits) if limits else None
    lengths = [len(ids) for ids in tokenized["input_ids"]]
    if limit and any(length > limit for length in lengths):
        raise ValueError(f"{label} 存在超出模型上限 {limit} 的独立文本；禁止静默截断")
    cls_parts, mean_parts = [], []
    started = time.perf_counter()
    for start in range(0, len(texts), batch_size):
        stop = min(start + batch_size, len(texts))
        # 按长度排序会改变 chunk 顺序；此处保留原顺序并明确使用右侧 padding。
        if tokenizer.padding_side != "right":
            raise ValueError("诊断脚本要求 right padding，以保证 CLS 位于第一个位置")
        examples = [{name: value[index] for name, value in tokenized.items()} for index in range(start, stop)]
        inputs = tokenizer.pad(examples, padding=True, return_tensors="pt")
        special = inputs.pop("special_tokens_mask").bool()
        keep = inputs["attention_mask"].bool() & ~special
        if not bool(keep.any(dim=1).all()):
            raise ValueError(f"{label} 存在空文本，无法 mean pooling")
        inputs = {name: value.to(model.device) for name, value in inputs.items()}
        keep = keep.to(model.device)
        with torch.inference_mode():
            hidden = encoder(**inputs).last_hidden_state.float()
            cls = hidden[:, 0]
            mean = (hidden * keep.unsqueeze(-1)).sum(dim=1) / keep.sum(dim=1, keepdim=True)
            cls = torch.nn.functional.normalize(cls, p=2, dim=1)
            mean = torch.nn.functional.normalize(mean, p=2, dim=1)
        cls_parts.append(cls.cpu().numpy())
        mean_parts.append(mean.cpu().numpy())
        print(f"{label} {stop}/{len(texts)}；本批最大 {max(lengths[start:stop])} tokens；累计 {time.perf_counter() - started:.1f}s", flush=True)
    return {"cls": np.concatenate(cls_parts), "mean": np.concatenate(mean_parts),
            "elapsed_seconds": np.asarray(time.perf_counter() - started)}


def contextual_embeddings(model, chapters: list, chunks: list, label: str) -> dict[str, np.ndarray]:
    original = model._encode_window
    count = 0
    total_tokens = 0
    started = time.perf_counter()

    def progress(_self, ids):
        nonlocal count, total_tokens
        count += 1
        print(f"{label} 窗口 {count} 开始：{len(ids)} tokens", flush=True)
        window_start = time.perf_counter()
        hidden = original(ids)
        total_tokens += len(ids)
        print(f"{label} 窗口 {count} 完成：{time.perf_counter() - window_start:.1f}s；累计 {total_tokens} tokens / {time.perf_counter() - started:.1f}s", flush=True)
        return hidden

    model._encode_window = MethodType(progress, model)
    try:
        vectors = np.asarray(model.embed_chunks(chapters, chunks), dtype=np.float32)
    finally:
        model._encode_window = original
    return {"vectors": vectors, "elapsed_seconds": np.asarray(time.perf_counter() - started),
            "window_count": np.asarray(count), "encoded_token_count": np.asarray(total_tokens)}


def validate_pooling(model, chunks: list, independent: dict[str, np.ndarray]) -> dict:
    from preprocessing.schema import ChapterArtifact, ChunkArtifact

    direct = np.asarray(model.embed_documents([chunk.text for chunk in chunks[:2]]), dtype=np.float32)
    batch_error = float(np.max(np.abs(direct - independent["mean"][:2])))
    if batch_error >= 1e-5:
        raise ValueError(f"批量 mean 与正式 embed_documents 不一致：maxdiff={batch_error}")
    text = "波罗莫身中多箭，临终前向阿拉贡坦白了自己试图夺取魔戒。"
    common = {"doc_id": "probe", "source_path": "probe", "doc_name": "probe", "corpus_name": "probe",
              "chapter_id": "probe", "chapter_index": 0, "char_start": 0, "char_end": len(text), "text": text, "summary": ""}
    chapter = ChapterArtifact(**common, title="单 chunk 池化探针")
    chunk = ChunkArtifact(**common, chunk_id="probe", chapter_title=chapter.title, chunk_index=0)
    late = np.asarray(model.embed_chunks([chapter], [chunk])[0], dtype=np.float32)
    mean = np.asarray(model.embed_query(text), dtype=np.float32)
    single_error = float(np.max(np.abs(late - mean)))
    if single_error >= 1e-5:
        raise ValueError(f"单 chunk late 与独立 mean 不一致：maxdiff={single_error}")
    return {"batch_mean_vs_formal_max_abs_error": batch_error,
            "single_chunk_late_vs_mean_max_abs_error": single_error,
            "single_chunk_cosine": float(late @ mean), "probe_text": text}


def render_summary(report: dict) -> str:
    lines = ["# BGE-M3 late chunking 离线扩展评测", "",
             f"题目：{report['question_count']}；完整候选：{report['candidate_count']}；语料：{'、'.join(report['corpora'])}。",
             "", "主指标使用每题所属语料的完整候选池；global 指标使用合并候选池。原问题直接编码，无 API、LLM、融合检索或重排。",
             "旧题集以指定 gold chunk ID 判定命中，不代表所有能回答问题的相邻段落均已被标注。", "",
             "| 方法 | 候选池 | H@1 | H@3 | H@10 | H@56 | MRR@10 |", "|---|---|---:|---:|---:|---:|---:|"]
    for name, method in report["methods"].items():
        for scope in ("corpus", "global"):
            values = method["metrics"][scope]
            lines.append(f"| {name} | {scope} | " + " | ".join(f"{values[key]:.4f}" for key in ("H@1", "H@3", "H@10", "H@56", "MRR@10")) + " |")
    lines.extend(["", "## 向量相似度诊断", "", "| 文档表示 | 非对角余弦均值 | 同章余弦均值 | 与独立 mean 余弦均值 |",
                  "|---|---:|---:|---:|"])
    for name, values in report["geometry"].items():
        paired = values.get("cosine_to_independent_mean", {}).get("mean")
        lines.append(f"| {name} | {values['off_diagonal']['mean']:.4f} | {values['same_chapter'].get('mean', float('nan')):.4f} | {paired if paired is not None else '—'} |")
    lines.extend(["", "池化校验：" + json.dumps(report["validation"], ensure_ascii=False), "",
                  "BGE-M3 官方 dense 表示为 CLS；mean 与 late mean 是本次实验表示。query_cls 消融仍使用 late mean 文档表示，只用于定位查询池化影响。", ""])
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    from env_loader import load_project_env

    load_project_env()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    import torch

    from preprocessing.storage import load_corpus_result, sanitize_corpus_name
    from retrieval.late_chunking import LateChunkingEmbeddings

    torch.set_num_threads(args.threads)
    output = Path(args.out)
    output = (output if output.is_absolute() else ROOT / output).resolve()
    artifact_root = (ROOT / "artifacts" / "late_chunking_expanded").resolve()
    if output != artifact_root and artifact_root not in output.parents:
        raise ValueError(f"所有诊断结果必须位于专属目录：{artifact_root}")
    output.mkdir(parents=True, exist_ok=True)
    cache_dir = output / "cache"
    cache_dir.mkdir(exist_ok=True)
    model_name = "BAAI/bge-m3"
    model_cache = ROOT / "cache" / "hf" / "hub"
    revision = (model_cache / "models--BAAI--bge-m3" / "refs" / "main").read_text(encoding="utf-8").strip()
    corpora, all_chunks, all_questions, results = [], [], [], []
    for corpus in args.corpora:
        corpus_path = ROOT / "processed" / "corpora" / sanitize_corpus_name(corpus)
        if not corpus_path.is_dir():
            raise FileNotFoundError(corpus_path)
        result = load_corpus_result(corpus, ROOT / "processed")
        if result is None:
            raise FileNotFoundError(corpus_path)
        chunks = [chunk for chunk in result.chunks if not chunk.metadata.get("is_synthetic_role_index")]
        questions_path = ROOT / "eval" / "questions" / f"{corpus}.json"
        questions = json.loads(questions_path.read_text(encoding="utf-8"))["questions"]
        if not chunks or not questions:
            raise ValueError(f"语料 {corpus} 没有正文 chunk 或问题")
        ids = {chunk.chunk_id for chunk in chunks}
        for question in questions:
            gold_ids(question, ids)
            if not question.get("question") or not question.get("id"):
                raise ValueError(f"{questions_path} 包含无效问题")
        questions = [dict(question, corpus=corpus) for question in questions]
        corpora.append(corpus)
        all_chunks.extend(chunks)
        all_questions.extend(questions)
        results.append((corpus, result.chapters, chunks))
        print(f"载入 {corpus}：{len(result.chapters)} 章节、{len(chunks)} 正文 chunk、{len(questions)} 问题", flush=True)
    if len({question["id"] for question in all_questions}) != len(all_questions):
        raise ValueError("问题 ID 重复，无法可靠关联评测结果")
    model = LateChunkingEmbeddings(model_name, window_tokens=max(args.windows), overlap_tokens=args.overlap, cache_dir=model_cache)
    print("加载已有本地 BGE-M3 权重（禁止网络下载）", flush=True)
    model._ensure_loaded()
    encoder_source_sha256 = hashlib.sha256((ROOT / "retrieval" / "late_chunking.py").read_bytes()).hexdigest()
    identity = {"version": CACHE_VERSION, "model": model_name, "revision": revision,
                "encoder_source_sha256": encoder_source_sha256}
    source = [{"chunk_id": chunk.chunk_id, "chapter_id": chunk.chapter_id, "text": chunk.text} for chunk in all_chunks]
    baseline_key = fingerprint({**identity, "chunks": source})
    baseline_path = cache_dir / f"independent_{baseline_key[:20]}.npz"
    independent = load_cache(baseline_path, baseline_key)
    if independent is None:
        independent = independent_embeddings(model, [chunk.text for chunk in all_chunks], "独立文档")
        save_cache(baseline_path, baseline_key, independent)
    else:
        print(f"命中独立文档缓存：{baseline_path.name}", flush=True)
    query_key = fingerprint({**identity, "questions": [question["question"] for question in all_questions]})
    query_path = cache_dir / f"queries_{query_key[:20]}.npz"
    queries = load_cache(query_path, query_key)
    if queries is None:
        queries = independent_embeddings(model, [question["question"] for question in all_questions], "原始问题", batch_size=8)
        save_cache(query_path, query_key, queries)
    else:
        print(f"命中原始问题缓存：{query_path.name}", flush=True)
    validation = validate_pooling(model, all_chunks, independent)
    report = {"model": model_name, "model_revision": revision, "encoder_source_sha256": encoder_source_sha256,
              "corpora": corpora, "candidate_count": len(all_chunks),
              "candidate_ids": [chunk.chunk_id for chunk in all_chunks],
              "question_count": len(all_questions), "windows": args.windows, "overlap": args.overlap,
              "threads": args.threads, "validation": validation, "methods": {}, "geometry": {},
              "scope": "仅本地 dense 对照；corpus 为主指标，global 为合并候选池压力测试；无重分块、LLM、API 或重排",
              "timings": {"independent_documents_seconds": float(independent["elapsed_seconds"]),
                          "queries_seconds": float(queries["elapsed_seconds"])},
              "embedding_caches": {"independent": str(baseline_path), "queries": str(query_path), "late": {}}}

    def record(name: str, vectors: np.ndarray, query_vectors: np.ndarray) -> None:
        rows = rank_questions(vectors, query_vectors, all_questions, all_chunks)
        report["methods"][name] = {"metrics": {scope: metrics(rows, scope) for scope in ("corpus", "global")}, "questions": rows}
        print(f"{name} corpus：{json.dumps(report['methods'][name]['metrics']['corpus'], ensure_ascii=False)}", flush=True)

    for pooling in ("cls", "mean"):
        name = f"independent_{pooling}"
        record(name, independent[pooling], queries[pooling])
        report["geometry"][name] = geometry(independent[pooling], all_chunks)
    record("independent_cls_query_mean", independent["cls"], queries["mean"])
    record("independent_mean_query_cls", independent["mean"], queries["cls"])
    save_json(output / "summary.json", report)
    for window in args.windows:
        model = LateChunkingEmbeddings(model_name, window_tokens=window, overlap_tokens=args.overlap, cache_dir=model_cache)
        parts = []
        for corpus, chapters, chunks in results:
            key = fingerprint({**identity, "window": window, "overlap": args.overlap,
                               "chapters": [{"chapter_id": chapter.chapter_id, "text": chapter.text, "char_start": chapter.char_start, "char_end": chapter.char_end} for chapter in chapters],
                               "chunks": [{"chunk_id": chunk.chunk_id, "text": chunk.text, "char_start": chunk.char_start, "char_end": chunk.char_end, "chunk_index": chunk.chunk_index} for chunk in chunks]})
            path = cache_dir / f"late_{sanitize_corpus_name(corpus)}_{window}_{key[:20]}.npz"
            cached = load_cache(path, key)
            if cached is None:
                cached = contextual_embeddings(model, chapters, chunks, f"{corpus} late {window}")
                save_cache(path, key, cached)
            else:
                print(f"命中 late 缓存：{path.name}", flush=True)
            parts.append(cached["vectors"])
            report["embedding_caches"]["late"][f"{window}_{corpus}"] = str(path)
            report["timings"][f"late_{window}_{corpus}"] = {name: float(cached[name]) for name in ("elapsed_seconds", "window_count", "encoded_token_count")}
        vectors = np.concatenate(parts)
        name = f"late_mean_{window}"
        record(name, vectors, queries["mean"])
        record(f"{name}_query_cls", vectors, queries["cls"])
        report["geometry"][name] = geometry(vectors, all_chunks, independent["mean"])
        # 每个窗口完成就落盘，后续阶段中断仍保留已完成的结果。
        save_json(output / "summary.json", report)
    report["timings"]["this_run_seconds"] = time.perf_counter() - started
    save_json(output / "summary.json", report)
    for corpus in corpora:
        selected = [chunk for chunk in all_chunks if chunk.corpus_name == corpus]
        payload = {"corpus": corpus, "candidate_count": len(selected), "global_candidate_count": len(all_chunks), "methods": {}}
        for name, method in report["methods"].items():
            rows = [row for row in method["questions"] if row["corpus_name"] == corpus]
            payload["methods"][name] = {"metrics": {scope: metrics(rows, scope) for scope in ("corpus", "global")}, "questions": rows}
        save_json(output / f"{sanitize_corpus_name(corpus)}.json", payload)
    (output / "summary.md").write_text(render_summary(report), encoding="utf-8")
    print(f"评测完成：{output / 'summary.md'}；本次耗时 {report['timings']['this_run_seconds']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
