"""检索优化的受控实验：阶段诊断、富化消融、分块大小和小规模 late chunking。

全部产物写到独立实验目录，原始题目和生产库不变。使用现有题集调优，
结果不代表留出集泛化；检索指标也不能替代最终回答准确率。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import statistics
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval" / "runners"))

from sweep_retrieval import evaluate_config, gold_ids_of

from scripts.build_corpus_db import load_env

CORPORA = ["哈利波特", "魔戒", "败犬女主太多啦!", "美国众神", "冰与火之歌"]
OUT = ROOT / "eval" / "experiments" / "retrieval_optimization"
CACHE = ROOT / "cache" / "retrieval_optimization"
PARAMS = {
    "fetch_k": 40, "keyword_fetch_k": 8, "max_keywords": 6,
    "dense_weight": 0.55, "lexical_weight": 0.20, "metadata_weight": 0.15,
    "summary_weight": 0.10, "relation_weight": 0.12, "position_weight": 0.0,
    "min_hybrid_score": 0.08, "max_distance": None,
    "exact_keyword_first": False, "expand_neighbors": False,
    "rerank_enabled": True, "rerank_weight": 1.0, "rerank_top_n": 0,
    "rerank_fusion": "blend", "rerank_model": "BAAI/bge-reranker-v2-m3", "rerank_timeout": 60.0,
}


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    # Windows 上查看结果时可能短暂占用文件；完整写入后替换，避免留下半份 JSON。
    for attempt in range(5):
        try:
            pending.replace(path)
            return
        except OSError as exc:
            if exc.errno not in (13, 22) or attempt == 4:
                raise
            time.sleep(0.2)


def corpus_artifacts(corpus: str) -> tuple[list[dict], list[dict]]:
    base = ROOT / "processed" / "corpora" / corpus.rstrip("!")
    return tuple([
        json.loads(line) for line in (base / name).read_text(encoding="utf-8").splitlines() if line
    ] for name in ("chapters.jsonl", "chunks.jsonl"))


def questions(corpus: str) -> list[dict]:
    data = json.loads((ROOT / "eval" / "questions" / f"{corpus}.json").read_text(encoding="utf-8"))
    return [q for q in data["questions"] if gold_ids_of(q)]


def snapshot(source: str, corpus: str) -> dict:
    """只在源库副本上打开 Chroma，缓存正文、元数据和原向量。"""
    import chromadb
    import numpy as np

    from core.config import CHROMA_COLLECTION_NAME
    from retrieval.vectorstore import close_chroma_client

    key = hashlib.sha1(f"{source}:{corpus}".encode()).hexdigest()[:16]
    meta_path = CACHE / f"snapshot_{key}.json"
    vec_path = CACHE / f"snapshot_{key}.npz"
    if meta_path.exists() and vec_path.exists():
        result = json.loads(meta_path.read_text(encoding="utf-8"))
        result["embeddings"] = np.load(vec_path)["vectors"]
        return result
    # 正式库即使只读 get 也可能写 SQLite，因此先复制整个持久化目录。
    copied = CACHE / "source_copies" / source
    if not copied.exists():
        shutil.copytree(ROOT / source, copied)
    client = chromadb.PersistentClient(path=str(copied))
    try:
        col = client.get_collection(CHROMA_COLLECTION_NAME)
        data = col.get(where={"corpus_name": corpus}, include=["documents", "metadatas", "embeddings"])
        if not data["ids"]:
            raise ValueError(f"{source} 中没有 {corpus}")
        vectors = np.asarray(data.pop("embeddings"), dtype="float32")
        data["source"] = source
        data["corpus"] = corpus
        data["source_sqlite_sha256"] = hashlib.sha256((copied / "chroma.sqlite3").read_bytes()).hexdigest()
        write_json(meta_path, data)
        np.savez_compressed(vec_path, vectors=vectors)
        data["embeddings"] = vectors
        return data
    finally:
        close_chroma_client(client)


def make_db(payload: dict, documents: list[str] | None = None):
    """实验集合在内存中，保持与生产一致的余弦 HNSW 配置。"""
    import chromadb
    from langchain_chroma import Chroma

    from retrieval.embedding import get_embedding_model

    client = chromadb.EphemeralClient()
    signature = hashlib.sha1((payload["source"] + payload["corpus"] + str(id(payload))).encode()).hexdigest()[:16]
    name = f"experiment-{signature}"
    col = client.create_collection(name, configuration={"hnsw": {"space": "cosine"}})
    texts = documents if documents is not None else payload["documents"]
    for start in range(0, len(texts), 128):
        stop = start + 128
        col.add(ids=payload["ids"][start:stop], documents=texts[start:stop],
                metadatas=payload["metadatas"][start:stop], embeddings=payload["embeddings"][start:stop])
    return Chroma(client=client, collection_name=name, embedding_function=get_embedding_model())


def evaluate(db, corpus: str, name: str, *, overrides=None, qs=None, details=None) -> dict:
    from retrieval.query import analyze_query

    params = PARAMS | (overrides or {})
    qs = questions(corpus) if qs is None else qs
    plans = {q["id"]: analyze_query(q["question"], corpus_names=[corpus], use_llm_enrichment=False) for q in qs}
    metrics = evaluate_config(db, corpus, qs, params, top_k=10, k_list=[1, 3, 5, 10], query_plans=plans)
    valid = not metrics.get("errors") and not any(
        metrics["rerank_stats"].get(key, 0) for key in ("failed_batches", "missing_scores")
    )
    print(f"{corpus} {name}: MRR={metrics['mrr']:.4f} R3={metrics['r3']:.1f} "
          f"R10={metrics['r10']:.1f} valid={valid}", flush=True)
    return {"corpus": corpus, "name": name, "params": params, "metrics": metrics,
            "valid": valid, "details": details or {}}


def query_cache() -> None:
    """跨实验复用查询向量，缓存键含模型和输入文本。"""
    from retrieval import ranking
    from retrieval.config import embedding_model

    original = ranking.embed_query_once
    directory = CACHE / "queries"
    directory.mkdir(parents=True, exist_ok=True)

    def cached(db, text):
        digest = hashlib.sha256((embedding_model() + "\0" + text).encode()).hexdigest()
        path = directory / f"{digest}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        vector = original(db, text)
        write_json(path, vector)
        return vector

    ranking.embed_query_once = cached


def run_ranking() -> None:
    from retrieval.vectorstore import close_vector_db

    rows = []
    for corpus in CORPORA:
        data = snapshot("chroma_db", corpus)
        db = make_db(data)
        try:
            for enabled, priority, threshold, rerank_top_n in [
                (False, True, 0.08, 0), (False, False, 0.08, 0),
                (True, True, 0.08, 0), (True, False, 0.08, 0), (True, False, 0.0, 0),
                (True, False, 0.0, 80), (True, False, 0.0, 120), (True, False, 0.0, 200),
            ]:
                name = f"rerank={enabled},priority={priority},threshold={threshold}"
                if rerank_top_n:
                    name += f",top_n={rerank_top_n}"
                rows.append(evaluate(db, corpus, name, overrides={
                    "rerank_enabled": enabled, "rerank_weight": float(enabled),
                    "exact_keyword_first": priority, "min_hybrid_score": threshold, "rerank_top_n": rerank_top_n,
                }, details={"source": data["source"], "chunks": len(data["ids"])}))
                write_json(OUT / "ranking.json", rows)
        finally:
            close_vector_db(db)


@contextmanager
def ablation_inputs(raw_by_id: dict[str, str], rich_by_text: dict[str, str], rich_rerank: bool):
    """固定粗排和去重正文，只改变指定的召回表示与重排输入。"""
    from retrieval import ranking

    original_rank = ranking._rank_candidates
    original_rerank = ranking.rerank_documents

    def raw_candidates(docs_and_scores, **kwargs):
        items = list(docs_and_scores)
        for doc, _ in items:
            doc.page_content = raw_by_id[str(doc.metadata["chunk_id"])]
        return original_rank(items, **kwargs)

    def rerank(query, texts, **kwargs):
        return original_rerank(query, [rich_by_text.get(text, text) for text in texts] if rich_rerank else texts, **kwargs)

    ranking._rank_candidates = raw_candidates
    ranking.rerank_documents = rerank
    try:
        yield
    finally:
        ranking._rank_candidates = original_rank
        ranking.rerank_documents = original_rerank


def run_ablation() -> None:
    from build_contextual_db import build_header

    from retrieval.vectorstore import close_vector_db

    existing_path = OUT / "ablation.json"
    if existing_path.exists():
        previous = json.loads(existing_path.read_text(encoding="utf-8"))
        if previous and not previous[0]["details"].get("header_version"):
            shutil.copy2(existing_path, OUT / "ablation_legacy.json")
    rows = []
    for corpus in CORPORA:
        plain = snapshot("chroma_db", corpus)
        raw = dict(zip(plain["ids"], plain["documents"], strict=False))
        enriched = {}
        for chunk_id, meta, text in zip(plain["ids"], plain["metadatas"], plain["documents"], strict=False):
            header = build_header(meta, {"summary", "persons", "relations"}, 150)
            enriched[chunk_id] = f"{header}\n{text}" if header else text
        encoded = [enriched[chunk_id] for chunk_id in plain["ids"]]
        ctx = plain | {"source": "corrected_context", "documents": encoded,
                       "embeddings": cached_vectors(encoded, f"{corpus}/修复后的富化头")}
        rich_text = {raw[chunk_id]: text for chunk_id, text in enriched.items()}
        # 2×2×2：向量、关键词过滤文本、重排输入三个变量独立切换。
        for vector_rich in (False, True):
            source = ctx if vector_rich else plain
            for keyword_rich in (False, True):
                docs = [enriched[chunk_id] if keyword_rich else raw[chunk_id] for chunk_id in source["ids"]]
                db = make_db(source, docs)
                try:
                    for rerank_rich in (False, True):
                        name = f"vector={int(vector_rich)},keyword={int(keyword_rich)},rerank={int(rerank_rich)}"
                        with ablation_inputs(raw, rich_text, rerank_rich):
                            rows.append(evaluate(db, corpus, name, overrides={"min_hybrid_score": 0.0},
                                                 details={"chunks": len(source["ids"]), "final_text": "原文",
                                                          "header_version": "完整实体名/结构化关系恢复",
                                                          "vector_text": "与关键词和重排富化文本一致"}))
                        write_json(OUT / "ablation.json", rows)
                finally:
                    close_vector_db(db)


def normalize_offsets(text: str) -> tuple[str, list[int]]:
    """证据定位去掉空白和标点，同时保留回原文字符坐标的映射。"""
    from retrieval.utils import normalize_for_lexical

    chars, positions = [], []
    for index, char in enumerate(text):
        cleaned = normalize_for_lexical(char)
        if cleaned:
            chars.append(cleaned)
            positions.append(index)
    return "".join(chars), positions


def evidence_spans(qs: list[dict], source: dict, chapters: list[dict]) -> tuple[dict, dict]:
    """以原始 gold 所属章定位证据；失败时明确标注回退到原 gold 块。"""
    by_id = dict(zip(source["ids"], source["metadatas"], strict=False))
    source_text = dict(zip(source["ids"], source["documents"], strict=False))
    chapter_by_id = {c["chapter_id"]: c for c in chapters}
    normalized = {c["chapter_id"]: normalize_offsets(c["text"]) for c in chapters}
    spans, methods = {}, {}
    for q in qs:
        found = []
        for chunk_id in gold_ids_of(q):
            meta = by_id.get(chunk_id, {})
            chapter_id = meta.get("chapter_id")
            chapter = chapter_by_id.get(chapter_id)
            if chapter is None:
                raise ValueError(f"{q['id']}: gold 块 {chunk_id} 所属章节缺失")
            text, offsets = normalized[chapter_id]
            needle, _ = normalize_offsets(str(q.get("gold_evidence") or ""))
            start = text.find(needle) if needle else -1
            method = "gold_evidence"
            if start < 0:
                needle, _ = normalize_offsets(source_text[chunk_id])
                start = text.find(needle) if needle else -1
                method = "source_chunk_fallback"
            if start >= 0:
                found.append((chapter["doc_id"], chapter["char_start"] + offsets[start],
                              chapter["char_start"] + offsets[start + len(needle) - 1] + 1))
                if methods.get(q["id"]) != "source_chunk_fallback":
                    methods[q["id"]] = method
            else:
                raise ValueError(f"{q['id']}: gold 块 {chunk_id} 无法定位原文证据")
        if not found:
            raise ValueError(f"{q['id']}: 无法定位原文证据，不允许静默跳过")
        spans[q["id"]] = sorted(set(found))
    return spans, methods


def rechunk(chapters: list[dict], size: int, overlap: int = 120) -> dict:
    """复用项目的句子分块算法，各大小固定 overlap；字符坐标映射回原文。"""
    from knowledge_base.service import _sanitize_metadata_for_chroma
    from preprocessing import pipeline

    payload = {"ids": [], "documents": [], "metadatas": [], "source": f"rechunk-{size}"}
    old_size, old_overlap = pipeline.CHUNK_SIZE, pipeline.CHUNK_OVERLAP
    pipeline.CHUNK_SIZE, pipeline.CHUNK_OVERLAP = size, overlap
    try:
        for chapter in chapters:
            raw = chapter["text"]
            positions = [i for i, char in enumerate(raw) if not char.isspace()]
            text = "".join(raw[i] for i in positions)
            cursor = 0
            group = []
            for index, chunk in enumerate(pipeline._split_text(text)):
                start = text.find(chunk, cursor)
                if start < 0:
                    raise ValueError(f"{chapter['chapter_id']}: 分块坐标定位失败")
                end = start + len(chunk)
                # 短标题可能被完整带入下一块，两个连续块允许共享起点。
                cursor = max(start, end - overlap)
                chunk_id = "chunk_" + hashlib.sha1(f"{chapter['chapter_id']}:{size}:{start}:{end}".encode()).hexdigest()[:24]
                base = dict(chapter.get("metadata") or {})
                meta = base | {
                    "chunk_id": chunk_id, "doc_id": chapter["doc_id"], "chapter_id": chapter["chapter_id"],
                    "corpus_name": chapter["corpus_name"], "chapter": chapter["title"],
                    "chapter_index": chapter["chapter_index"], "chunk_index": index,
                    "source": chapter["source_path"], "doc_name": chapter["doc_name"],
                    "char_start": chapter["char_start"] + positions[start],
                    "char_end": chapter["char_start"] + positions[end - 1] + 1,
                    "chapter_summary": chapter["summary"], "keywords": pipeline._extract_keywords(chunk, limit=8),
                    "chapter_persons": base.get("persons", []), "chapter_keywords": chapter.get("keywords", []),
                    "persons": [p for p in base.get("persons", []) if p in chunk],
                    "locations": [p for p in base.get("locations", []) if p in chunk],
                    "compact_start": start, "compact_end": end,
                }
                payload["ids"].append(chunk_id)
                payload["documents"].append(chunk)
                payload["metadatas"].append(_sanitize_metadata_for_chroma(meta))
                group.append(len(payload["ids"]) - 1)
            for local_index, item in enumerate(group):
                meta = payload["metadatas"][item]
                meta["prev_chunk_id"] = payload["ids"][group[local_index - 1]] if local_index else ""
                meta["next_chunk_id"] = payload["ids"][group[local_index + 1]] if local_index + 1 < len(group) else ""
    finally:
        pipeline.CHUNK_SIZE, pipeline.CHUNK_OVERLAP = old_size, old_overlap
    return payload


def remap_questions(qs: list[dict], spans: dict, payload: dict) -> list[dict]:
    """所有大小共享同一原文证据，gold 为与证据有交集的块。"""
    result = []
    for q in qs:
        ids = [chunk_id for chunk_id, meta in zip(payload["ids"], payload["metadatas"], strict=False)
               if any(meta["doc_id"] == doc_id and min(meta["char_end"], end) > max(meta["char_start"], start)
                      for doc_id, start, end in spans[q["id"]])]
        if not ids:
            raise ValueError(f"{q['id']}: 新分块没有覆盖证据")
        result.append(q | {"gold_chunk_id": ids[0], "gold_chunk_ids": ids})
    return result


def evidence_coverage(spans: list, metadata: dict[str, dict], ids: list[str]) -> float:
    """计算证据区间并集覆盖率，重叠块不会重复累计。"""
    total, covered = 0, 0
    for doc_id, start, end in spans:
        total += end - start
        pieces = sorted((max(start, metadata[i]["char_start"]), min(end, metadata[i]["char_end"]))
                        for i in set(ids) if i in metadata and metadata[i]["doc_id"] == doc_id
                        and min(end, metadata[i]["char_end"]) > max(start, metadata[i]["char_start"]))
        cursor = start
        for lo, hi in pieces:
            covered += max(0, hi - max(cursor, lo))
            cursor = max(cursor, hi)
    return covered / total if total else 0.0


def add_evidence_metrics(row: dict, spans: dict, payload: dict) -> None:
    metadata = dict(zip(payload["ids"], payload["metadatas"], strict=False))
    full = {1: 0, 3: 0, 5: 0, 10: 0}
    reciprocal = 0.0
    for qid, evidence in spans.items():
        ids = row["metrics"]["stages"].get(qid, {}).get("final_output", {}).get("chunk_ids", [])
        coverages = [evidence_coverage(evidence, metadata, ids[:k]) for k in range(1, 11)]
        first = next((k for k, coverage in enumerate(coverages, 1) if coverage >= 0.999999), 0)
        reciprocal += 1 / first if first else 0
        for k in full:
            full[k] += coverages[k - 1] >= 0.999999
    row["metrics"]["evidence_mrr"] = reciprocal / len(spans)
    row["metrics"]["evidence_full_recall"] = {str(k): v / len(spans) * 100 for k, v in full.items()}


def cached_vectors(texts: list[str], label: str):
    import numpy as np

    from retrieval.config import embedding_model
    from retrieval.embedding import get_embedding_model

    digest = hashlib.sha256((embedding_model() + "\0" + "\0".join(texts)).encode()).hexdigest()
    path = CACHE / "embeddings" / f"{digest}.npz"
    if path.exists():
        return np.load(path)["vectors"]
    print(f"编码 {label}: {len(texts)} 块", flush=True)
    vectors = np.asarray(get_embedding_model().embed_documents(texts), dtype="float32")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, vectors=vectors)
    return vectors


def context_candidates(payload: dict, chapter_ids: list[str], descriptions, query_vector) -> list:
    """章节索引只追加候选，不删除原召回；每章取正文向量最近的四块。"""
    import numpy as np
    from langchain_core.documents import Document

    q = np.asarray(query_vector, dtype="float32")
    q = q / np.linalg.norm(q)
    descriptions = np.asarray(descriptions)
    descriptions = descriptions / np.maximum(np.linalg.norm(descriptions, axis=1, keepdims=True), 1e-12)
    chosen = [chapter_ids[i] for i in np.argsort(-(descriptions @ q))[:4]]
    vectors = np.asarray(payload["embeddings"])
    vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    scores = vectors @ q
    selected = []
    for chapter_id in chosen:
        members = [i for i, meta in enumerate(payload["metadatas"]) if meta.get("chapter_id") == chapter_id]
        selected.extend(sorted(members, key=lambda i: -scores[i])[:4])
    return [(Document(page_content=payload["documents"][i],
                      metadata=dict(payload["metadatas"][i]) | {"retrieval_sources": ["context_index"]},
                      id=payload["ids"][i]), float(1 - scores[i])) for i in selected]


def run_context() -> None:
    from retrieval import ranking
    from retrieval.metadata import restore_runtime_metadata
    from retrieval.vectorstore import close_vector_db

    rows = []
    for corpus in CORPORA:
        source = snapshot("chroma_db", corpus)
        chapters, _ = corpus_artifacts(corpus)
        existing = {meta.get("chapter_id") for meta in source["metadatas"]}
        chapters = [c for c in chapters if c["chapter_id"] in existing]
        texts = [f"《{corpus}》{c.get('metadata', {}).get('volume_label') or ''}，{c['title']}。"
                 f"{c['summary']} 人物：{'、'.join(c.get('metadata', {}).get('persons', []))}" for c in chapters]
        vectors = cached_vectors(texts, f"{corpus}/章节独立索引")
        chapter_ids = [c["chapter_id"] for c in chapters]
        db = make_db(source)
        original = ranking.similarity_search_with_score_by_embedding

        def indexed_search(vector_db, embedding, *, k, filter=None, where_document=None):
            base = original(vector_db, embedding, k=k, filter=filter, where_document=where_document)
            if where_document is None and k == 40 and filter == {"corpus_name": corpus}:
                return base + context_candidates(source, chapter_ids, vectors, embedding)
            return base

        # 定位头只来自可靠的书名/卷号/章名，原文仍是事实依据。
        locator = {}
        for text, meta in zip(source["documents"], source["metadatas"], strict=False):
            meta = restore_runtime_metadata(meta)
            locator[text] = f"本段来自《{corpus}》{meta.get('volume_label') or ''}，{meta.get('chapter') or ''}。\n{text}"
        try:
            for use_index, use_locator, fetch_k in (
                (False, False, 40), (False, False, 56), (False, True, 40),
                (True, False, 40), (True, True, 40),
            ):
                ranking.similarity_search_with_score_by_embedding = indexed_search if use_index else original
                name = f"chapter_index={int(use_index)},locator_rerank={int(use_locator)}"
                if fetch_k != 40:
                    name += f",fetch_k={fetch_k}"
                with ablation_inputs(dict(zip(source["ids"], source["documents"], strict=False)), locator, use_locator):
                    row = evaluate(db, corpus, name,
                                   overrides={"min_hybrid_score": 0.0, "rerank_top_n": 120, "fetch_k": fetch_k}, details={
                                       "index_entries": len(chapters), "max_extra_candidates": 16,
                                       "dense_fetch_k": fetch_k, "index_enabled": use_index,
                                       "hard_filter": False, "new_llm_extraction": False,
                                   })
                rows.append(row)
                write_json(OUT / "context.json", rows)
        finally:
            ranking.similarity_search_with_score_by_embedding = original
            close_vector_db(db)


def run_chunks() -> None:
    from retrieval.vectorstore import close_vector_db

    rows = []
    # 先用一部表现好的语料和一部较差的语料做全书大小对照，不据此改全库默认。
    for corpus in ("哈利波特", "败犬女主太多啦!"):
        source = snapshot("chroma_db", corpus)
        chapters, _ = corpus_artifacts(corpus)
        qs = questions(corpus)
        spans, methods = evidence_spans(qs, source, chapters)
        for size in (500, 800, 1200, 1600, 2400):
            payload = rechunk(chapters, size)
            payload["corpus"] = corpus
            payload["embeddings"] = cached_vectors(payload["documents"], f"{corpus}/{size}")
            mapped = remap_questions(qs, spans, payload)
            write_json(OUT / "remapped_questions" / f"{corpus}.{size}.json", {
                "corpus": corpus, "questions": mapped, "evidence_spans": spans, "mapping_methods": methods,
            })
            db = make_db(payload)
            try:
                row = evaluate(db, corpus, f"size={size},overlap=120", qs=mapped,
                               overrides={"min_hybrid_score": 0.0}, details={
                                   "chunk_size": size, "overlap": 120, "chunks": len(payload["ids"]),
                                   "median_chars": statistics.median(map(len, payload["documents"])),
                                   "evidence_mapping": methods, "chunk_llm_enrichment": False,
                               })
                add_evidence_metrics(row, spans, payload)
                rows.append(row)
                write_json(OUT / "chunks.json", rows)
            finally:
                close_vector_db(db)


def dense_metrics(vectors, query_vectors, payload: dict, qs: list[dict], spans: dict) -> dict:
    import numpy as np

    similarity = query_vectors @ vectors.T
    ranks, stage_records = {}, {}
    for q, scores in zip(qs, similarity, strict=False):
        ids = [payload["ids"][i] for i in np.argsort(-scores)[:40]]
        gold = gold_ids_of(q)
        ranks[q["id"]] = next((i for i, chunk_id in enumerate(ids, 1) if chunk_id in gold), 0)
        stage_records[q["id"]] = {"final_output": {"chunk_ids": ids[:10]}}
    metrics = {"n": len(qs), "mrr": statistics.mean(1 / r if r else 0 for r in ranks.values()),
               "ranks": ranks, "stages": stage_records,
               **{f"r{k}": sum(0 < rank <= k for rank in ranks.values()) / len(qs) * 100 for k in (1, 3, 5, 10, 40)}}
    row = {"metrics": metrics}
    add_evidence_metrics(row, spans, payload)
    return metrics


def run_late() -> None:
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    from retrieval.query import analyze_query

    corpus = "哈利波特"
    source = snapshot("chroma_db", corpus)
    chapters, _ = corpus_artifacts(corpus)
    qs = questions(corpus)
    spans, methods = evidence_spans(qs, source, chapters)
    source_meta = dict(zip(source["ids"], source["metadatas"], strict=False))
    counts = {c["chapter_id"]: sum(any(source_meta[g].get("chapter_id") == c["chapter_id"] for g in gold_ids_of(q))
                                     for q in qs) for c in chapters}
    chosen = sorted(chapters, key=lambda c: (-counts[c["chapter_id"]], len(c["text"])))[:3]
    chosen_ids = {c["chapter_id"] for c in chosen}
    qs = [q for q in qs if all(source_meta[g].get("chapter_id") in chosen_ids for g in gold_ids_of(q))]
    spans = {q["id"]: spans[q["id"]] for q in qs}
    payload = rechunk(chosen, 800)
    mapped = remap_questions(qs, spans, payload)
    snapshot_dirs = sorted((ROOT / "cache" / "hf" / "hub" / "models--BAAI--bge-m3" / "snapshots").iterdir())
    weights = next(path for path in snapshot_dirs if (path / "config.json").exists()
                   and (path / "tokenizer.json").exists()
                   and ((path / "model.safetensors").exists() or (path / "pytorch_model.bin").exists()))
    torch.set_num_threads(4)
    print(f"late chunking: {len(mapped)} 题/{len(chosen)} 章/{len(payload['ids'])} 块，CPU，本地权重", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(weights), local_files_only=True)
    model = AutoModel.from_pretrained(str(weights), local_files_only=True).eval()

    def unit(array):
        return array / np.maximum(np.linalg.norm(array, axis=-1, keepdims=True), 1e-12)

    def independent(texts):
        cls, mean = [], []
        for start in range(0, len(texts), 4):
            enc = tokenizer(texts[start:start + 4], padding=True, return_tensors="pt", return_special_tokens_mask=True)
            special = enc.pop("special_tokens_mask")
            with torch.inference_mode():
                hidden = model(**enc).last_hidden_state
            mask = (enc["attention_mask"] * (1 - special)).unsqueeze(-1)
            cls.extend(hidden[:, 0].numpy())
            mean.extend(((hidden * mask).sum(1) / mask.sum(1).clamp(min=1)).numpy())
        return unit(np.asarray(cls)), unit(np.asarray(mean))

    doc_cls, doc_mean = independent(payload["documents"])
    queries = [analyze_query(q["question"], corpus_names=[corpus], use_llm_enrichment=False).retrieval_query for q in mapped]
    query_cls, query_mean = independent(queries)
    late = np.zeros_like(doc_mean)
    windows_count = 0
    for chapter in chosen:
        text = re.sub(r"\s+", "", chapter["text"])
        offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        windows = [(offsets[i][0], offsets[min(i + 4096, len(offsets)) - 1][1])
                   for i in range(0, len(offsets), 3072)]
        members = [i for i, meta in enumerate(payload["metadatas"]) if meta["chapter_id"] == chapter["chapter_id"]]
        assignment = {}
        for i in members:
            meta = payload["metadatas"][i]
            options = [j for j, (lo, hi) in enumerate(windows) if lo <= meta["compact_start"] and hi >= meta["compact_end"]]
            if not options:
                raise ValueError("late 窗口未完整覆盖块")
            assignment[i] = max(options, key=lambda j: min(meta["compact_start"] - windows[j][0],
                                                          windows[j][1] - meta["compact_end"]))
        for j, (lo, hi) in enumerate(windows):
            selected = [i for i in members if assignment[i] == j]
            if not selected:
                continue
            enc = tokenizer(text[lo:hi], return_offsets_mapping=True, return_tensors="pt")
            token_offsets = enc.pop("offset_mapping")[0].numpy()
            with torch.inference_mode():
                hidden = model(**enc).last_hidden_state[0].numpy()
            for i in selected:
                meta = payload["metadatas"][i]
                mask = ((token_offsets[:, 0] < meta["compact_end"] - lo)
                        & (token_offsets[:, 1] > meta["compact_start"] - lo)
                        & (token_offsets[:, 1] > token_offsets[:, 0]))
                late[i] = hidden[mask].mean(0)
            windows_count += 1
            print(f"late 窗口完成: {windows_count}", flush=True)
    if np.any(np.linalg.norm(late, axis=1) == 0):
        raise ValueError("late 存在未覆盖块")
    results = {name: dense_metrics(vectors, queries_matrix, payload, mapped, spans)
               for name, vectors, queries_matrix in [
                   ("independent_cls", doc_cls, query_cls),
                   ("independent_mean", doc_mean, query_mean),
                   ("late_mean", unit(late), query_mean),
               ]}
    # 只保留指标和排名，避免把所有候选列表重复塞进报告。
    for metrics in results.values():
        metrics.pop("stages")
    write_json(OUT / "late.json", {"corpus": corpus, "questions": [q["id"] for q in mapped],
                                  "chapters": [c["title"] for c in chosen], "chunks": len(payload["ids"]),
                                  "window_tokens": 4096, "overlap_tokens": 1024, "windows": windows_count,
                                  "mapping_methods": {q["id"]: methods[q["id"]] for q in mapped},
                                  "scope": "限定三章内的 dense 召回，不能外推全书或全库", "results": results})


def report() -> None:
    lines = ["# 检索优化实验", "", "使用现有题集调优，未划分留出集。检索指标不等于回答准确率。",
             "top-k=10，同时报告 R@3；R@k 表示至少一个标注证据块命中。重排异常或题目异常的行无效。",
             "生产库只被复制，实验在副本/内存集合中执行。延迟包含缓存影响，不作为线上延迟结论。", ""]
    ranking_path = OUT / "ranking.json"
    if ranking_path.exists():
        rows = json.loads(ranking_path.read_text(encoding="utf-8"))
        lines += ["## 排序收益（五部语料等权均值）", "", "|方案|MRR|R@3|R@10|有效行数|",
                  "|---|---:|---:|---:|---:|"]
        for name in dict.fromkeys(row["name"] for row in rows):
            group = [row for row in rows if row["name"] == name]
            lines.append(f"|{name}|{statistics.mean(r['metrics']['mrr'] for r in group):.4f}|"
                         f"{statistics.mean(r['metrics']['r3'] for r in group):.1f}|"
                         f"{statistics.mean(r['metrics']['r10'] for r in group):.1f}|"
                         f"{sum(r['valid'] for r in group)}/{len(group)}|")
        selected = [row for row in rows if row["name"] == "rerank=True,priority=False,threshold=0.0,top_n=120"]
        # 最终采用更大的原文召回预算；只有五部语料的对照完整有效时才用于最终诊断。
        context_path = OUT / "context.json"
        if context_path.exists():
            context_rows = json.loads(context_path.read_text(encoding="utf-8"))
            expanded = [row for row in context_rows if row["name"] == "chapter_index=0,locator_rerank=0,fetch_k=56"]
            if len(expanded) == len(CORPORA) and all(row["valid"] for row in expanded):
                selected = expanded
        misses = []
        for row in selected:
            for q in questions(row["corpus"]):
                stages = row["metrics"]["stages"].get(q["id"], {})
                if not stages.get("final_output", {}).get("gold_present"):
                    missing_stage = next((stage for stage in ("merged_candidates", "pre_rerank", "rerank_input",
                                                               "post_filter", "selected_top_k", "final_output")
                                          if not stages.get(stage, {}).get("gold_present")), "final_output")
                    misses.append({"corpus": row["corpus"], "question": q, "first_missing_stage": missing_stage,
                                   "stage_summary": {name: {key: value for key, value in stage.items() if key != "chunk_ids"}
                                                     for name, stage in stages.items()}})
        write_json(OUT / "misses.json", misses)
        lines += ["", "## 当前未命中题的阶段归因", "", "|语料|题号|题型|首次缺失阶段|问题|",
                  "|---|---|---|---|---|"]
        for miss in misses:
            q = miss["question"]
            lines.append(f"|{miss['corpus']}|{q['id']}|{q['question_type']}|{miss['first_missing_stage']}|{q['question']}|")
        lines.append("")
        lines += ["## 确定排序方案的 gold 阶段统计", "",
                  f"原文 dense fetch_k={selected[0]['params']['fetch_k']}，rerank_top_n=120，关闭关键词优先和粗排阈值。", "",
                  "|阶段|命中题数 / 总题数|", "|---|---:|"]
        for stage in ("merged_candidates", "pre_rerank", "rerank_input", "post_filter", "selected_top_k", "final_output"):
            hit = sum(record.get(stage, {}).get("gold_present", False)
                      for row in selected for record in row["metrics"]["stages"].values())
            lines.append(f"|{stage}|{hit} / {sum(row['metrics']['n'] for row in selected)}|")
        lines.append("")
    for phase in ("ranking", "ablation", "context", "chunks"):
        path = OUT / f"{phase}.json"
        if not path.exists():
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))
        if phase in ("ablation", "context"):
            lines += [f"## {phase} 五部语料等权均值", "", "|方案|MRR|R@3|R@10|合并池召回|有效行数|",
                      "|---|---:|---:|---:|---:|---:|"]
            for name in dict.fromkeys(row["name"] for row in rows):
                group = [row for row in rows if row["name"] == name]
                lines.append(f"|{name}|{statistics.mean(r['metrics']['mrr'] for r in group):.4f}|"
                             f"{statistics.mean(r['metrics']['r3'] for r in group):.1f}|"
                             f"{statistics.mean(r['metrics']['r10'] for r in group):.1f}|"
                             f"{statistics.mean(r['metrics']['stage_recall']['merged_candidates'] for r in group):.1f}|"
                             f"{sum(r['valid'] for r in group)}/{len(group)}|")
            if phase == "ablation":
                lines += ["", "vector / keyword / rerank 分别控制向量表示、关键词过滤文本、重排输入。",
                          "最终输出和粗排特征始终使用原文。已修复持久化实体列表被按单字展开的问题；",
                          "ablation_legacy.json 保留修复前结果，仅用于追溯，不作为正确富化的评估。", ""]
            lines.append("")
        lines += [f"## {phase}", "", "|语料|方案|n|MRR|R@3|R@10|合并池召回|重排输入召回|有效|",
                  "|---|---|---:|---:|---:|---:|---:|---:|---|"]
        for row in rows:
            m = row["metrics"]
            stages = m.get("stage_recall", {})
            lines.append(f"|{row['corpus']}|{row['name']}|{m['n']}|{m['mrr']:.4f}|{m['r3']:.1f}|{m['r10']:.1f}|"
                         f"{stages.get('merged_candidates', 0):.1f}|{stages.get('rerank_input', 0):.1f}|{row['valid']}|")
        if phase == "chunks":
            lines += ["", "完整原文证据覆盖（重叠区间去重，避免大小变化造成 any-hit 口径虚高）：", "",
                      "|语料|大小|块数|完整证据 MRR|完整证据@3|完整证据@10|", "|---|---:|---:|---:|---:|---:|"]
            for row in rows:
                m, d = row["metrics"], row["details"]
                lines.append(f"|{row['corpus']}|{d['chunk_size']}|{d['chunks']}|{m['evidence_mrr']:.4f}|"
                             f"{m['evidence_full_recall']['3']:.1f}|{m['evidence_full_recall']['10']:.1f}|")
        lines.append("")
    late = OUT / "late.json"
    if late.exists():
        lines += ["## late chunking", "", "```json", late.read_text(encoding="utf-8"), "```", ""]
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["ranking", "ablation", "context", "chunks", "late", "report", "all"], default="all")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    load_env(provider="env")
    query_cache()
    phases = ["ranking", "ablation", "context", "chunks", "late"] if args.phase == "all" else [args.phase]
    for phase in phases:
        if phase != "report":
            globals()[f"run_{phase}"]()
        report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
