"""后续受控实验：embedding、语义预处理字段和结构分块。

只使用既有题目；结果属于调优集。正式库仅使用前一轮的缓存副本，
所有新向量和结果写入独立目录，不修改应用配置。
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import re
import statistics
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval" / "runners"))

from evaluate_retrieval_optimization import (
    CORPORA,
    PARAMS,
    add_evidence_metrics,
    cached_vectors,
    corpus_artifacts,
    evidence_coverage,
    evidence_spans,
    make_db,
    questions,
    rechunk,
    remap_questions,
    snapshot,
    write_json,
)
from sweep_retrieval import evaluate_config, gold_ids_of

from scripts.build_corpus_db import load_env

OUT = ROOT / "eval" / "experiments" / "retrieval_followup"
CACHE = ROOT / "cache" / "retrieval_followup"
QWEN = "Qwen/Qwen3-Embedding-8B"
PROFILE = PARAMS | {"fetch_k": 56, "rerank_top_n": 120, "min_hybrid_score": 0.0}
INSTRUCTION = "Given a question about a novel, retrieve passages that contain evidence to answer it."
OFFLINE = False


from storage.vector_repo import ChromaRepository


def unit(vectors):
    import numpy as np

    vectors = np.asarray(vectors, dtype="float32")
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)


def query_text(text: str, model: str) -> str:
    from retrieval.config import BGE_QUERY_PREFIX

    if model.startswith("Qwen/"):
        if BGE_QUERY_PREFIX and text.startswith(BGE_QUERY_PREFIX):
            text = text[len(BGE_QUERY_PREFIX):]
        return f"Instruct: {INSTRUCTION}\nQuery:{text}"
    return text


def api_vectors(texts: list[str], model: str, *, queries: bool = False):
    """缓存实际输入及服务地址；查询按模型要求加指令，正文不加。"""
    import numpy as np

    from retrieval.config import embedding_api_base, embedding_api_key
    from retrieval.embedding import CompatibleOpenAIEmbeddings

    inputs = [query_text(text, model) for text in texts] if queries else texts
    key = hashlib.sha256(json.dumps([embedding_api_base(), model, inputs], ensure_ascii=False).encode()).hexdigest()
    path = CACHE / "vectors" / f"{key}.npz"
    if path.exists():
        return np.load(path)["vectors"]
    if queries and model == "BAAI/bge-m3":
        previous = [ROOT / "cache" / "retrieval_optimization" / "queries" /
                    f"{hashlib.sha256((model + chr(0) + text).encode()).hexdigest()}.json" for text in inputs]
        if all(item.exists() for item in previous):
            return unit([json.loads(item.read_text(encoding="utf-8")) for item in previous])
    if OFFLINE:
        raise RuntimeError("离线实验缺少查询向量缓存，不允许请求远程服务")
    encoder = CompatibleOpenAIEmbeddings(
        model=model, openai_api_base=embedding_api_base(), openai_api_key=embedding_api_key(),
        chunk_size=16, concurrency=4, timeout=90,
    )
    start = time.perf_counter()
    print(f"编码 {model}: {len(inputs)} 条，query={queries}", flush=True)
    vectors = unit(encoder.embed_documents(inputs))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, vectors=vectors)
    write_json(path.with_suffix(".json"), {
        "model": model, "count": len(inputs), "dimensions": vectors.shape[1],
        "seconds": time.perf_counter() - start, "query_instruction": INSTRUCTION if queries and model == QWEN else None,
    })
    return vectors


class FrozenQueries:
    """确保查询与文档使用同一模型及维度，评估时不重复请求接口。"""

    def __init__(self, texts, vectors):
        self.vectors = dict(zip(texts, vectors, strict=False))

    def embed_query(self, text):
        return self.vectors[text].tolist()


def dense_eval(payload: dict, qs: list[dict], query_vectors, *, spans=None) -> dict:
    """精确余弦检索；报告 MRR@10 和候选召回，避免小池 R@k 饱和。"""
    import numpy as np

    vectors = unit(payload["embeddings"])
    scores = unit(query_vectors) @ vectors.T
    ranks, lists = {}, {}
    for question, similarity in zip(qs, scores, strict=False):
        indices = np.lexsort((payload["ids"], -similarity))
        ids = [payload["ids"][i] for i in indices[:120]]
        gold = gold_ids_of(question)
        ranks[question["id"]] = next((i for i, chunk_id in enumerate(ids, 1) if chunk_id in gold), 0)
        lists[question["id"]] = ids
    metrics = {
        "n": len(qs), "candidate_chunks": len(payload["ids"]), "ranks": ranks,
        "mrr10": statistics.mean(1 / r if 0 < r <= 10 else 0 for r in ranks.values()),
        **{f"r{k}": sum(0 < r <= k for r in ranks.values()) / len(qs) * 100 for k in (1, 3, 10, 56, 120)},
        "top_ids": lists,
    }
    if spans is not None:
        row = {"metrics": {"stages": {qid: {"final_output": {"chunk_ids": ids[:10]}} for qid, ids in lists.items()}}}
        add_evidence_metrics(row, spans, payload)
        metrics.update({key: row["metrics"][key] for key in ("evidence_mrr", "evidence_full_recall")})
    return metrics


def exact_search_for(payload: dict, db):
    """过滤仍由 Chroma 执行，仅将近邻排序改成精确余弦并固定同分次序。"""
    import numpy as np
    from langchain_core.documents import Document

    vectors = unit(payload["embeddings"])
    id_to_index = {chunk_id: i for i, chunk_id in enumerate(payload["ids"])}
    matches = {}

    def search(vector_db, embedding, *, k, filter=None, where_document=None):
        if vector_db is not db:
            raise ValueError("精确检索仅允许当前独立实验集合")
        key = json.dumps([filter, where_document], ensure_ascii=False, sort_keys=True)
        if key not in matches:
            ids = ChromaRepository(db).get(where=filter, where_document=where_document, include=[])["ids"]
            matches[key] = np.array([id_to_index[chunk_id] for chunk_id in ids], dtype=int)
        indices = matches[key]
        similarities = vectors[indices] @ unit(embedding)
        order = np.lexsort(([payload["ids"][i] for i in indices], -similarities))[:k]
        return [(Document(page_content=payload["documents"][indices[j]],
                          metadata=dict(payload["metadatas"][indices[j]]), id=payload["ids"][indices[j]]),
                 float(1 - similarities[j])) for j in order]

    return search


def run_row(payload: dict, qs: list[dict], plans: dict, query_vectors, name: str, *, spans=None, details=None):
    from retrieval import ranking
    from retrieval.vectorstore import close_vector_db

    texts = [plans[q["id"]].retrieval_query for q in qs]
    db = make_db(payload)
    ChromaRepository(db).embedding_function = FrozenQueries(texts, query_vectors)
    original_search = ranking.similarity_search_with_score_by_embedding
    ranking.similarity_search_with_score_by_embedding = exact_search_for(payload, db)
    try:
        metrics = evaluate_config(db, payload["corpus"], qs, PROFILE, top_k=10,
                                  k_list=[1, 3, 5, 10], query_plans=plans, quiet=True)
        row = {"corpus": payload["corpus"], "name": name, "params": PROFILE,
               "metrics": metrics, "dense": dense_eval(payload, qs, query_vectors, spans=spans),
               "details": (details or {}) | {"retrieval_backend": "精确余弦，Chroma 原生过滤，同分按块 ID"}}
        row["valid"] = not metrics["errors"] and not any(
            metrics["rerank_stats"].get(key, 0) for key in ("failed_batches", "missing_scores")
        )
        if spans is not None:
            add_evidence_metrics(row, spans, payload)
        if OFFLINE and metrics["errors"]:
            # 缓存缺失不等于漏召回；独立探针保留完整的候选池统计。
            probe = evaluate_config(db, payload["corpus"], qs, PROFILE | {"rerank_enabled": False},
                                    top_k=10, k_list=[1, 3, 5, 10], query_plans=plans, quiet=True)
            row["candidate_probe"] = {"stage_recall": probe["stage_recall"], "errors": probe["errors"],
                                      "stages": probe["stages"]}
        lengths = dict(zip(payload["ids"], map(len, payload["documents"]), strict=False))
        row["metrics"]["mean_top10_chars"] = statistics.mean(
            sum(lengths.get(chunk_id, 0) for chunk_id in record.get("final_output", {}).get("chunk_ids", []))
            for record in metrics["stages"].values()
        ) if metrics["stages"] else 0
        if spans is not None:
            # 使用整个原文块计入预算；长块不能靠相同 top-k 获得免费文本。
            meta = dict(zip(payload["ids"], payload["metadatas"], strict=False))
            counts = {4000: 0, 8000: 0, 12000: 0}
            for qid, record in metrics["stages"].items():
                ids = record.get("final_output", {}).get("chunk_ids", [])
                for budget in counts:
                    used, chosen = 0, []
                    for chunk_id in ids:
                        if used + lengths[chunk_id] > budget:
                            break
                        used += lengths[chunk_id]
                        chosen.append(chunk_id)
                    counts[budget] += evidence_coverage(spans[qid], meta, chosen) >= 0.999999
            metrics["evidence_recall_char_budget"] = {str(k): v / len(qs) * 100 for k, v in counts.items()}
        print(f"{payload['corpus']} {name}: MRR={metrics['mrr']:.4f}, R10={metrics['r10']:.1f}, "
              f"dense56={row['dense']['r56']:.1f}, valid={row['valid']}", flush=True)
        return row
    finally:
        ranking.similarity_search_with_score_by_embedding = original_search
        close_vector_db(db)


@contextmanager
def query_features_disabled(disabled: bool | str, *, relations: bool = False):
    from retrieval import query, ranking

    alias, persons = query.relevant_alias_entries, query.load_known_person_names
    relation_index = ranking.load_relation_index
    if disabled is True or disabled == "aliases":
        query.relevant_alias_entries = lambda *_args, **_kwargs: []
    if disabled is True or disabled == "names":
        query.load_known_person_names = lambda *_args, **_kwargs: set()
    if relations:
        ranking.load_relation_index = lambda *_args, **_kwargs: {}
    try:
        yield
    finally:
        query.relevant_alias_entries, query.load_known_person_names = alias, persons
        ranking.load_relation_index = relation_index


def plans_for(corpus: str, qs: list[dict], *, disable_features: bool | str = False):
    from retrieval.query import analyze_query

    with query_features_disabled(disable_features):
        return {q["id"]: analyze_query(q["question"], corpus_names=[corpus], use_llm_enrichment=False) for q in qs}


def run_models():
    rows = []
    for corpus in CORPORA:
        source = snapshot("chroma_db", corpus)
        qs = questions(corpus)
        plans = plans_for(corpus, qs)
        texts = [plans[q["id"]].retrieval_query for q in qs]
        bge_queries = api_vectors(texts, "BAAI/bge-m3", queries=True)
        rows.append(run_row(source, qs, plans, bge_queries, "bge_m3_1024"))
        write_json(OUT / "models.json", rows)
        vectors = api_vectors(source["documents"], QWEN)
        qvectors = api_vectors(texts, QWEN, queries=True)
        for dimensions in (4096, 1024):
            data = source | {"source": f"qwen-{dimensions}-{corpus}", "embeddings": unit(vectors[:, :dimensions])}
            rows.append(run_row(data, qs, plans, unit(qvectors[:, :dimensions]), f"qwen3_8b_{dimensions}",
                                details={"same_chunks": True, "dimensions": dimensions, "truncation": "MRL 前缀后重新归一化"}))
            write_json(OUT / "models.json", rows)


SEMANTIC_FIELDS = {
    "summary", "chapter_summary", "chunk_summary", "persons", "locations", "events", "objects", "aliases",
    "keywords", "chapter_persons", "chapter_locations", "chapter_events", "chapter_objects", "chapter_keywords", "chapter_aliases",
    "relations", "relation_persons", "relation_types", "female_characters", "male_characters", "important_relationships",
    "role_relation_types", "target_roles", "role", "llm_relations",
}


def semantic_metadata_off(meta: dict) -> dict:
    return {key: value for key, value in meta.items()
            if key not in SEMANTIC_FIELDS and not key.startswith(("llm_", "relations_"))}


def is_role_index(meta: dict) -> bool:
    return bool(meta.get("is_synthetic_role_index")) or meta.get("chapter_index") == -1


def run_preprocessing():
    import numpy as np

    rows = []
    for corpus in CORPORA:
        source = snapshot("chroma_db", corpus)
        qs = questions(corpus)
        for name, no_query, no_meta, no_role in (
            ("baseline", False, False, False), ("query_entities_off", True, False, False),
            ("semantic_metadata_off", False, True, False), ("role_index_off", False, False, True),
            ("all_semantic_features_off", True, True, True),
        ):
            indices = [i for i, meta in enumerate(source["metadatas"]) if not (no_role and is_role_index(meta))]
            data = source | {key: [source[key][i] for i in indices] for key in ("ids", "documents", "metadatas")}
            data["embeddings"] = np.asarray(source["embeddings"])[indices]
            data["source"] = f"preprocessing-{name}-{corpus}"
            if no_meta:
                data["metadatas"] = [semantic_metadata_off(meta) for meta in data["metadatas"]]
            plans = plans_for(corpus, qs, disable_features=no_query)
            qvectors = api_vectors([plans[q["id"]].retrieval_query for q in qs], "BAAI/bge-m3", queries=True)
            with query_features_disabled(False, relations=no_meta):
                rows.append(run_row(data, qs, plans, qvectors, name, details={
                    "removed_role_chunks": len(source["ids"]) - len(indices),
                    "gold_in_removed_chunks": sum(bool(gold_ids_of(q) - set(data["ids"])) for q in qs),
                    "scope": "现有语义产物的使用消融；不等同于重新运行无 LLM 的预处理流水线",
                }))
            write_json(OUT / ("preprocessing_offline.json" if OFFLINE else "preprocessing.json"), rows)


def run_query_fields():
    rows = []
    for corpus in CORPORA:
        source = snapshot("chroma_db", corpus)
        qs = questions(corpus)
        for name, disabled in (("query_aliases_off", "aliases"), ("known_names_off", "names")):
            plans = plans_for(corpus, qs, disable_features=disabled)
            qvectors = api_vectors([plans[q["id"]].retrieval_query for q in qs], "BAAI/bge-m3", queries=True)
            rows.append(run_row(source, qs, plans, qvectors, name))
            write_json(OUT / "query_fields_offline.json", rows)


def structural_spans(raw: str, target: int = 1200, minimum: int = 800, maximum: int = 1600,
                     overlap: int = 120) -> list[tuple[int, int]]:
    """返回去空白文本的连续区间，优先场景/段落边界，再选句子边界。"""
    if not (0 <= overlap < minimum <= target <= maximum):
        raise ValueError("分块上下限或 overlap 无效")
    positions = [i for i, char in enumerate(raw) if not char.isspace()]
    length = len(positions)
    if not length:
        return []
    scene = [bisect.bisect_left(positions, m.end()) for m in re.finditer(r"\n\s*\n|(?:\*\s*){3,}", raw)]
    paragraph = [bisect.bisect_left(positions, m.end()) for m in re.finditer(r"\n", raw)]
    compact = "".join(raw[i] for i in positions)
    sentence = [m.end() for m in re.finditer(r"[。！？!?；;][”’\"']?", compact)]
    spans, start = [], 0
    while start < length:
        if length - start <= maximum:
            spans.append((start, length))
            break
        lo, hi = start + minimum, min(start + maximum, length - minimum + overlap)
        end = start + target
        for boundaries in (scene, paragraph, sentence):
            choices = boundaries[bisect.bisect_left(boundaries, lo):bisect.bisect_right(boundaries, hi)]
            if choices:
                end = min(choices, key=lambda value: (abs(value - (start + target)), value))
                break
        spans.append((start, end))
        start = end - overlap
    return spans


def structural_rechunk(chapters: list[dict]) -> dict:
    """复用原分块的元数据生成规则，仅替换边界，不增加 LLM 抽取。"""
    from preprocessing import pipeline

    payloads = []
    original = pipeline._split_text
    for chapter in chapters:
        compact = re.sub(r"\s+", "", chapter["text"])
        pieces = [compact[lo:hi] for lo, hi in structural_spans(chapter["text"])]
        pipeline._split_text = lambda _text: pieces
        try:
            payloads.append(rechunk([chapter], 1600))
        finally:
            pipeline._split_text = original
    result = {key: [item for payload in payloads for item in payload[key]] for key in ("ids", "documents", "metadatas")}
    result["source"] = "structural-800-1200-1600"
    return result


def run_chunks():
    rows = []
    for corpus in CORPORA:
        source = snapshot("chroma_db", corpus)
        chapters, _ = corpus_artifacts(corpus)
        qs = questions(corpus)
        spans, methods = evidence_spans(qs, source, chapters)
        plans = plans_for(corpus, qs)
        qvectors = api_vectors([plans[q["id"]].retrieval_query for q in qs], "BAAI/bge-m3", queries=True)
        for size in (800, 1200, 1600, "structural"):
            data = structural_rechunk(chapters) if size == "structural" else rechunk(chapters, size)
            data["corpus"] = corpus
            data["embeddings"] = cached_vectors(data["documents"], f"后续/{corpus}/{size}")
            mapped = remap_questions(qs, spans, data)
            write_json(OUT / "remapped_questions" / f"{corpus}.{size}.json", {
                "questions": mapped, "evidence_spans": spans, "mapping_methods": methods,
            })
            rows.append(run_row(data, mapped, plans, qvectors, str(size), spans=spans, details={
                "chunks": len(data["ids"]), "overlap_chars": 120,
                "mean_chars": statistics.mean(map(len, data["documents"])),
                "minimum": 800 if size == "structural" else size,
                "target": 1200 if size == "structural" else size,
                "maximum": 1600 if size == "structural" else size,
                "budget_unit": "字符，未将字符冒充 token", "new_llm_extraction": False,
                "evidence_mapping": methods,
            }))
            write_json(OUT / "chunks.json", rows)


def main():
    global OFFLINE

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=["models", "preprocessing", "query_fields", "chunks"])
    parser.add_argument("--offline", action="store_true", help="语义字段消融只读取现有向量与重排缓存")
    args = parser.parse_args()
    load_env(provider="env")
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    if args.offline:
        if args.phase not in ("preprocessing", "query_fields"):
            parser.error("离线模式仅用于现有预处理产物的消融")
        OFFLINE = True
        from retrieval import reranking

        def forbid_remote(*_args, **_kwargs):
            raise RuntimeError("重排缓存缺失，离线实验禁止远程请求")

        reranking._request_batch = forbid_remote
    globals()[f"run_{args.phase}"]()


if __name__ == "__main__":
    main()
