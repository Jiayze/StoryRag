"""两部书的轻量方案验证：实际预处理、邻块、分块和查询增强分别比较。"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval" / "runners"))

from evaluate_heavy_preprocessing import digest
from evaluate_retrieval_followup import PROFILE, FrozenQueries, exact_search_for
from evaluate_retrieval_optimization import (
    corpus_artifacts,
    evidence_coverage,
    make_db,
    normalize_offsets,
    remap_questions,
    write_json,
)

OUT = ROOT / "eval/experiments/lightweight_scheme"
BOOKS = ("哈利波特", "美国众神")
CONFIGS = ((500, 80), (800, 120))
MODEL = "BAAI/bge-reranker-v2-m3"
MAX_PAIRS = 10000
MAX_CHARS = 6000000


from storage.vector_repo import ChromaRepository


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def formal_hash():
    return digest((ROOT / "chroma_db/chroma.sqlite3").read_bytes().hex())


def locate_quote(chapter, quote):
    """原文定位忽略标点差异，结果仍回到原文坐标。"""
    text, offsets = normalize_offsets(chapter["text"])
    needle, _ = normalize_offsets(quote)
    start = text.find(needle)
    if not needle or start < 0:
        raise ValueError(f"原文中无法定位引文：{quote}")
    return (chapter["doc_id"], chapter["char_start"] + offsets[start],
            chapter["char_start"] + offsets[start + len(needle) - 1] + 1)


def freeze_evidence(book, chapters):
    """在任何效果对照前修正两条不连续引文；其它旧块代理保持单独统计。"""
    spans, methods = copy.deepcopy(book["spans"]), dict(book["mapping_methods"])
    fixes = {
        "hp-19": ("我梦见过一辆摩托车", "那车还飞呢"),
        "ag-12": ("我为我叔叔工作", "他便对迈克·安塞尔这个人了如指掌"),
    }
    audit = []
    for q in book["questions"]:
        if q["id"] not in fixes:
            continue
        old_doc, lo, hi = spans[q["id"]][0]
        chapter = next(c for c in chapters if c["doc_id"] == old_doc
                       and c["char_start"] <= lo and c["char_end"] >= hi)
        quotes = fixes[q["id"]]
        mapped = [locate_quote(chapter, quote) for quote in quotes]
        audit.append({"id": q["id"], "previous_spans": spans[q["id"]],
                      "quotes": list(quotes), "spans": mapped, "chapter": chapter["title"]})
        spans[q["id"]] = mapped
        methods[q["id"]] = "audited_discontinuous_quotes"
    return spans, methods, audit


def payload_for(result, corpus, size, overlap):
    from knowledge_base.service import _sanitize_metadata_for_chroma
    from preprocessing import chunk_to_payload

    chapters = {c.chapter_id: c for c in result.chapters}
    payload = {"corpus": corpus, "source": f"lightweight-{size}-{overlap}",
               "ids": [], "documents": [], "metadatas": []}
    cursors = {}
    for chunk in result.chunks:
        if chunk.corpus_name != corpus or chunk.metadata.get("is_synthetic_role_index"):
            continue
        chunk_id, meta, text = chunk_to_payload(chunk)
        chapter = chapters[chunk.chapter_id]
        # 分句会消除行间空白，用字符映射校验正文归属，不能只检查坐标上下界。
        positions = [i for i, ch in enumerate(chapter.text) if not ch.isspace()]
        compact = "".join(chapter.text[i] for i in positions)
        needle = "".join(text.split())
        start = compact.find(needle, cursors.get(chunk.chapter_id, 0))
        if start < 0:
            raise ValueError(f"块不能映射到所属章原文：{chunk_id}")
        end = start + len(needle)
        cursors[chunk.chapter_id] = max(start, end - overlap)
        meta.update(char_start=chapter.char_start + positions[start],
                    char_end=chapter.char_start + positions[end - 1] + 1)
        payload["ids"].append(chunk_id)
        payload["documents"].append(text)
        payload["metadatas"].append(_sanitize_metadata_for_chroma(meta))
    return payload


def prepare():
    from preprocessing import pipeline

    previous = json.loads((ROOT / "eval/experiments/heavy_preprocessing/prepared.json").read_text(encoding="utf-8"))
    paths = [ROOT / "docs/哈利波特/1哈利波特与魔法石.txt", ROOT / "docs/美国众神/美国众神.txt"]
    before, books = formal_hash(), []
    old_size, old_overlap = pipeline.CHUNK_SIZE, pipeline.CHUNK_OVERLAP
    try:
        for size, overlap in CONFIGS:
            pipeline.CHUNK_SIZE, pipeline.CHUNK_OVERLAP = size, overlap
            started = time.perf_counter()
            with patch("preprocessing.enrichment.DeepSeekEnricher._client_instance",
                       side_effect=AssertionError("轻量预处理不得调用模型")):
                result = pipeline.preprocess_files(paths, base_dir=ROOT / "docs", use_llm_enrichment=False)
            seconds = time.perf_counter() - started
            for old in previous["books"]:
                corpus = old["payload"]["corpus"]
                chapters = [c.to_dict() for c in result.chapters if c.corpus_name == corpus]
                existing = corpus_artifacts(corpus)[0]
                if [(c["chapter_id"], c["text"]) for c in chapters] != [(c["chapter_id"], c["text"]) for c in existing]:
                    raise ValueError("原文或章节变化，不能复用旧证据")
                spans, methods, audit = freeze_evidence(old, chapters)
                payload = payload_for(result, corpus, size, overlap)
                names = sorted({p for c in chapters for p in c["metadata"].get("persons", [])})
                books.append({"payload": payload, "questions": remap_questions(old["questions"], spans, payload),
                              "spans": spans, "mapping_methods": methods, "evidence_audit": audit,
                              "known_names": names, "size": size, "overlap": overlap,
                              "preprocess_two_books_seconds": seconds,
                              "rule_index_chunks_excluded": sum(c.corpus_name == corpus and
                                  bool(c.metadata.get("is_synthetic_role_index")) for c in result.chunks)})
    finally:
        pipeline.CHUNK_SIZE, pipeline.CHUNK_OVERLAP = old_size, old_overlap
    if before != formal_hash():
        raise ValueError("正式数据库发生变化")
    write_json(OUT / "prepared.json", {"books": books, "formal_db_hash": before,
               "input_sha256": digest(books), "profile": PROFILE, "max_rerank_pairs": MAX_PAIRS,
               "max_rerank_document_chars": MAX_CHARS, "official_query_max_calls": 49,
               "official_answer_max_calls": 98, "document_llm_calls": 0})
    print([(b["payload"]["corpus"], b["size"], len(b["payload"]["ids"])) for b in books], flush=True)


@contextmanager
def local_features(book):
    # 已知人物来自本轮规则处理，关系索引不读取旧 LLM 产物；手工别名词典沿用。
    with patch("retrieval.query.load_known_person_names", return_value=set(book["known_names"])), \
         patch("retrieval.ranking.load_relation_index", return_value={}):
        yield


def cache_probe(missing):
    from retrieval import reranking

    def request(query, documents, **_kwargs):
        for text in documents:
            missing[digest([query, text])] = {"query": query, "document": text}
        reranking._bump("missing_scores", len(documents))
        return [None] * len(documents)
    return request


class SchemeEncoder:
    """本轮正文和查询统一使用应用的 BGE-M3 服务；缓存不混入本地 CLS 向量。"""

    def encode(self, texts):
        import numpy as np

        from retrieval.config import embedding_api_base, embedding_api_key
        from retrieval.embedding import CompatibleOpenAIEmbeddings

        endpoint = embedding_api_base().rstrip("/")
        if endpoint != "https://api.siliconflow.cn/v1":
            raise ValueError("编码目的地不符合本轮范围")
        directory = OUT / "vectors"
        directory.mkdir(parents=True, exist_ok=True)
        ledger = read("embedding_attempts.json") if (OUT / "embedding_attempts.json").exists() else []
        encoder = None
        parts = []
        try:
            for lo in range(0, len(texts), 128):
                batch = texts[lo:lo + 128]
                path = directory / f"{digest([endpoint, 'BAAI/bge-m3', batch])}.npz"
                if path.exists():
                    parts.append(np.load(path)["vectors"])
                    continue
                if any(r["status"] != "complete" for r in ledger):
                    raise RuntimeError("向量请求未完成，不自动重发")
                if sum(r["texts"] for r in ledger) + len(batch) > 3000 or sum(r["chars"] for r in ledger) + sum(map(len, batch)) > 2000000:
                    raise ValueError("本轮向量编码超过3000条或200万字符")
                record = {"texts": len(batch), "chars": sum(map(len, batch)), "status": "pending", "sha256": path.stem}
                ledger.append(record)
                write_json(OUT / "embedding_attempts.json", ledger)
                if encoder is None:
                    encoder = CompatibleOpenAIEmbeddings(model="BAAI/bge-m3", openai_api_key=embedding_api_key(),
                              openai_api_base=endpoint, chunk_size=16, concurrency=4, max_retries=1)
                    encoder.client = encoder.client.with_options(max_retries=0)
                started = time.perf_counter()
                vectors = np.asarray(encoder.embed_documents(batch), dtype="float32")
                np.savez_compressed(path, vectors=vectors)
                record.update(status="complete", seconds=time.perf_counter() - started, dimensions=vectors.shape[1])
                write_json(OUT / "embedding_attempts.json", ledger)
                parts.append(vectors)
                print(f"服务编码 {min(lo + 128, len(texts))}/{len(texts)}", flush=True)
        finally:
            if encoder is not None:
                encoder.client.close()
        return np.concatenate(parts)


def context_groups(result):
    """按实际扩展元数据记录正文来源，不把邻块伪装成新排序命中。"""
    return [[cid for cid in (item.document.metadata.get("expanded_prev_chunk_id"),
                            item.document.metadata.get("chunk_id"),
                            item.document.metadata.get("expanded_next_chunk_id")) if cid]
            for item in result.chunks]


def budget_ids(groups, texts, budget):
    from retrieval.ranking import merge_adjacent_texts

    chosen, used = [], 0
    for group in groups:
        block = merge_adjacent_texts(*(texts[cid] for cid in group))
        if used + len(block) > budget:
            break
        chosen.extend(group)
        used += len(block)
    return chosen, used


def context_measurements(groups, payload, spans):
    """覆盖和预算共用回答实际使用的来源组，避免展示层去重改变测量。"""
    texts = dict(zip(payload["ids"], payload["documents"], strict=False))
    meta = dict(zip(payload["ids"], payload["metadatas"], strict=False))
    budgets = {}
    for budget in (4000, 8000):
        chosen, used = budget_ids(groups, texts, budget)
        budgets[str(budget)] = {"coverage": evidence_coverage(spans, meta, chosen), "chars": used}
    return {"context_groups": groups,
            "expanded_coverage": evidence_coverage(spans, meta, [cid for group in groups for cid in group]),
            "budgets": budgets}


def score_result(result, diagnostics, book):
    meta = dict(zip(book["payload"]["ids"], book["payload"]["metadatas"], strict=False))
    groups = context_groups(result)
    span = book["current_spans"]
    primary = diagnostics.get("selected_top_k", [])
    rank = next((i for i, cid in enumerate(primary[:10], 1) if cid in book["current_gold"]), 0)
    coverage = {stage: evidence_coverage(span, meta, ids) for stage, ids in diagnostics.items()}
    return {"rank": rank, "rr": 1 / rank if rank else 0.0, "stage_ids": diagnostics,
            "stage_gold_present": {stage: bool(set(ids) & set(book["current_gold"])) for stage, ids in diagnostics.items()},
            "stage_coverage": coverage, **context_measurements(groups, book["payload"], span),
            "context_text": result.context_text,
            "context_chars": sum(len(str(i.document.metadata.get("expanded_context_text") or i.document.page_content))
                                 for i in result.chunks)}


def aggregate(records, methods):
    n = len(records)
    return {"n": n, "mrr": statistics.mean(r["rr"] for r in records.values()),
            "r10": sum(r["rank"] > 0 for r in records.values()) / n,
            "mean_context_chars": statistics.mean(r["context_chars"] for r in records.values()),
            "expanded_full": sum(r["expanded_coverage"] >= .999999 for r in records.values()) / n,
            "budget_full": {str(k): sum(r["budgets"][str(k)]["coverage"] >= .999999
                                       for r in records.values()) / n for k in (4000, 8000)},
            "stages_full": {s: sum(r["stage_coverage"].get(s, 0) >= .999999 for r in records.values()) / n
                            for s in ("merged_candidates", "rerank_input", "post_filter", "selected_top_k")},
            "stages_any_gold": {s: sum(r["stage_gold_present"].get(s, False) for r in records.values()) / n
                                for s in ("merged_candidates", "rerank_input", "post_filter", "selected_top_k")},
            "groups": {kind: {"n": sum(m != "source_chunk_fallback" if kind == "exact" else
                                           m == "source_chunk_fallback" for m in methods.values()),
                       "full8k": sum(r["budgets"]["8000"]["coverage"] >= .999999
                                     for qid, r in records.items() if (methods[qid] != "source_chunk_fallback") == (kind == "exact"))}
                       for kind in ("exact", "proxy")}}


def evaluate(*, query_on=False):
    from qa.decomposition import (
        DecompositionPlan,
        _build_synthesis_question,
        _merge_retrieval_results,
        _render_sub_result_block,
        _sub_retrieval_query,
    )
    from retrieval import ranking, reranking
    from retrieval.models import QueryPlan, QuerySubQuestion
    from retrieval.query import analyze_query
    from retrieval.vectorstore import close_vector_db

    prepared = read("prepared.json")
    encoder, missing, rows = SchemeEncoder(), {}, []
    plan_records = read("query_plans.json") if query_on else {}
    selected_size = read("chunk_decision.json")["selected_size"] if query_on else None
    for book in prepared["books"]:
        if query_on and book["size"] != selected_size:
            continue
        payload, qs = book["payload"], book["questions"]
        plans = {}
        with local_features(book):
            for q in qs:
                if query_on:
                    plan = dict(plan_records[q["id"]]["plan"])
                    plan["sub_questions"] = [QuerySubQuestion(**v) for v in plan["sub_questions"]]
                    plans[q["id"]] = QueryPlan(**plan)
                else:
                    plans[q["id"]] = analyze_query(q["question"], corpus_names=[payload["corpus"]], use_llm_enrichment=False)
        texts = [p.retrieval_query for p in plans.values()]
        # 子问题走实际应用的非 LLM 分析和 top-4 检索路径。
        sub_plans = {}
        with local_features(book):
            for qid, plan in plans.items():
                sub_plans[qid] = [analyze_query(_sub_retrieval_query(plan.original_query, s),
                                              corpus_names=[payload["corpus"]], use_llm_enrichment=False)
                                   for s in plan.sub_questions] if plan.should_decompose else []
        texts += [p.retrieval_query for ps in sub_plans.values() for p in ps]
        payload = payload | {"embeddings": encoder.encode(payload["documents"])}
        db = make_db(payload)
        ChromaRepository(db).embedding_function = FrozenQueries(texts, encoder.encode(texts))
        try:
            for expand in ((read("chunk_decision.json")["expand_neighbors"],) if query_on else (False, True)):
                reranking.reset_stats()
                records = {}
                started = time.perf_counter()
                with local_features(book), patch.object(reranking, "_request_batch", cache_probe(missing)), \
                     patch.object(ranking, "similarity_search_with_score_by_embedding", exact_search_for(payload, db)):
                    for q in qs:
                        plan = plans[q["id"]]
                        diagnostics = {}
                        score_book = book | {"current_spans": book["spans"][q["id"]], "current_gold": q["gold_chunk_ids"]}
                        if sub_plans[q["id"]]:
                            sub_results, sections = [], []
                            for sub_question, sub in zip(plan.sub_questions, sub_plans[q["id"]], strict=False):
                                sd = {}
                                sr = ranking.retrieve_context(db, sub.original_query, corpus_names=[payload["corpus"]],
                                     query_plan=sub, top_k=4, diagnostics=sd,
                                     **(PROFILE | {"expand_neighbors": expand}))
                                sub_results.append((sub_question, sr))
                                sections.append(_render_sub_result_block(sub_question=sub_question, retrieval_result=sr))
                                for stage, ids in sd.items():
                                    diagnostics[stage] = list(dict.fromkeys(diagnostics.get(stage, []) + ids))
                            result = _merge_retrieval_results(question=q["question"], sub_results=sub_results, query_plan=plan)
                            record = score_result(result, diagnostics, score_book)
                            record["context_text"] = "\n\n".join(sections)
                            # 回答提示保留各路证据段，按真实重复量计入预算，不能使用展示层去重后的长度。
                            groups = [g for _, sr in sub_results for g in context_groups(sr)]
                            record.update(context_measurements(groups, payload, score_book["current_spans"]))
                            record["context_chars"] = sum(len(str(item.document.metadata.get("expanded_context_text")
                                                           or item.document.page_content))
                                                          for _, sr in sub_results for item in sr.chunks)
                            record["answer_question"] = _build_synthesis_question(
                                DecompositionPlan("", q["question"], "unified_query_plan", True, plan.sub_questions), sub_results)
                            record["decomposition_routes"] = len(sub_results)
                        else:
                            result = ranking.retrieve_context(db, q["question"], corpus_names=[payload["corpus"]],
                                      query_plan=plan, top_k=10, diagnostics=diagnostics,
                                      **(PROFILE | {"expand_neighbors": expand}))
                            record = score_result(result, diagnostics, score_book)
                        record["plan"] = asdict(plan)
                        records[q["id"]] = record
                stats = reranking.stats()
                row = {"book": payload["corpus"], "size": book["size"], "overlap": book["overlap"],
                       "expand": expand, "query_on": query_on, "chunks": len(payload["ids"]),
                       "valid": not stats.get("missing_scores") and not stats.get("failed_batches"),
                       "seconds": time.perf_counter() - started, "rerank_stats": stats,
                       "metrics": aggregate(records, book["mapping_methods"]), "records": records}
                rows.append(row)
                write_json(OUT / ("query_results.json" if query_on else "retrieval.json"), rows)
                write_json(OUT / "missing_rerank_pairs.json", list(missing.values()))
                print({k: row[k] for k in ("book", "size", "expand", "query_on", "valid", "metrics")}, flush=True)
        finally:
            close_vector_db(db)
    if formal_hash() != prepared["formal_db_hash"]:
        raise ValueError("正式数据库发生变化")


def fill_rerank():
    from qa.decomposition import _sub_retrieval_query
    from retrieval import reranking
    from retrieval.config import embedding_api_base
    from retrieval.models import QuerySubQuestion

    prepared = read("prepared.json")
    if digest(prepared["books"]) != prepared["input_sha256"] or embedding_api_base().rstrip("/") != "https://api.siliconflow.cn/v1":
        raise ValueError("输入范围或服务地址变化")
    allowed_docs = {text for b in prepared["books"] for text in b["payload"]["documents"]}
    allowed_queries = {q["question"] for b in prepared["books"] for q in b["questions"]}
    if (OUT / "query_plans.json").exists():
        allowed_queries.update(s["question"] for r in read("query_plans.json").values() for s in r["plan"]["sub_questions"])
        allowed_queries.update(_sub_retrieval_query(r["plan"]["original_query"], QuerySubQuestion(**s))
                               for r in read("query_plans.json").values() for s in r["plan"]["sub_questions"])
    ledger_path = OUT / "rerank_attempts.json"
    ledger = read("rerank_attempts.json") if ledger_path.exists() else []
    if any(r["status"] == "pending" for r in ledger):
        raise ValueError("有未完成调用，不能自动重复发送")
    pairs = read("missing_rerank_pairs.json")
    grouped = {}
    for pair in pairs:
        q, text = pair["query"], pair["document"]
        if q not in allowed_queries or text not in allowed_docs:
            raise ValueError("题目或正文不在冻结的两部书范围内")
        if reranking._read_cache(reranking._cache_path(MODEL, q, text)) is None:
            grouped.setdefault(q, []).append(text)
    count, chars = sum(r["pairs"] for r in ledger), sum(r["chars"] for r in ledger)
    if count + sum(map(len, grouped.values())) > MAX_PAIRS or chars + sum(len(t) for ts in grouped.values() for t in ts) > MAX_CHARS:
        raise ValueError("本轮补分超过调用上限，停止而不使用缺分结果")
    try:
        for query, texts in grouped.items():
            for lo in range(0, len(texts), 32):
                batch = texts[lo:lo + 32]
                record = {"pairs": len(batch), "chars": sum(map(len, batch)), "status": "pending",
                          "sha256": digest([query, batch])}
                ledger.append(record)
                write_json(ledger_path, ledger)
                scores = reranking._request_batch(query, batch, model=MODEL, timeout=60, max_retries=1)
                if len(scores) != len(batch):
                    raise ValueError("重排返回数量不符，保留未完成记录并停止")
                for text, score in zip(batch, scores, strict=False):
                    if score is not None:
                        reranking._write_cache(reranking._cache_path(MODEL, query, text), score)
                record.update(status="complete", missing=sum(s is None for s in scores))
                write_json(ledger_path, ledger)
                print(f"补分累计 {sum(r['pairs'] for r in ledger)} 对；本批缺分 {record['missing']}", flush=True)
                if record["missing"]:
                    raise RuntimeError("服务未完整返回分数，停止；失败不当作效果下降")
    finally:
        reranking.close_client()


def paired(rows_a, rows_b, field):
    import numpy as np

    rng, samples, changes, means = np.random.default_rng(20261001), [], [], []
    a, b = {r["book"]: r for r in rows_a}, {r["book"]: r for r in rows_b}
    if set(a) != set(b) or not all(r["valid"] for r in rows_a + rows_b):
        raise ValueError("只能比较完整且有效的配对结果")
    for book in sorted(a):
        ra, rb = a[book]["records"], b[book]["records"]
        if set(ra) != set(rb):
            raise ValueError("配对题目不一致")
        def value(record):
            return float(record["budgets"]["8000"]["coverage"] >= .999999) if field == "full8k" else record["rr"]
        delta = np.array([value(rb[q]) - value(ra[q]) for q in sorted(ra)])
        changes.extend(delta.tolist())
        means.append(float(delta.mean()))
        samples.append(delta[rng.integers(0, len(delta), (10000, len(delta)))].mean(axis=1))
    lo, hi = np.quantile(np.mean(samples, axis=0), [.025, .975])
    return {"macro_delta": float(np.mean(means)), "ci95": [float(lo), float(hi)],
            "improved": sum(v > 1e-12 for v in changes), "worsened": sum(v < -1e-12 for v in changes),
            "same": sum(abs(v) <= 1e-12 for v in changes)}


def decide_chunks():
    rows = read("retrieval.json")
    if len(rows) != 8 or {r["book"] for r in rows} != set(BOOKS):
        raise ValueError("两部书的四组配置必须全部完成")
    off = [r for r in rows if r["size"] == 800 and not r["expand"]]
    on = [r for r in rows if r["size"] == 800 and r["expand"]]
    neighbors = paired(off, on, "full8k")
    # 邻块是已有功能；固定预算下出现净退步则关闭，否则保留。
    expand = neighbors["macro_delta"] >= -1e-12
    small = [r for r in rows if r["size"] == 500 and r["expand"] == expand]
    large = [r for r in rows if r["size"] == 800 and r["expand"] == expand]
    coverage, ranking = paired(small, large, "full8k"), paired(small, large, "rr")
    selected = 800 if coverage["ci95"][0] > 0 and ranking["macro_delta"] >= -1e-12 else 500
    decision = {"selected_size": selected, "selected_overlap": 120 if selected == 800 else 80,
                "expand_neighbors": expand, "neighbors": neighbors, "chunks_coverage": coverage,
                "chunks_mrr": ranking, "criterion": "800相对500的8K完整证据覆盖CI下界>0且MRR不下降才切换"}
    write_json(OUT / "chunk_decision.json", decision)
    print(decision, flush=True)


class RecordedClient:
    """实验调用逐条记账，SDK 重试关闭；请求缓存含服务和完整提示。"""

    def __init__(self, phase, maximum):
        from llm.client import create_deepseek_client, deepseek_api_base, deepseek_model

        if deepseek_api_base().rstrip("/") != "https://api.deepseek.com":
            raise ValueError("仅使用用户指定的官方 DeepSeek 接口")
        self.client = create_deepseek_client().with_options(max_retries=0)
        self.phase, self.maximum, self.model = phase, maximum, deepseek_model()
        self.ledger_path = OUT / f"{phase}_attempts.json"
        self.records = read(self.ledger_path.name) if self.ledger_path.exists() else []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        from openai.types.chat import ChatCompletion

        kwargs.update(max_tokens=2048, reasoning_effort="none")
        key = digest(["https://api.deepseek.com", self.model, kwargs])
        path = OUT / "llm_cache" / f"{self.phase}-{key}.json"
        if path.exists():
            return ChatCompletion.model_validate(json.loads(path.read_text(encoding="utf-8")))
        if any(r["status"] != "complete" for r in self.records) or len(self.records) >= self.maximum:
            raise RuntimeError("调用未完成或超出实验上限，不自动重试")
        record = {"sha256": key, "status": "pending"}
        self.records.append(record)
        write_json(self.ledger_path, self.records)
        started = time.perf_counter()
        try:
            response = self.client.chat.completions.create(**kwargs)
            if response.choices[0].finish_reason == "length":
                raise ValueError("输出截断，不能作为有效结果")
            write_json(path, response.model_dump(mode="json"))
            record.update(status="complete", usage=response.usage.model_dump() if response.usage else {},
                          seconds=time.perf_counter() - started)
            write_json(self.ledger_path, self.records)
            return response
        except Exception as exc:
            record.update(status="failed", error=type(exc).__name__, http_status=getattr(exc, "status_code", None))
            write_json(self.ledger_path, self.records)
            raise


def query_plans():
    from retrieval.query import analyze_query
    from retrieval.query_enrichment import DeepSeekQueryEnricher

    size = read("chunk_decision.json")["selected_size"]
    client = RecordedClient("query", 49)
    records = {}
    try:
        for book in read("prepared.json")["books"]:
            if book["size"] != size:
                continue
            with local_features(book), patch.object(DeepSeekQueryEnricher, "_client_instance", return_value=client), \
                 patch.object(DeepSeekQueryEnricher, "_cache_path",
                              lambda self, payload: OUT / "query_enrichment" / f"{digest([self.model, payload])}.json"):
                for q in book["questions"]:
                    started = time.perf_counter()
                    plan = analyze_query(q["question"], corpus_names=[book["payload"]["corpus"]],
                                         use_llm_enrichment=True, model=client.model)
                    if not plan.used_llm_enrichment:
                        raise RuntimeError("查询增强失败，不将静默回退作为开启组")
                    records[q["id"]] = {"plan": asdict(plan), "seconds": time.perf_counter() - started}
                    write_json(OUT / "query_plans.json", records)
                    print(f"查询增强 {q['id']}，拆分={plan.should_decompose}", flush=True)
    finally:
        client.client.close()


def answers():
    from llm import build_answer_messages, get_validated_response

    decision = read("chunk_decision.json")
    rows = [r for r in read("retrieval.json") if r["size"] == decision["selected_size"]
            and r["expand"] == decision["expand_neighbors"]] + read("query_results.json")
    if len(rows) != 4 or not all(r["valid"] for r in rows):
        raise ValueError("回答比较需要两组完整有效的检索")
    client = RecordedClient("answer", 98)
    records = read("answers.json") if (OUT / "answers.json").exists() else {}
    prepared = read("prepared.json")
    questions = {q["id"]: q for b in prepared["books"] for q in b["questions"]}
    try:
        for row in rows:
            for qid, record in row["records"].items():
                key = f"{'on' if row['query_on'] else 'off'}:{qid}"
                if key in records:
                    continue
                plan = record["plan"]
                decomposed = bool(record.get("decomposition_routes"))
                question = questions[qid]["question"]
                messages = build_answer_messages(context_text=record["context_text"],
                          question=record.get("answer_question", question),
                          core_question=question if decomposed else plan["core_question"],
                          retrieval_focus="Multi-query RAG verification: answer each sub-question, then synthesize." if decomposed else plan["retrieval_focus"],
                          premise_claims=[question] if decomposed else plan["premise_claims"])
                response = get_validated_response(client, messages, retries=0, model=client.model,
                           allow_open_ended="open_ended" in plan["query_modes"])
                if any(r["status"] != "complete" for r in client.records):
                    raise RuntimeError("回答请求失败，停止且不计作质量下降")
                records[key] = {"book": row["book"], "question": questions[qid]["question"],
                                "gold_answer": questions[qid].get("gold_answer"),
                                "response": response.model_dump(), "context_sha256": digest(record["context_text"])}
                write_json(OUT / "answers.json", records)
                print(f"回答 {key}，mode={response.answer_mode}，blocked={response.is_blocked}", flush=True)
    finally:
        client.client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True,
                        choices=("prepare", "evaluate", "fill-rerank", "decide", "query", "evaluate-query", "answers"))
    phase = parser.parse_args().phase
    actions = {"prepare": prepare, "evaluate": evaluate, "fill-rerank": fill_rerank, "decide": decide_chunks,
               "query": query_plans, "evaluate-query": lambda: evaluate(query_on=True), "answers": answers}
    actions[phase]()


if __name__ == "__main__":
    main()
