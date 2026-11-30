"""正式库的隔离、仅缓存诊断；不调用服务，不修改生产数据或旧实验。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval" / "runners"))
OUT = ROOT / "eval/experiments/formal_baseline"
BOOKS = ("哈利波特", "美国众神")


from storage.vector_repo import ChromaRepository


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    pending.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def tree_manifest(path):
    path = Path(path).resolve(strict=True)
    files = sorted(path.rglob("*"))
    if any(p.is_symlink() or not p.resolve().is_relative_to(path) for p in files):
        raise ValueError("快照不接受符号链接或越界文件")
    return {p.relative_to(path).as_posix(): {"bytes": p.stat().st_size, "sha256": file_hash(p)}
            for p in files if p.is_file()}


def assert_isolated(path, boundary, sources):
    path, boundary = Path(path).resolve(), Path(boundary).resolve()
    if path == boundary or not path.is_relative_to(boundary):
        raise ValueError("实验路径必须位于独立目录内部")
    if any(path.is_relative_to(Path(source).resolve()) or Path(source).resolve().is_relative_to(path)
           for source in sources):
        raise ValueError("实验路径与生产路径重叠")
    return path


def snapshot():
    from audit_answer_scope_baseline import configuration, project_path

    destination = OUT / "snapshot"
    if destination.exists():
        verify_snapshot()
        print("已有快照校验通过，不覆盖。", flush=True)
        return
    config = configuration()
    sources = {name: project_path(config[key]).resolve() for name, key in
               (("chroma_db", "RAG_CHROMA_DB_DIR"), ("processed", "RAG_PROCESSED_DIR"))}
    assert_isolated(destination, OUT, sources.values())
    before = {name: tree_manifest(path) for name, path in sources.items()}
    for name, path in sources.items():
        shutil.copytree(path, destination / name)
    copied = {name: tree_manifest(destination / name) for name in sources}
    after = {name: tree_manifest(path) for name, path in sources.items()}
    if before != copied or before != after:
        raise ValueError("复制期间数据发生变化，快照无效；保留现场，不启动回放")
    write(OUT / "snapshot_manifest.json", {"source_paths": {k: str(v) for k, v in sources.items()},
          "config": config, "files": before, "content_sha256": digest(before),
          "consistency": "全部源文件复制前后及副本的逐文件SHA256一致"})
    print({"snapshot_files": sum(map(len, before.values())),
           "bytes": sum(item["bytes"] for group in before.values() for item in group.values())}, flush=True)


def verify_snapshot(*, production=False):
    manifest = read(OUT / "snapshot_manifest.json")
    paths = manifest["source_paths"] if production else {k: OUT / "snapshot" / k for k in manifest["files"]}
    actual = {name: tree_manifest(path) for name, path in paths.items()}
    if actual != manifest["files"]:
        raise ValueError("生产数据或冻结快照发生变化，停止回放")
    return manifest


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def compact_offsets(text):
    offsets = [i for i, char in enumerate(text) if not char.isspace()]
    return "".join(text[i] for i in offsets), offsets


def locate_span(text, chapter, *, exact=False):
    """只接受唯一的连续匹配；正文映射仅忽略空白，不猜测缺失坐标。"""
    source = chapter["text"]
    haystack, offsets = (source, list(range(len(source)))) if exact else compact_offsets(source)
    needle = text if exact else compact_offsets(text)[0]
    position = haystack.find(needle) if needle else -1
    if position < 0:
        return {"status": "missing"}
    if haystack.find(needle, position + 1) >= 0:
        return {"status": "ambiguous"}
    return {"status": "mapped", "chapter_id": chapter["chapter_id"], "doc_id": chapter["doc_id"],
            "char_start": chapter["char_start"] + offsets[position],
            "char_end": chapter["char_start"] + offsets[position + len(needle) - 1] + 1}


def build_sidecar(records, chunks, chapters):
    artifacts = {c["chunk_id"]: c for c in chunks}
    if set(records) != set(artifacts):
        raise ValueError("正式集合与processed的块ID不一致")
    result = {}
    for cid, row in records.items():
        chunk = artifacts[cid]
        if row["chroma:document"] != chunk["text"] or row["chapter_id"] != chunk["chapter_id"]:
            raise ValueError(f"正式集合与processed正文或章节不一致: {cid}")
        if row.get("is_synthetic_role_index"):
            result[cid] = {"status": "synthetic", "corpus": row["corpus_name"]}
            continue
        mapped = locate_span(row["chroma:document"], chapters[row["chapter_id"]])
        result[cid] = mapped | {"corpus": row["corpus_name"],
                               "stored_char_start": row["char_start"], "stored_char_end": row["char_end"]}
    return result


def validate_annotations(annotations, questions, chapters):
    if len(annotations) != len(questions) or {a["id"] for a in annotations} != set(questions):
        raise ValueError("标注题目缺失或重复")
    frozen = []
    for annotation in annotations:
        q = questions[annotation["id"]]
        if annotation["question"] != q["question"] or annotation["corpus"] != q["corpus"]:
            raise ValueError("修订标注不得改写原题或书名")
        if not annotation["required_facts"] or annotation["answerability"] not in {"answerable", "partial", "ambiguous"}:
            raise ValueError("缺少必要事实或无效的可回答性")
        if not annotation["evidence_sets"]:
            raise ValueError("缺少证据组")
        groups = []
        for group in annotation["evidence_sets"]:
            if not group["evidence"]:
                raise ValueError("证据组不能为空")
            evidence = []
            for item in group["evidence"]:
                chapter = chapters[annotation["corpus"]][item["chapter_id"]]
                span = locate_span(item["quote"], chapter, exact=True)
                if span["status"] != "mapped":
                    raise ValueError(f"引用非唯一连续原文: {annotation['id']}: {span['status']}")
                evidence.append(item | span)
            groups.append(group | {"evidence": evidence})
        frozen.append(annotation | {"evidence_sets": groups})
    return frozen


def freeze():
    from audit_answer_scope_baseline import formal_collection

    manifest = verify_snapshot()
    info, rows = formal_collection(OUT / "snapshot/chroma_db/chroma.sqlite3",
                                   manifest["config"]["RAG_CHROMA_COLLECTION"])
    prepared = read(ROOT / "eval/experiments/lightweight_scheme/prepared.json")
    questions = {q["id"]: q | {"corpus": b["payload"]["corpus"]} for b in prepared["books"]
                 if b["size"] == 500 for q in b["questions"]}
    mappings, chapters = {}, {}
    for book in BOOKS:
        directory = OUT / "snapshot/processed/corpora" / book
        chapters[book] = {c["chapter_id"]: c for c in jsonl(directory / "chapters.jsonl")}
        mappings.update(build_sidecar({cid: r for cid, r in rows.items() if r["corpus_name"] == book},
                                      jsonl(directory / "chunks.jsonl"), chapters[book]))
    annotations = read(OUT / "annotations_hp_v2.json") + read(OUT / "annotations_ag_v2.json")
    frozen = validate_annotations(annotations, questions, chapters)
    plans_path = ROOT / "eval/experiments/query_safety/query_plans.json"
    plans = read(plans_path)
    if set(plans) != set(questions):
        raise ValueError("冻结查询计划与题目不一致")
    artifacts = {"sidecar.json": mappings, "gold_v2.json": frozen, "query_plans.json": plans,
                 "collection_info.json": info}
    freeze_path = OUT / "freeze_manifest.json"
    if freeze_path.exists():
        if any(read(OUT / name) != data for name, data in artifacts.items()):
            raise ValueError("禁止覆盖已经冻结的标注或映射")
        return
    for name, data in artifacts.items():
        write(OUT / name, data)
    write(freeze_path, {"version": 2, "questions": len(frozen), "annotation_policy": "回放前逐题核对原文，49题均为开发诊断题",
          "artifacts": {name: file_hash(OUT / name) for name in artifacts},
          "query_plan_source": str(plans_path.relative_to(ROOT)), "query_plan_source_sha256": file_hash(plans_path),
          "mapping_status": dict(Counter(m["status"] for m in mappings.values())),
          "answerability": dict(Counter(a["answerability"] for a in frozen))})
    print(read(freeze_path), flush=True)


def coverage(annotation, sidecar, ids):
    """组内证据取并集覆盖，组间取最佳完整替代；代理块不算精确gold。"""
    spans = [sidecar[cid] for cid in set(ids) if cid in sidecar and sidecar[cid]["status"] == "mapped"]
    values = []
    for group in annotation["evidence_sets"]:
        covered = total = 0
        for evidence in group["evidence"]:
            start, end = evidence["char_start"], evidence["char_end"]
            total += end - start
            intervals = sorted((max(start, span["char_start"]), min(end, span["char_end"])) for span in spans
                               if span["chapter_id"] == evidence["chapter_id"] and span["doc_id"] == evidence["doc_id"]
                               and span["char_start"] < end and span["char_end"] > start)
            cursor = start
            for left, right in intervals:
                covered += max(0, right - max(left, cursor))
                cursor = max(cursor, right)
        values.append(covered / total)
    return {"coverage": max(values), "any": any(v > 0 for v in values), "full": any(v >= 1 - 1e-12 for v in values)}


class CacheMiss(RuntimeError):
    pass


class NetworkForbidden(BaseException):
    """不被生产代码的异常回退吞掉，任何出网企图立即终止整个回放。"""


@contextmanager
def offline():
    import socket

    import httpx

    def blocked(*_args, **_kwargs):
        raise NetworkForbidden("本轮禁止网络请求")

    with patch.object(httpx.Client, "send", blocked), patch.object(httpx.AsyncClient, "send", blocked), \
         patch.object(socket.socket, "connect", blocked), patch.object(socket.socket, "connect_ex", blocked):
        yield


def strict_artifact_paths(processed, filename, corpus_names):
    from preprocessing.storage import sanitize_corpus_name

    if not corpus_names:
        raise ValueError("正式基线必须指定书籍，不允许全局processed回退")
    paths = [processed / "corpora" / sanitize_corpus_name(name) / filename for name in corpus_names]
    if any(not path.is_file() or not path.resolve().is_relative_to(processed.resolve()) for path in paths):
        raise ValueError("书籍processed缺失或越界，不允许全局回退")
    return paths


def rerank_from_cache(query, documents, model, scores, missing, cache_dir=None):
    from retrieval.reranking import _digest

    values = []
    absent = False
    for document in documents:
        key = _digest(model, query, document)
        value = scores.get(key)
        path = cache_dir / f"{key}.json" if cache_dir else None
        if value is None and path and path.is_file():
            try:
                cached = read(path)
                value = cached.get("score") if isinstance(cached, dict) else None
            except (json.JSONDecodeError, UnicodeDecodeError):
                value = None
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            absent = True
            missing[key] = {"model": model, "query": query, "document": document,
                            "query_chars": len(query), "document_chars": len(document)}
        else:
            scores[key] = value
        values.append(value)
    if absent:
        raise CacheMiss("rerank缺少有效缓存；该路停在重排输入，不生成降级的最终结果")
    return values


def frozen_vectors(plans):
    """按旧实验的原始批次复算键；绝不把另一条查询的向量借给当前查询。"""
    import numpy as np

    from qa.decomposition import _sub_retrieval_query
    from retrieval import query
    from retrieval.models import QuerySubQuestion

    source = ROOT / "eval/experiments/query_safety"
    vectors, provenance = {}, []
    for book in read(source / "prepared.json")["books"]:
        if book["size"] != 500:
            continue
        ordered = [plans[q["id"]]["plan"] for q in book["questions"]]
        texts = [p["retrieval_query"] for p in ordered]
        # 此处仅复原历史缓存输入；真正的子查询分析仍使用正式processed。
        with patch.object(query, "load_known_person_names", return_value=set(book["known_names"])):
            for plan in ordered:
                if plan["should_decompose"]:
                    texts.extend(query.analyze_query(_sub_retrieval_query(plan["original_query"], QuerySubQuestion(**sub)),
                                 corpus_names=[book["payload"]["corpus"]], use_llm_enrichment=False).retrieval_query
                                 for sub in plan["sub_questions"])
        key = digest(["https://api.siliconflow.cn/v1", "BAAI/bge-m3", texts])
        path = source / "vectors" / f"{key}.npz"
        if not path.is_file():
            provenance.append({"key": key, "corpus": book["payload"]["corpus"], "status": "missing", "texts": texts})
            continue
        with np.load(path, allow_pickle=False) as payload:
            batch = payload["vectors"]
        if batch.shape != (len(texts), 1024) or not np.isfinite(batch).all():
            raise ValueError("查询向量缓存维度或数值无效")
        vectors.update(zip(texts, batch.tolist(), strict=False))
        provenance.append({"key": key, "file_sha256": file_hash(path), "texts": texts, "status": "complete"})
    return vectors, provenance


def context_record(result):
    groups, blocks = [], []
    for item in result.chunks:
        meta = item.document.metadata
        groups.append([cid for cid in (meta.get("expanded_prev_chunk_id"), meta.get("chunk_id"),
                                       meta.get("expanded_next_chunk_id")) if cid])
        blocks.append(str(meta.get("expanded_context_text") or item.document.page_content))
    return {"context_groups": groups, "body_blocks": blocks, "context_text": result.context_text,
            "ranking": [{"id": item.document.metadata["chunk_id"], "distance": item.distance,
                         "base_score": item.base_score, "ranking_score": item.ranking_score,
                         "rerank_score": item.rerank_score} for item in result.chunks]}


def score_routes(annotation, sidecar, routes):
    stages = {}
    stage_names = list(dict.fromkeys(stage for route in routes for stage in route["stage_ids"]))
    for stage in stage_names:
        # 合并统计仅在各路都真正走到该阶段时成立。
        if all(stage in route["stage_ids"] for route in routes):
            stages[stage] = coverage(annotation, sidecar, [cid for r in routes for cid in r["stage_ids"][stage]])
    result = {"stages": stages}
    if all(route["valid"] for route in routes):
        groups = [group for r in routes for group in r["context_groups"]]
        blocks = [block for r in routes for block in r["body_blocks"]]
        result["expanded"] = coverage(annotation, sidecar, [cid for group in groups for cid in group])
        result["body_budgets"] = {}
        for budget in (4000, 8000):
            chosen, chars = [], 0
            for group, text in zip(groups, blocks, strict=False):
                if chars + len(text) > budget:
                    break
                chosen.extend(group)
                chars += len(text)
            result["body_budgets"][str(budget)] = coverage(annotation, sidecar, chosen) | {"chars": chars}
    return result


def replay(run):
    if run not in (1, 2):
        raise ValueError("本批仅允许首次回放及一次复现")
    manifest = verify_snapshot()
    verify_snapshot(production=True)
    frozen = read(OUT / "freeze_manifest.json")
    if any(file_hash(OUT / name) != value for name, value in frozen["artifacts"].items()):
        raise ValueError("冻结标注或计划发生变化")
    directory = OUT / "replays" / f"run_{run}"
    runtime_db = assert_isolated(directory / "chroma_db", OUT, manifest["source_paths"].values())
    if directory.exists():
        raise ValueError("回放目录已存在，禁止覆盖历史结果")
    processed = (OUT / "snapshot/processed").resolve()
    os.environ.update(manifest["config"])
    os.environ.update(RAG_CHROMA_DB_DIR=str(runtime_db), RAG_PROCESSED_DIR=str(processed),
                      ANONYMIZED_TELEMETRY="False", RAG_RERANK_CACHE_DIR=str(OUT / "unused_rerank_cache"),
                      RAG_QUERY_PREPROCESS_CACHE_DIR=str(OUT / "unused_query_cache"))
    # 路径必须在导入配置前固定；测试进程或交互进程中的旧常量不能混用。
    from core import config
    from qa.decomposition import _render_sub_result_block, _sub_retrieval_query
    from retrieval import query, ranking, vectorstore
    from retrieval.models import QueryPlan, QuerySubQuestion

    if Path(config.CHROMA_DB_DIR).resolve() != runtime_db or config.PROCESSED_DIR.resolve() != processed:
        raise ValueError("进程已导入其他环境的配置，请在新进程执行")
    if config.EMBEDDING_MODEL != "BAAI/bge-m3":
        raise ValueError("现有查询缓存只支持已冻结的BGE-M3")
    plans = read(OUT / "query_plans.json")
    annotations = read(OUT / "gold_v2.json")
    sidecar = read(OUT / "sidecar.json")
    missing_vectors, missing_pairs, scores = {}, {}, {}
    if run == 1:
        vectors, vector_provenance = frozen_vectors(plans)
        write(OUT / "query_vectors.json", vectors)
        write(OUT / "query_vector_provenance.json", vector_provenance)
    else:
        previous = read(OUT / "replays/run_1/results.json")
        if previous["script_sha256"] != file_hash(__file__):
            raise ValueError("回放代码已改变，不能声称同一版本复现")
        for name, value in previous["input_hashes"].items():
            if file_hash(OUT / name) != value:
                raise ValueError(f"复现输入已改变: {name}")
        vectors = read(OUT / "query_vectors.json")
        scores = read(OUT / "rerank_scores.json")

    class Encoder:
        def embed_query(self, text):
            if text not in vectors:
                missing_vectors[digest(text)] = {"text": text, "chars": len(text)}
                raise CacheMiss("query_embedding缺少精确输入缓存")
            return vectors[text]

    def cached_rerank(text, documents, *, model, **_kwargs):
        return rerank_from_cache(text, documents, model, scores, missing_pairs,
                                ROOT / "cache/rerank" if run == 1 else None)

    shutil.copytree(OUT / "snapshot/chroma_db", runtime_db)
    if tree_manifest(runtime_db) != manifest["files"]["chroma_db"]:
        raise ValueError("HNSW工作副本与快照不一致")
    records, trace = {}, []
    db = None
    with offline(), patch.object(vectorstore, "get_embedding_model", return_value=Encoder()), \
         patch.object(query, "_artifact_paths", side_effect=lambda filename, _fallback, names:
                      strict_artifact_paths(processed, filename, names)), \
         patch.object(ranking, "rerank_documents", side_effect=cached_rerank):
        try:
            db = vectorstore.load_vector_db(str(runtime_db))
            if ChromaRepository(db).count() != read(OUT / "collection_info.json")["sqlite_embedding_records"]:
                raise ValueError("集合总数与冻结快照不一致")
            collection_type = ChromaRepository(db).collection_type
            original_query, original_get = collection_type.query, collection_type.get

            def traced_query(self, *args, **kwargs):
                item = {"operation": "query", "request": {k: v for k, v in kwargs.items() if k != "query_embeddings"},
                        "query_embeddings_sha256": digest(kwargs.get("query_embeddings"))}
                trace.append(item)
                try:
                    response = original_query(self, *args, **kwargs)
                    item.update(ids=response["ids"], distances=response.get("distances"))
                    return response
                except Exception as exc:
                    item["error"] = type(exc).__name__
                    raise

            def traced_get(self, *args, **kwargs):
                item = {"operation": "get", "request": kwargs}
                trace.append(item)
                try:
                    response = original_get(self, *args, **kwargs)
                    item["ids"] = response["ids"]
                    return response
                except Exception as exc:
                    item["error"] = type(exc).__name__
                    raise

            with patch.object(collection_type, "query", traced_query), patch.object(collection_type, "get", traced_get):
                for annotation in annotations:
                    plan_data = plans[annotation["id"]]["plan"]
                    plan = QueryPlan(**(plan_data | {"sub_questions": [QuerySubQuestion(**s) for s in plan_data["sub_questions"]]}))
                    route_plans = [query.analyze_query(_sub_retrieval_query(plan.original_query, sub),
                                   corpus_names=[annotation["corpus"]], use_llm_enrichment=False)
                                   for sub in plan.sub_questions] if plan.should_decompose else [plan]
                    routes, sections = [], []
                    for index, route_plan in enumerate(route_plans):
                        trace.clear()
                        diagnostics = {}
                        route = {"plan": asdict(route_plan), "valid": False, "stage_ids": diagnostics}
                        try:
                            result = ranking.retrieve_context(db, route_plan.original_query, corpus_names=[annotation["corpus"]],
                                     query_plan=route_plan, top_k=min(config.DEFAULT_TOP_K, 4) if plan.should_decompose else config.DEFAULT_TOP_K,
                                     diagnostics=diagnostics)
                            if any("error" in call for call in trace):
                                raise CacheMiss("召回分支出现异常，结果无效")
                            route.update(context_record(result), valid=True)
                            sections.append(_render_sub_result_block(sub_question=plan.sub_questions[index], retrieval_result=result)
                                            if plan.should_decompose else result.context_text)
                        except CacheMiss as exc:
                            route["blocked_reason"] = str(exc)
                        route["retrieval_calls"] = list(trace)
                        routes.append(route)
                    valid = all(r["valid"] for r in routes)
                    records[annotation["id"]] = {"corpus": annotation["corpus"], "answerability": annotation["answerability"],
                          "valid": valid, "routes": routes, "context_text": "\n\n".join(sections) if valid else None,
                          "metrics": score_routes(annotation, sidecar, routes)}
                    print({"id": annotation["id"], "valid": valid, "routes": len(routes)}, flush=True)
        finally:
            vectorstore.close_vector_db(db)
    if run == 1:
        write(OUT / "rerank_scores.json", scores)
    write(directory / "missing_cache.json", {"embedding": missing_vectors, "rerank": missing_pairs})
    input_hashes = {name: file_hash(OUT / name) for name in
                    ("gold_v2.json", "sidecar.json", "query_plans.json", "query_vectors.json", "rerank_scores.json")}
    output = {"scope": "冻结主QueryPlan条件下的正式库HNSW检索回放；子查询按正式processed分析；不包含重新生成查询或答案",
              "script_sha256": file_hash(__file__),
              "snapshot_sha256": manifest["content_sha256"], "input_hashes": input_hashes,
              "config": manifest["config"], "query_prefix": config.BGE_QUERY_PREFIX,
              "max_distance": config.DEFAULT_MAX_DISTANCE, "new_api_calls": 0, "records": records,
              "valid_questions": sum(r["valid"] for r in records.values()),
              "missing_embedding_texts": len(missing_vectors), "missing_rerank_pairs": len(missing_pairs)}
    if run == 2:
        output["reproducible_records"] = digest(previous["records"]) == digest(records)
    verify_snapshot(production=True)
    verify_snapshot()
    output["production_and_snapshot_unchanged"] = True
    write(directory / "results.json", output)
    print({k: v for k, v in output.items() if k not in ("records", "config", "input_hashes")}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("snapshot", "freeze", "replay"), required=True)
    parser.add_argument("--run", type=int, default=1)
    args = parser.parse_args()
    if args.phase == "replay":
        replay(args.run)
    else:
        {"snapshot": snapshot, "freeze": freeze}[args.phase]()


if __name__ == "__main__":
    main()
