"""只读核对正式库与轻量实验的差异，不创建 Chroma 客户端或请求服务。"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "eval/experiments/answer_scope_pilot"
FROZEN = ROOT / "eval/experiments/lightweight_scheme/prepared.json"
BOOKS = ("哈利波特", "美国众神")
# 仅读取和输出与本次比较有关的白名单配置，凭证不进入报告。
DEFAULTS = {
    "RAG_CHROMA_DB_DIR": "chroma_db", "RAG_CHROMA_COLLECTION": "langchain",
    "RAG_PROCESSED_DIR": "processed", "RAG_DOC_DIR": "docs",
    "RAG_EMBEDDING_MODEL": "BAAI/bge-m3", "RAG_PREPROCESS_CHUNK_SIZE": "800",
    "RAG_PREPROCESS_CHUNK_OVERLAP": "120", "RAG_PREPROCESS_USE_DEEPSEEK": "false",
    "RAG_QUERY_PREPROCESS_USE_DEEPSEEK": "true", "RAG_TOP_K": "3",
    "RAG_FETCH_K": "40", "RAG_KEYWORD_FETCH_K": "8", "RAG_MAX_KEYWORDS": "6",
    "RAG_DENSE_WEIGHT": "0.55", "RAG_LEXICAL_WEIGHT": "0.20",
    "RAG_METADATA_WEIGHT": "0.15", "RAG_SUMMARY_WEIGHT": "0.10",
    "RAG_RELATION_WEIGHT": "0.12", "RAG_POSITION_WEIGHT": "0.0",
    "RAG_MIN_HYBRID_SCORE": "0.08", "RAG_EXACT_KEYWORD_FIRST": "false",
    "RAG_RERANK_ENABLED": "false", "RAG_RERANK_WEIGHT": "0.0",
    "RAG_RERANK_TOP_N": "40", "RAG_RERANK_FUSION": "blend",
    "RAG_RERANK_MODEL": "BAAI/bge-reranker-v2-m3", "RAG_KNOWN_PERSON_MIN_FREQ": "3",
}
FIELDS = ("chapter_summary", "persons", "chapter_persons", "llm_relations", "relations", "llm_enriched")
DB_KEYS = (*FIELDS, "chroma:document", "corpus_name", "doc_id", "chapter_id", "chunk_id",
           "char_start", "char_end", "is_synthetic_role_index")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def configuration():
    values = dict(DEFAULTS)
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() in values:
            values[key.strip()] = value.strip().strip('"').strip("'")
    return {key: os.environ.get(key, value) for key, value in values.items()}


def project_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def nonempty(value):
    return value not in (None, "", "[]", "{}", False)


def field_counts(records):
    return {key: sum(nonempty(record.get(key)) for record in records) for key in FIELDS}


def alignment(records, chapters):
    found = span_match = 0
    for row in records:
        chapter = chapters[row["chapter_id"]]
        text = "".join(row["text"].split())
        found += bool(text) and text in "".join(chapter["text"].split())
        start = row["char_start"] - chapter["char_start"]
        end = row["char_end"] - chapter["char_start"]
        span_match += 0 <= start <= end <= len(chapter["text"]) and text == "".join(chapter["text"][start:end].split())
    return {"body_in_chapter_ignoring_whitespace": found, "stored_span_matches_body": span_match,
            "total_body_chunks": len(records)}


def formal_collection(path, collection_name):
    # mode=ro 禁止 SQLite 写入；不调用可能启动维护任务的 Chroma 客户端。
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        connection.row_factory = sqlite3.Row
        row = dict(connection.execute("SELECT * FROM collections WHERE name=?", (collection_name,)).fetchone())
        schema = json.loads(row["schema_str"])
        index = schema["keys"]["#embedding"]["float_list"]["vector_index"]["config"]
        records = defaultdict(dict)
        placeholders = ",".join("?" for _ in DB_KEYS)
        query = f"""SELECT e.embedding_id, m.key, m.string_value, m.int_value, m.float_value, m.bool_value
                    FROM embeddings e JOIN segments s ON s.id=e.segment_id
                    JOIN embedding_metadata m ON m.id=e.id
                    WHERE s.collection=? AND m.key IN ({placeholders})"""
        for record in connection.execute(query, (row["id"], *DB_KEYS)):
            records[record["embedding_id"]][record["key"]] = next((v for v in tuple(record)[2:] if v is not None), None)
        metadata = connection.execute(
            "SELECT str_value FROM collection_metadata WHERE collection_id=? AND key='embedding_model'", (row["id"],)
        ).fetchone()
        count = connection.execute("SELECT count(*) FROM embeddings e JOIN segments s ON s.id=e.segment_id WHERE s.collection=?",
                                   (row["id"],)).fetchone()[0]
        info = {"collection_name": row["name"], "dimension": row["dimension"], "sqlite_embedding_records": count,
                "embedding_model_label": metadata[0] if metadata else None,
                "space": index["space"], "hnsw": index["hnsw"],
                "logical_documents": len({r["doc_id"] for r in records.values()}),
                "corpus_chunk_counts": dict(Counter(r["corpus_name"] for r in records.values()))}
        assert len(records) == count
        return info, records


def audit_book(name, records, prepared, config):
    directory = project_path(config["RAG_PROCESSED_DIR"]) / "corpora" / name
    documents = read_jsonl(directory / "documents.jsonl")
    chunks = read_jsonl(directory / "chunks.jsonl")
    chapters = {c["chapter_id"]: c for c in read_jsonl(directory / "chapters.jsonl")}
    relations = read_jsonl(directory / "relations.jsonl")
    stored = {key: row for key, row in records.items() if row["corpus_name"] == name}
    body = {key: row for key, row in stored.items() if not row.get("is_synthetic_role_index")}
    artifact = {c["chunk_id"]: c for c in chunks}
    relation_ids = {cid for r in relations for cid in r.get("evidence_chunk_ids", [])}
    person_counts = Counter(p.strip() for c in chunks for p in c.get("metadata", {}).get("persons", [])
                            if isinstance(p, str) and len(p.strip()) >= 2)
    rows = [row | {"text": row["chroma:document"]} for row in body.values()]
    lengths = [len(row["text"]) for row in rows]
    frozen = []
    for book in prepared["books"]:
        payload = book["payload"]
        if payload["corpus"] != name:
            continue
        texts = dict(zip(payload["ids"], payload["documents"], strict=False))
        metas = dict(zip(payload["ids"], payload["metadatas"], strict=False))
        frozen_rows = [meta | {"text": text} for meta, text in zip(payload["metadatas"], payload["documents"], strict=False)]
        shared = set(body) & set(texts)
        frozen.append({"size": book["size"], "overlap": book["overlap"], "chunks": len(texts),
                       "shared_ids_with_formal_body": len(shared),
                       "shared_id_exact_body_match": sum(body[cid]["chroma:document"] == texts[cid] for cid in shared),
                       "shared_id_equal_char_spans": sum((body[cid]["char_start"], body[cid]["char_end"]) ==
                           (metas[cid]["char_start"], metas[cid]["char_end"]) for cid in shared),
                       "shared_id_equal_summary": sum(body[cid].get("chapter_summary") == metas[cid].get("chapter_summary") for cid in shared),
                       "metadata_nonempty_counts": field_counts(payload["metadatas"]),
                       "rule_known_names": len(book["known_names"]),
                       "old_relation_evidence_ids_in_payload": len(relation_ids & set(texts)),
                       "alignment": alignment(frozen_rows, chapters)})
    builds = []
    for document in documents:
        meta = document["metadata"]
        source = project_path(config["RAG_DOC_DIR"]) / document["relative_path"]
        builds.append({"doc_id": document["doc_id"], "relative_path": document["relative_path"],
                       **{k: meta.get(k) for k in ("chunk_size", "chunk_overlap", "llm_enrichment", "llm_model", "pipeline_version")},
                       # 旧清单的raw_sha1对解码后的UTF-8文本计算，并非原始文件字节。
                       "decoded_source_sha1_matches_manifest": hashlib.sha1(source.read_text(
                           encoding=document["encoding"]).encode("utf-8")).hexdigest() == document["raw_sha1"],
                       "source_file_sha256": sha256(source)})
    return {"corpus": name, "stored_chunks": len(stored), "stored_body_chunks": len(body),
            "stored_synthetic_chunks": len(stored) - len(body), "processed_chunks": len(chunks),
            "formal_ids_equal_processed_ids": set(stored) == set(artifact),
            "formal_text_equal_processed_text": sum(row["chroma:document"] == artifact[cid]["text"] for cid, row in stored.items()),
            "body_length": {"min": min(lengths), "median": statistics.median(lengths), "max": max(lengths)},
            "formal_body_metadata_nonempty_counts": field_counts(body.values()),
            "body_alignment": alignment(rows, chapters), "build_metadata": builds,
            "relations": {"rows": len(relations), "evidence_chunk_ids": len(relation_ids),
                          "evidence_ids_in_formal_body": len(relation_ids & set(body))},
            "persons_before_name_filter": {"unique": len(person_counts), "at_min_frequency": sum(
                count >= int(config["RAG_KNOWN_PERSON_MIN_FREQ"]) for count in person_counts.values())},
            "artifact_sha256": {file: sha256(directory / file) for file in
                                ("documents.jsonl", "chapters.jsonl", "chunks.jsonl", "relations.jsonl", "manifest.json")},
            "frozen_variants": frozen}


def render(result):
    formal = result["formal_collection"]
    config = result["configuration"]
    lines = ["# 正式应用与轻量实验基线差异审计", "", f"时间：{result['timestamp']}。只读本地产物审计，无服务请求，无正式 Chroma 客户端。", "",
             f"正式集合 `{formal['collection_name']}` 的 SQLite 中有 {formal['sqlite_embedding_records']} 条块记录、"
             f"{formal['logical_documents']} 个源文档、{len(formal['corpus_chunk_counts'])} 部作品。"
             "这里是持久化元数据计数，未打开 HNSW 验证其实际检索结果。", "",
             "|作品|正式正文块|合成角色块|旧构建参数|冻结500/80正文块|500/80同ID同正文|", "|---|---:|---:|---|---:|---:|"]
    for book in result["books"]:
        build = book["build_metadata"][0]
        frozen = next(v for v in book["frozen_variants"] if v["size"] == 500)
        lines.append(f"|{book['corpus']}|{book['stored_body_chunks']}|{book['stored_synthetic_chunks']}|"
                     f"{build['chunk_size']}/{build['chunk_overlap']}|{frozen['chunks']}|{frozen['shared_id_exact_body_match']}|")
    lines += ["", "## 已确认的差异", "",
              f"1. 当前新进程配置为{config['RAG_PREPROCESS_CHUNK_SIZE']}/{config['RAG_PREPROCESS_CHUNK_OVERLAP']}，"
              f"文档LLM开关={config['RAG_PREPROCESS_USE_DEEPSEEK']}，但现存块和processed产物没有自动迁移；两书构建元数据都记录了LLM富化。"
              "正式块与processed正文逐条比较结果见JSON，参数归属依据构建记录及正文核对，不靠当前.env推断。",
              "2. 正式路径仍从processed的chunks.jsonl读取persons，经频次和姓名规则形成known names；从relations.jsonl按evidence_chunk_ids建立关系索引。"
              "指定作品时优先使用corpora下产物，未指定或不存在时回退到全局文件。"
              "本审计的persons计数是姓名规则过滤之前，不能冒充实际known names数量。",
              "3. 实验local_features将known names替换为本次规则处理的章节人物集合，并把关系索引置空；正式路径没有这两项替换。"
              "实验仍保留规则persons、关键词与截取型summary，所以文档LLM关闭不等于没有预处理。",
              "4. 正式基础排序读取persons、chapter_persons、chapter_summary及关系索引；即使最终重排权重为1，"
              f"基础分仍可影响进入top-{config['RAG_RERANK_TOP_N']}重排的候选。"
              "存量字段是否改善或损害具体题目的候选，需要实际分阶段对照。",
              "5. 冻结实验使用每书独立集合，排除了合成角色块，并将密集及关键词约束的向量排序改成全量精确余弦；过滤仍通过独立Chroma集合执行。"
              "正式路径调用持久化Chroma近邻检索，现存库也包含其它作品。指定作品过滤可限制范围，不能因此认定其结果与实验一致。",
              f"6. 正式持久化schema记录space={formal['space']}，dimension={formal['dimension']}，HNSW参数为`"
              f"{json.dumps(formal['hnsw'], ensure_ascii=False)}`。embedding_model标签为{formal['embedding_model_label']}。"
              "标签和维度一致不能证明存量向量与本轮服务向量数值相同。", ""]
    for book in result["books"]:
        fields, align = book["formal_body_metadata_nonempty_counts"], book["body_alignment"]
        lines += [f"- {book['corpus']}：正式正文{book['stored_body_chunks']}块，llm_enriched={fields['llm_enriched']}，"
                  f"summary={fields['chapter_summary']}，persons={fields['persons']}，llm_relations={fields['llm_relations']}；"
                  f"关系索引{book['relations']['rows']}条关系、覆盖{book['relations']['evidence_ids_in_formal_body']}个正式正文块。"
                  f"忽略空白后正文可在所属章定位：{align['body_in_chapter_ignoring_whitespace']}/{align['total_body_chunks']}；"
                  f"现存char_start/end精确对应正文：{align['stored_span_matches_body']}/{align['total_body_chunks']}。"]
    lines += ["", "## 可能影响与尚未验证", "",
              "- 旧字段、合成角色块、美国众神的不同分块、HNSW近似排序及正文坐标差异都可能影响召回、重排入池或证据定位；本次没有测定各自影响方向和幅度。",
              "- 固定上下文的回答提示试验只能比较回答层；不能把其得分写成正式应用端到端得分。",
              "- 后续须在正式库的隔离副本上冻结查询和预算，对比实际HNSW候选、重排输入、过滤结果、top-k、邻块及回答上下文，才能确认差异。"
              "同时改变旧字段和分块会混淆原因，应单独控制；本次未创建该副本、未启动此对照。",
              "- 本审计读取磁盘配置及当前审计进程的环境覆盖；不能确认另一个已运行桌面进程是否仍持有旧设置。", "",
              "## 完整性与复现", "",
              f"正式SQLite SHA-256前后相同：`{result['sqlite_unchanged']}`；值：`{result['sqlite_sha256_before']}`。",
              f"与轻量实验保存的旧式数据库指纹相同：`{result['matches_frozen_formal_hash']}`。"
              "该旧式指纹是hex正文经过JSON序列化后的SHA-256，与直接文件SHA-256口径不同。",
              "审计脚本只写本报告及runtime_audit.json。JSON含安全配置白名单、字段统计、正文比对、冻结产物及代码指纹。"
              "不记录任何API凭证，不反序列化HNSW pickle。", "",
              "代码依据：retrieval/query.py（产物选择与人物/关系索引），retrieval/ranking.py（基础分和重排入池），"
              "retrieval/vectorstore.py（正式向量查询），eval/runners/evaluate_lightweight_scheme.py（local_features及正文产物），"
              "eval/runners/evaluate_retrieval_followup.py（exact_search_for）。", ""]
    return "\n".join(lines)


def main():
    config = configuration()
    database = project_path(config["RAG_CHROMA_DB_DIR"]) / "chroma.sqlite3"
    before = sha256(database)
    prepared = json.loads(FROZEN.read_text(encoding="utf-8"))
    formal, records = formal_collection(database, config["RAG_CHROMA_COLLECTION"])
    result = {"timestamp": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(), "configuration": config,
              "formal_collection": formal, "frozen_prepared_sha256": sha256(FROZEN),
              "books": [audit_book(name, records, prepared, config) for name in BOOKS],
              "sqlite_sha256_before": before, "sqlite_sha256_after": sha256(database),
              "source_sha256": {name: sha256(ROOT / name) for name in (
                  "retrieval/query.py", "retrieval/ranking.py", "retrieval/vectorstore.py",
                  "eval/runners/evaluate_lightweight_scheme.py", "eval/runners/evaluate_retrieval_followup.py")}}
    result["sqlite_unchanged"] = before == result["sqlite_sha256_after"]
    # 沿用旧实验digest的JSON序列化口径，只用于确认其引用的正式库未发生变化。
    old_hash = hashlib.sha256(json.dumps(database.read_bytes().hex(), ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    result["matches_frozen_formal_hash"] = old_hash == prepared["formal_db_hash"]
    assert result["sqlite_unchanged"], "审计期间正式SQLite发生变化，不能输出稳定快照结论"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "runtime_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "runtime_audit.md").write_text(render(result), encoding="utf-8")
    print(json.dumps({"sqlite_unchanged": result["sqlite_unchanged"], "formal_chunks": formal["sqlite_embedding_records"],
                      "reports": [str(OUT / "runtime_audit.json"), str(OUT / "runtime_audit.md")]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
