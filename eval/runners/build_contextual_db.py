"""把 LLM 富化产物前置拼进 embedding 文本,重建一个新库(块与 chunk_id 原样复用)。

要解决的问题
------------
``knowledge_base/service.py`` 的 ``_add_documents`` 是::

    texts = [doc.page_content for doc in documents]
    vector_db.add_texts(texts=texts, metadatas=metadatas, ids=ids)

**embedding 只编码正文,metadata 一个字都没进向量。** 于是富化产出
(``chapter_summary`` / ``persons`` / ``llm_relations`` …)对**召回零贡献** ——
它们只在排序阶段被 ``_summary_score`` / ``_metadata_score`` / ``_relation_score``
读到,而排序这块又能被 cross-encoder 重排替代。钱花在了最容易被替代的地方。

本脚本做 contextual embedding(Anthropic 那套 contextual retrieval):
把富化产物前置进 embedding 文本,让它们**在召回阶段也起作用**::

    【章节摘要】……
    【本章人物】弗农·德思礼、德思礼太太、达力
    【人物关系】德思礼太太—family—波特太太
    <正文>

好处:
1. 向量召回能"看到"摘要/人物/关系 —— 摘要的措辞往往比正文更接近提问方式;
2. ``where_document={"$contains": keyword}`` 那条关键词召回也会命中前置词;
3. 人物表(role index 块)本来就是独立块,继续作为普通块被检索。

为什么不用重跑富化
------------------
块本身(正文 / 坐标 / metadata / chunk_id)完全不动,只是**换一种文本去编码**。
所以可以直接从现有库里读回 metadata 重新 embedding —— 省掉 1~2 小时 LLM 富化,
而且 chunk_id 原样复用 ⇒ **gold_chunk_id 不需要重映射**。

用法::

    python eval/runners/build_contextual_db.py --corpus 哈利波特 \\
        --source-db chroma_db --target-db chroma_db_ctx
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from core.config import CHROMA_COLLECTION_NAME  # noqa: E402
from retrieval.config import COLLECTION_CONFIGURATION, COLLECTION_METADATA  # noqa: E402
from retrieval.metadata import coerce_string_list  # noqa: E402
from scripts.build_corpus_db import load_env  # noqa: E402 — 同时支持命令行和测试导入

WRITE_BATCH = 200
# 编码分片大小:比 embed_documents 的单批大得多,但足够小到"中断只丢一小片"。
# 每一片算完立刻落盘 ⇒ 撞限流被打断后重跑不用从头再烧额度。
EMBED_SLICE = 400
# 向量分片缓存目录(按语料+字段组合分片存 .npy)
EMBED_CACHE_DIR = ROOT / "cache" / "ctx_embed"


def relation_phrases(meta: dict) -> list[str]:
    """把 ``relations`` / ``llm_relations`` 归一成 ``A—类型—B`` 这样的短语。"""
    phrases: list[str] = []
    raw = meta.get("llm_relations") or meta.get("relations") or []
    if isinstance(raw, str):
        raw = coerce_string_list(raw)
    for item in raw[:8]:
        if isinstance(item, str):
            text = item.strip()
            # Chroma 会把关系字典展平成 key=value；先恢复必要字段再拼接。
            fields = dict(part.strip().split("=", 1) for part in text.split(";") if "=" in part)
            if fields.get("person_a") and fields.get("person_b"):
                item = fields
            else:
                if text:
                    phrases.append(text)
                continue
        if not isinstance(item, dict):
            continue
        left = str(item.get("person_a") or item.get("from") or "").strip()
        right = str(item.get("person_b") or item.get("to") or "").strip()
        kind = str(item.get("relation_type") or item.get("type") or "").strip()
        if left and right:
            phrases.append(f"{left}—{kind or '相关'}—{right}" if kind else f"{left}—{right}")
    return phrases


def clean_list(values, limit: int) -> list[str]:
    """metadata 里的列表常混进规则抽取的碎片(如 ``读女贞路`` / ``一路``)。

    只做轻量清洗:去空白、去重复、限制长度;不做语义过滤 —— 宁可少拼一点,
    也不要在 embedding 里塞进明显不是实体的短语。
    """
    seen: set[str] = set()
    cleaned: list[str] = []
    # 持久化列表是 "A | B"，直接遍历字符串会把人物名拆成单字。
    for value in coerce_string_list(values):
        text = str(value).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        cleaned.append(text)
        if len(cleaned) >= limit:
            break
    return cleaned


def build_header(meta: dict, fields: set[str], summary_chars: int) -> str:
    """构造前置的富化上下文;没有可用内容时返回空串(块就按原文编码)。"""
    parts: list[str] = []
    if "summary" in fields:
        summary = str(meta.get("chapter_summary") or "").strip()
        if summary:
            parts.append(f"【章节摘要】{summary[:summary_chars]}")
    if "persons" in fields:
        persons = clean_list(meta.get("persons"), 10)
        if persons:
            parts.append("【本章人物】" + "、".join(persons))
    if "locations" in fields:
        locations = clean_list(meta.get("locations"), 6)
        if locations:
            parts.append("【本章地点】" + "、".join(locations))
    if "keywords" in fields:
        keywords = clean_list(meta.get("keywords"), 10)
        if keywords:
            parts.append("【关键词】" + "、".join(keywords))
    if "relations" in fields:
        relations = relation_phrases(meta)
        if relations:
            parts.append("【人物关系】" + "；".join(relations))
    return "\n".join(parts)


def open_target(client, *, create: bool):
    """拿到目标库集合。

    **不能图省事用 ``delete_collection`` + ``create_collection``** —— 目标库是
    多语料共享的,那样会把先前建好的语料一起清掉。``upsert`` 才是对的。
    """
    try:
        return client.get_collection(CHROMA_COLLECTION_NAME)
    except Exception:  # noqa: BLE001 — 不存在才新建
        if not create:
            return None
        return client.create_collection(
            name=CHROMA_COLLECTION_NAME,
            metadata=dict(COLLECTION_METADATA),
            configuration=COLLECTION_CONFIGURATION,
        )


def corpus_already_built(target, corpus: str, ids: list[str]) -> bool:
    """目标库里这个语料的 chunk_id 是否已经齐了(幂等重跑/断点续传的判据)。"""
    if target is None:
        return False
    got = target.get(where={"corpus_name": corpus}, include=[]) or {}
    existing = set(got.get("ids") or [])
    return bool(existing) and set(ids).issubset(existing)


def slice_digest(corpus: str, fields: set[str], summary_chars: int, ids: list[str],
                 texts: list[str], model: str) -> str:
    """分片缓存绑定实际编码文本和模型，修复头部后不能复用旧向量。"""
    key = json.dumps(
        {
            "corpus": corpus,
            "fields": sorted(fields),
            "summary_chars": summary_chars,
            "ids": hashlib.sha1("|".join(ids).encode("utf-8")).hexdigest(),
            "n": len(ids),
            "texts": hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode("utf-8")).hexdigest(),
            "model": model,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def embed_with_slice_cache(embedder, texts: list[str], digest: str) -> list[list[float]]:
    """分片编码 + 分片落盘,使中断后可续跑。

    ``embed_documents`` 对同一输入返回顺序稳定,所以按 ``[start, start+EMBED_SLICE)``
    切片缓存是安全的。命中缓存则一个请求都不发 —— 限流环境下这点很关键。
    """
    import numpy as np  # noqa: PLC0415 — chromadb 已带 numpy,这里按需导入

    EMBED_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    vectors: list[list[float]] = []
    hits = 0
    total_slices = (len(texts) + EMBED_SLICE - 1) // EMBED_SLICE
    for slice_index, start in enumerate(range(0, len(texts), EMBED_SLICE)):
        stop = start + EMBED_SLICE
        cache_file = EMBED_CACHE_DIR / f"{digest}.{slice_index:04d}.npy"
        if cache_file.exists():
            vectors.extend(np.load(cache_file).tolist())
            hits += 1
            continue
        print(f"  编码分片 {slice_index + 1}/{total_slices} "
              f"(块 {start}-{min(stop, len(texts))}/{len(texts)}) ...", flush=True)
        part = embedder.embed_documents(texts[start:stop])
        np.save(cache_file, np.asarray(part, dtype="float32"))
        vectors.extend(part)
    print(f"  分片缓存命中 {hits}/{total_slices} 片")
    return vectors


def main() -> int:
    parser = argparse.ArgumentParser(description="富化产物进 embedding 的重建(不动富化缓存)")
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--source-db", default="chroma_db")
    parser.add_argument("--target-db", required=True)
    parser.add_argument("--fields", default="summary,persons,relations",
                        help="要前置进 embedding 的字段,逗号分隔: "
                             "summary,persons,locations,keywords,relations")
    parser.add_argument("--summary-chars", type=int, default=150,
                        help="摘要截断长度(默认 150;摘要太长会稀释正文的权重)")
    parser.add_argument("--provider", default="env", help="环境来源(默认根 .env)")
    parser.add_argument("--force", action="store_true",
                        help="目标库已有该语料时也重建(默认跳过,便于批处理续跑)")
    parser.add_argument("--no-cache", action="store_true", help="忽略分片向量缓存")
    parser.add_argument("--reuse-embeddings", action="store_true",
                        help="**零成本模式**:直接复用源库向量,只改写 documents 文本。"
                             "用来单独隔离「关键词召回($contains)能不能用上富化」这一个变量 —— "
                             "因为向量没变,所以向量那条召回路径与源库完全等价。")
    args = parser.parse_args()

    load_env(provider=args.provider)

    import chromadb  # noqa: PLC0415

    fields = {part.strip() for part in args.fields.split(",") if part.strip()}

    print(f"源库   : {args.source_db}")
    print(f"目标库 : {args.target_db}")
    print(f"语料   : {args.corpus}")
    print(f"前置字段: {sorted(fields)}（摘要截断 {args.summary_chars} 字）")

    source_client = chromadb.PersistentClient(path=str(args.source_db))
    source = source_client.get_collection(CHROMA_COLLECTION_NAME)
    include = ["documents", "metadatas"]
    if args.reuse_embeddings:
        include.append("embeddings")
    payload = source.get(where={"corpus_name": args.corpus}, include=include)
    ids = payload.get("ids") or []
    documents = payload.get("documents") or []
    metadatas = payload.get("metadatas") or []
    source_vectors = payload.get("embeddings") if args.reuse_embeddings else None
    if not ids:
        print(f"❌ 源库里没有 corpus={args.corpus} 的块")
        return 2
    # 按 chunk_id 排序 ⇒ 同一语料每次跑的顺序一致,分片缓存才对得上
    order = sorted(range(len(ids)), key=lambda i: ids[i])
    ids = [ids[i] for i in order]
    documents = [documents[i] for i in order]
    metadatas = [metadatas[i] for i in order]
    if source_vectors is not None:
        source_vectors = [source_vectors[i] for i in order]
    print(f"读回 {len(ids):,} 个块")

    target_client = chromadb.PersistentClient(path=str(args.target_db))
    target = open_target(target_client, create=False)
    if not args.force and corpus_already_built(target, args.corpus, ids):
        print(f"⏭  目标库已有该语料 {len(ids):,} 块,跳过(--force 可强制重建)")
        return 0

    texts: list[str] = []
    with_header = 0
    for document, meta in zip(documents, metadatas, strict=False):
        body = document or ""
        header = build_header(meta or {}, fields, args.summary_chars)
        if header:
            with_header += 1
            texts.append(f"{header}\n{body}")
        else:
            texts.append(body)
    print(f"其中 {with_header:,}/{len(texts):,} 个块带上了富化前置"
          f"（{with_header / max(1, len(texts)) * 100:.0f}%）")

    if args.reuse_embeddings:
        print("复用源库向量（零 embedding 开销）—— 只隔离「文档文本」这一个变量")
        vectors = [list(map(float, vec)) for vec in (source_vectors or [])]
        if len(vectors) != len(ids):
            print(f"❌ 源库向量数 {len(vectors)} 与块数 {len(ids)} 不一致")
            return 3
    else:
        print("编码中 ...")
        from retrieval.embedding import get_embedding_model  # noqa: PLC0415

        embedder = get_embedding_model()
        if args.no_cache:
            vectors = embedder.embed_documents(texts)
        else:
            digest = slice_digest(args.corpus, fields, args.summary_chars, ids, texts, embedder.model)
            vectors = embed_with_slice_cache(embedder, texts, digest)
    print(f"编码完成:{len(vectors)} 个向量,维度 {len(vectors[0]) if vectors else 0}")

    target = open_target(target_client, create=True)
    for start in range(0, len(ids), WRITE_BATCH):
        stop = start + WRITE_BATCH
        # upsert:同一语料重跑时按 chunk_id 覆盖,不会写重。
        target.upsert(
            ids=ids[start:stop],
            embeddings=vectors[start:stop],
            # 存**带前置的文本**:这样 ``where_document={"$contains": ...}`` 那条
            # 关键词召回也能命中摘要/人物名,而不是只有向量那条受益。
            documents=texts[start:stop],
            metadatas=metadatas[start:stop],
        )
    print()
    print("=" * 66)
    print(f"✅ {args.corpus} 写入完成;目标库现有 {target.count():,} 个块 → {args.target_db}")
    print("   chunk_id 与源库完全一致 ⇒ gold_chunk_id 可直接复用,无需重映射")
    print("=" * 66)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
