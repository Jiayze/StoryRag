"""从已有预处理产物建立独立的 late chunking 试验库，不调用 LLM 或远程 API。"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if TYPE_CHECKING:
    from preprocessing.schema import PreprocessingResult


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用本地缓存权重建立独立的 late chunking 试验库")
    parser.add_argument("--corpus", required=True, help="已有 processed/corpora 下的语料名称")
    parser.add_argument("--chapters", type=int, default=1, help="选取前 N 个有正文 chunk 的章节，默认 1")
    parser.add_argument("--db-path", default="chroma_db_late_trial", help="独立试验库目录，必须为空或不存在")
    parser.add_argument("--processed-dir", default="processed", help="已有预处理产物目录")
    parser.add_argument("--question", help="可选：建库后执行一次纯向量检索，打印 chunk ID 和余弦距离")
    args = parser.parse_args()
    if args.chapters < 1:
        parser.error("--chapters 必须大于 0")
    return args


def project_path(value: str) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else ROOT / path).resolve()


def validate_target(target: Path, main_db: Path) -> None:
    """保护主库，并避免重建流程覆盖任何已有非空目录。"""
    for protected in (ROOT / "chroma_db", main_db):
        protected = protected.resolve()
        if target == protected or protected in target.parents:
            raise ValueError(f"试验库不能位于现有主库目录：{protected}")
    # 非 Windows 重建使用临时目录及备份目录，也要防止覆盖其中的已有内容。
    for candidate in (target, target.with_name(f"{target.name}_tmp"), target.with_name(f"{target.name}_bak")):
        if candidate.exists() and (not candidate.is_dir() or any(candidate.iterdir())):
            raise ValueError(f"试验库及其临时目录必须为空或不存在：{candidate}")


def select_chapters(result: PreprocessingResult, count: int) -> PreprocessingResult:
    """只保留选中章节及其原文 chunk，合成角色索引不参与这次试验。"""
    ordinary = [chunk for chunk in result.chunks if not chunk.metadata.get("is_synthetic_role_index")]
    chunk_chapters = {chunk.chapter_id for chunk in ordinary}
    chapters = [chapter for chapter in result.chapters if chapter.chapter_id in chunk_chapters][:count]
    selected_ids = {chapter.chapter_id for chapter in chapters}
    chunks = [chunk for chunk in ordinary if chunk.chapter_id in selected_ids]
    if not chunks:
        raise ValueError("所选语料中没有可用的正文 chunk")
    doc_ids = {chapter.doc_id for chapter in chapters}
    return replace(
        result,
        documents=[document for document in result.documents if document.doc_id in doc_ids],
        chapters=chapters,
        chunks=chunks,
        relations=[],
        volumes=[volume for volume in result.volumes if volume.get("doc_id") in doc_ids],
    )


def main() -> int:
    args = parse_args()
    from env_loader import load_project_env

    load_project_env()
    # 仅覆盖本进程配置；不修改 .env，也不允许下载权重。
    os.environ["RAG_EMBEDDING_MODE"] = "late_chunking"
    os.environ.setdefault("RAG_LATE_CHUNKING_MODEL", "BAAI/bge-m3")
    os.environ.setdefault("RAG_LATE_CHUNKING_CACHE_DIR", str(ROOT / "cache" / "hf" / "hub"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    from knowledge_base.service import artifact_to_document, rebuild_vector_db
    from preprocessing.storage import load_corpus_result, sanitize_corpus_name
    from retrieval.vectorstore import close_vector_db, embed_query_once

    target = project_path(args.db_path)
    main_db = project_path(os.getenv("RAG_CHROMA_DB_DIR", "chroma_db"))
    validate_target(target, main_db)
    processed = project_path(args.processed_dir)
    corpus_dir = processed / "corpora" / sanitize_corpus_name(args.corpus)
    # 加载器会确保 processed 存在；提前检查，保证缺失时也不会新建预处理目录。
    if not processed.is_dir() or not corpus_dir.is_dir():
        raise FileNotFoundError(f"未找到已有预处理语料：{corpus_dir}")
    result = load_corpus_result(args.corpus, processed)
    if result is None:
        raise FileNotFoundError(f"未找到已有预处理语料：{corpus_dir}")
    trial = select_chapters(result, args.chapters)
    documents = [artifact_to_document(chunk) for chunk in trial.chunks]
    print(f"语料：{args.corpus}；章节：{len(trial.chapters)}；正文 chunk：{len(documents)}", flush=True)
    print(f"本地模型：{os.environ['RAG_LATE_CHUNKING_MODEL']}；试验库：{target}", flush=True)
    vector_db = None
    try:
        vector_db = rebuild_vector_db(documents, db_path=str(target), preprocessing_result=trial)
        from storage.vector_repo import ChromaRepository
        print(f"建库完成：{ChromaRepository(vector_db).count()} 个向量", flush=True)
        if args.question:
            embedding = embed_query_once(vector_db, args.question)
            hits = ChromaRepository(vector_db).query(
                query_embeddings=[embedding], n_results=min(5, len(documents)), include=["distances"]
            )
            print(f"问题：{args.question}")
            for chunk_id, distance in zip(hits["ids"][0], hits["distances"][0], strict=True):
                print(f"{chunk_id}\tcosine_distance={distance:.6f}")
    finally:
        close_vector_db(vector_db)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
