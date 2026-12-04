from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from threading import Event

from core import get_logger, raise_if_cancelled
from core.config import (
    CHAPTER_SUMMARY_LENGTH,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    KEYWORD_LIMIT,
    PREPROCESS_CONCURRENCY,
)
from core.text import sha1_hex as _sha1_hex, stable_id as _stable_id

from .chunker import (
    _is_placeholder_chunk as _is_placeholder_chunk,
    _link_adjacent_chunks,
    _locate_chunk_start,
    _split_text as _split_chunks,
)
from .enrichment import build_enricher, merge_keywords, merge_metadata
from .extractors import (
    EntityLexicon,
    _build_entity_lexicon,
    _build_relations,
    _build_summary,
    _extract_keywords,
    _extract_metadata,
    _extract_persons as _extract_persons,
    _looks_like_high_confidence_person as _looks_like_high_confidence_person,
    _normalize_person_candidate as _normalize_person_candidate,
)
from .loader import (
    LoadedText,
    _common_base_dir,
    _infer_corpus_name,
    _is_chapter_heading as _is_chapter_heading,
    _load_text,
    _normalize_text as _normalize_text,
    _read_text_with_fallback as _read_text_with_fallback,
    _split_into_chapters,
)
from .role_index import rebuild_role_indexes
from .schema import ChapterArtifact, ChunkArtifact, PreprocessingResult, SourceDocumentArtifact

logger = get_logger(__name__)


PIPELINE_VERSION = "heavy-preprocess-v8"
VOLUME_PATTERN = re.compile(r"第\s*([0-9零〇一二两三四五六七八九十百]+)\s*([卷册部])")
CN_NUMERAL_MAP = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}

def _split_text(text: str) -> list[str]:
    return _split_chunks(text, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)


def preprocess_files(
    file_paths: list[Path],
    base_dir: Path | None = None,
    *,
    volume_metadata_by_relative_path: dict[str, dict[str, object]] | None = None,
    use_llm_enrichment: bool | None = None,
    llm_model: str | None = None,
    progress_callback: Callable[[int, str], None] | None = None,
    progress_start: int = 0,
    progress_end: int = 80,
    cancel_event: Event | None = None,
    aliases_by_corpus: dict[str, list[dict[str, str]]] | None = None,
    include_role_indexes: bool = True,
) -> PreprocessingResult:
    if not file_paths:
        raise ValueError("No text files were provided for preprocessing.")

    base_dir = (base_dir or _common_base_dir(file_paths)).resolve()
    documents: list[SourceDocumentArtifact] = []
    chapters: list[ChapterArtifact] = []
    chunks: list[ChunkArtifact] = []
    lexicons: dict[str, EntityLexicon] = {}
    effective_cancel_event = cancel_event or Event()
    enricher = build_enricher(
        enabled=use_llm_enrichment,
        model=llm_model,
        cancel_event=effective_cancel_event,
    )
    logger.info(
        "Preprocessing started: "
        f"documents={len(file_paths)}, llm_enrichment={'on' if enricher else 'off'}."
    )
    _emit_progress(progress_callback, progress_start, f"开始预处理 {len(file_paths)} 个文档")

    volume_metadata_by_relative_path = volume_metadata_by_relative_path or {}
    next_volume_index_by_corpus: dict[str, int] = defaultdict(lambda: 1)

    for doc_number, path in enumerate(file_paths, start=1):
        raise_if_cancelled(effective_cancel_event)
        logger.info(f"Loading document {doc_number}/{len(file_paths)}: {path.name}")
        doc_start, doc_end = _progress_slice(progress_start, progress_end, doc_number - 1, len(file_paths))
        _emit_progress(progress_callback, doc_start, f"正在读取文档 {doc_number}/{len(file_paths)}：{path.name}")
        loaded = _load_text(path, base_dir=base_dir)
        corpus_name = _infer_corpus_name(loaded.relative_path)
        lexicon = _build_entity_lexicon(loaded.normalized_text, (aliases_by_corpus or {}).get(corpus_name))
        doc_id = _stable_id("doc", loaded.relative_path, loaded.normalized_sha1)
        lexicons[doc_id] = lexicon
        configured_volume = volume_metadata_by_relative_path.get(loaded.relative_path) or {}
        try:
            volume_index = int(configured_volume.get("volume_index"))
        except (TypeError, ValueError):
            volume_index = next_volume_index_by_corpus[corpus_name]
        next_volume_index_by_corpus[corpus_name] = max(next_volume_index_by_corpus[corpus_name], volume_index + 1)
        file_volume = _file_volume_metadata(
            loaded.path.name,
            volume_index=volume_index,
            volume_id=str(configured_volume.get("volume_id") or doc_id),
        )

        doc_chapters = _split_into_chapters(loaded)
        logger.info(
            f"Parsed document {path.name}: chars={len(loaded.normalized_text)}, chapters={len(doc_chapters)}."
        )
        doc_chunks = _chunk_document(
            loaded,
            doc_id=doc_id,
            chapters=doc_chapters,
            lexicon=lexicon,
            enricher=enricher,
            progress_callback=progress_callback,
            progress_start=doc_start,
            progress_end=doc_end,
            cancel_event=effective_cancel_event,
            file_volume=file_volume,
        )
        documents.append(
            SourceDocumentArtifact(
                doc_id=doc_id,
                source_path=str(loaded.path),
                relative_path=loaded.relative_path,
                doc_name=loaded.path.name,
                corpus_name=corpus_name,
                encoding=loaded.encoding,
                raw_sha1=loaded.raw_sha1,
                normalized_sha1=loaded.normalized_sha1,
                char_count=len(loaded.normalized_text),
                chapter_count=len(doc_chapters),
                chunk_count=len(doc_chunks),
                metadata={
                    "base_dir": str(base_dir),
                    "person_lexicon_size": len(lexicon.persons),
                    "llm_enrichment": bool(enricher),
                    "pipeline_version": PIPELINE_VERSION,
                    "llm_model": getattr(enricher, "model", "") if enricher else "",
                    "chunk_size": CHUNK_SIZE,
                    "chunk_overlap": CHUNK_OVERLAP,
                    "volume_id": file_volume["volume_id"],
                    "volume_label": (file_volume or {}).get("volume_label"),
                    "volume_index": (file_volume or {}).get("volume_index"),
                    "llm_degraded_chunk_count": sum(
                        1 for chunk in doc_chunks if bool(chunk.metadata.get("llm_degraded"))
                    ),
                },
            )
        )
        chapters.extend(doc_chapters)
        chunks.extend(doc_chunks)
        logger.info(
            f"Document {path.name} complete: cumulative_chapters={len(chapters)}, cumulative_chunks={len(chunks)}."
        )
        _emit_progress(progress_callback, doc_end, f"文档 {doc_number}/{len(file_paths)} 处理完成：{path.name}")

    relations = _build_relations(chunks, lexicons)
    result = PreprocessingResult(
        pipeline_version=PIPELINE_VERSION,
        generated_at=datetime.now(UTC).isoformat(),
        documents=documents,
        chapters=chapters,
        chunks=chunks,
        relations=relations,
        volumes=[
            {
                "volume_id": str(document.metadata["volume_id"]),
                "volume_label": str(document.metadata["volume_label"]),
                "volume_index": int(document.metadata["volume_index"]),
                "doc_id": document.doc_id,
                "doc_name": document.doc_name,
                "relative_path": document.relative_path,
            }
            for document in documents
        ],
    )
    if include_role_indexes:
        rebuild_role_indexes(result, enricher=enricher, cancel_event=effective_cancel_event)
    logger.info(
        f"Preprocessing completed: documents={len(documents)}, chapters={len(chapters)}, "
        f"chunks={len(result.chunks)}, relations={len(relations)}."
    )
    _emit_progress(progress_callback, progress_end, "预处理完成，正在整理结果")
    return result


def chunk_to_payload(chunk: ChunkArtifact) -> tuple[str, dict[str, object], str]:
    metadata = {
        "source": chunk.source_path,
        "doc_name": chunk.doc_name,
        "corpus_name": chunk.corpus_name,
        "doc_id": chunk.doc_id,
        "chapter_id": chunk.chapter_id,
        "chapter": chunk.chapter_title,
        "chapter_index": chunk.chapter_index,
        "chunk_index": chunk.chunk_index,
        "chunk_id": chunk.chunk_id,
        "char_start": chunk.char_start,
        "char_end": chunk.char_end,
        "chapter_summary": chunk.summary,
        "keywords": chunk.keywords,
        "prev_chunk_id": chunk.prev_chunk_id,
        "next_chunk_id": chunk.next_chunk_id,
        "persons": chunk.metadata.get("persons", []),
        "locations": chunk.metadata.get("locations", []),
        "events": chunk.metadata.get("events", []),
        "objects": chunk.metadata.get("objects", []),
        "aliases": chunk.metadata.get("aliases", []),
        "relations": chunk.metadata.get("relations", []),
        "volume_label": chunk.metadata.get("volume_label"),
        "volume_index": chunk.metadata.get("volume_index"),
        "volume_id": chunk.metadata.get("volume_id"),
        "is_placeholder_chunk": bool(chunk.metadata.get("is_placeholder_chunk")),
    }
    metadata.update(chunk.metadata)
    return chunk.chunk_id, metadata, chunk.text



def _chunk_document(
    loaded: LoadedText,
    *,
    doc_id: str,
    chapters: list[ChapterArtifact],
    lexicon: EntityLexicon,
    enricher,
    progress_callback: Callable[[int, str], None] | None = None,
    progress_start: int = 0,
    progress_end: int = 80,
    cancel_event: Event | None = None,
    file_volume: dict[str, object] | None = None,
) -> list[ChunkArtifact]:
    chunks: list[ChunkArtifact] = []
    chunk_index = 0

    total_chapters = len(chapters)
    for chapter_number, chapter in enumerate(chapters, start=1):
        raise_if_cancelled(cancel_event)
        chapter_start, chapter_end = _progress_slice(progress_start, progress_end, chapter_number - 1, total_chapters)
        _emit_progress(
            progress_callback,
            chapter_start,
            f"正在处理章节 {chapter_number}/{total_chapters}：{chapter.title}",
        )
        logger.info(
            f"Processing chapter {chapter_number}/{total_chapters}: {chapter.title} "
            f"(chars={len(chapter.text)})."
        )
        chapter.chapter_id = _stable_id(
            "chapter",
            doc_id,
            str(chapter.chapter_index),
            chapter.title,
            str(chapter.char_start),
            str(chapter.char_end),
        )
        chapter.doc_id = doc_id
        chapter.keywords = _extract_keywords(chapter.text, limit=KEYWORD_LIMIT)
        chapter.summary = _build_summary(chapter.text, limit=CHAPTER_SUMMARY_LENGTH)
        chapter.metadata.update(_extract_metadata(chapter.text, keywords=chapter.keywords, lexicon=lexicon))
        chapter.metadata.update(
            file_volume
            or _extract_volume_metadata(
                chapter.title,
                chapter.text,
                source_hint=f"{loaded.relative_path} {loaded.path.name}",
            )
        )
        if enricher:
            chapter_enrichment = enricher.enrich_chapter(
                title=chapter.title,
                text=chapter.text,
                fallback_summary=chapter.summary,
                fallback_keywords=chapter.keywords,
                fallback_metadata=chapter.metadata,
            )
            if chapter_enrichment.summary:
                chapter.summary = chapter_enrichment.summary
            chapter.keywords = merge_keywords(chapter_enrichment.keywords, chapter.keywords, limit=KEYWORD_LIMIT)
            chapter.metadata = merge_metadata(base=chapter.metadata, enriched=chapter_enrichment.metadata)
            if chapter_enrichment.used_llm:
                chapter.metadata["llm_enriched"] = True
            if chapter_enrichment.degraded:
                chapter.metadata["llm_degraded"] = True
        if file_volume:
            chapter.metadata.update(file_volume)

        local_chunks = _split_text(chapter.text)
        logger.info(
            f"Chapter {chapter.title}: split into {len(local_chunks)} candidate chunks."
        )
        chapter_chunk_ids: list[str] = []
        search_cursor = chapter.char_start

        # 阶段1:串行准备(字符定位 search_cursor 有状态,必须按序),只算本地字段,不发 LLM
        prepared_chunks: list[dict] = []
        for local_text in local_chunks:
            raise_if_cancelled(cancel_event)
            text = local_text.strip()
            if not text:
                continue

            char_start = _locate_chunk_start(loaded.normalized_text, text, search_cursor)
            char_end = char_start + len(text)
            search_cursor = max(char_start + 1, char_end - CHUNK_OVERLAP)

            chunk_id = _stable_id(
                "chunk",
                doc_id,
                chapter.chapter_id,
                str(char_start),
                str(char_end),
                _sha1_hex(text),
            )

            chunk_keywords = _extract_keywords(text, limit=8)
            chunk_metadata = _extract_metadata(text, keywords=chunk_keywords, lexicon=lexicon)
            prepared_chunks.append(
                {
                    "text": text,
                    "char_start": char_start,
                    "char_end": char_end,
                    "chunk_id": chunk_id,
                    "keywords": chunk_keywords,
                    "metadata": chunk_metadata,
                    "enrichment": None,
                }
            )

        # 阶段2:并发增强(每个 chunk 一次 LLM 调用,纯网络等待,用线程池并发;结果写回各自记录)
        if enricher and prepared_chunks:
            def _enrich_one(record: dict, chapter_title: str = chapter.title) -> None:
                raise_if_cancelled(cancel_event)
                record["enrichment"] = enricher.enrich_chunk(
                    chapter_title=chapter_title,
                    text=record["text"],
                    fallback_keywords=record["keywords"],
                    fallback_metadata=record["metadata"],
                )

            workers = max(1, min(PREPROCESS_CONCURRENCY, len(prepared_chunks)))
            logger.info(
                f"Chapter {chapter.title}: enriching {len(prepared_chunks)} chunks "
                f"with concurrency={workers}."
            )
            _emit_progress(
                progress_callback,
                min(chapter_end, chapter_start + max(1, (chapter_end - chapter_start) // 2)),
                f"正在增强章节 {chapter_number}/{total_chapters}：{chapter.title}",
            )
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = [executor.submit(_enrich_one, record) for record in prepared_chunks]
                try:
                    for future in as_completed(futures):
                        future.result()
                except Exception:
                    if cancel_event is not None:
                        cancel_event.set()
                    for future in futures:
                        future.cancel()
                    raise

        # 阶段3:串行组装(保持原顺序、chunk_index、占位符判断与相邻链接完全不变)
        total_prepared = len(prepared_chunks)
        for prepared_number, record in enumerate(prepared_chunks, start=1):
            raise_if_cancelled(cancel_event)
            text = record["text"]
            char_start = record["char_start"]
            char_end = record["char_end"]
            chunk_id = record["chunk_id"]
            chunk_keywords = record["keywords"]
            chunk_metadata = record["metadata"]

            chunk_enrichment = record["enrichment"]
            degraded_scopes = ["chapter"] if chapter.metadata.get("llm_degraded") else []
            if chunk_enrichment is not None:
                chunk_keywords = merge_keywords(chunk_enrichment.keywords, chunk_keywords, limit=8)
                chunk_metadata = merge_metadata(base=chunk_metadata, enriched=chunk_enrichment.metadata)
                if chunk_enrichment.relations:
                    chunk_metadata["llm_relations"] = chunk_enrichment.relations
                if chunk_enrichment.used_llm:
                    chunk_metadata["llm_enriched"] = True
                if chunk_enrichment.degraded:
                    degraded_scopes.append("chunk")
            if degraded_scopes:
                chunk_metadata["llm_degraded"] = True
                chunk_metadata["llm_degraded_scopes"] = degraded_scopes
            chunk_metadata.update(
                {
                    "chapter_keywords": chapter.keywords,
                    "chapter_persons": chapter.metadata.get("persons", []),
                    "chapter_locations": chapter.metadata.get("locations", []),
                    "chapter_events": chapter.metadata.get("events", []),
                    "chapter_objects": chapter.metadata.get("objects", []),
                    "chapter_aliases": chapter.metadata.get("aliases", []),
                    "volume_id": chapter.metadata.get("volume_id"),
                    "volume_label": chapter.metadata.get("volume_label"),
                    "volume_index": chapter.metadata.get("volume_index"),
                    "relative_path": loaded.relative_path,
                }
            )

            if _is_placeholder_chunk(chapter.title, text, chunk_metadata):
                chunk_metadata["is_placeholder_chunk"] = True
                logger.info(
                    f"Chapter {chapter.title}: skipped placeholder chunk "
                    f"{prepared_number}/{total_prepared}."
                )
                continue

            chunks.append(
                ChunkArtifact(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    chapter_id=chapter.chapter_id,
                    source_path=str(loaded.path),
                    doc_name=loaded.path.name,
                    corpus_name=_infer_corpus_name(loaded.relative_path),
                    chapter_title=chapter.title,
                    chapter_index=chapter.chapter_index,
                    chunk_index=chunk_index,
                    char_start=char_start,
                    char_end=char_end,
                    text=text,
                    summary=chapter.summary,
                    keywords=chunk_keywords,
                    metadata=chunk_metadata,
                )
            )
            chapter_chunk_ids.append(chunk_id)
            chunk_index += 1
            if prepared_number == total_prepared or prepared_number % 10 == 0:
                logger.info(
                    f"Chapter {chapter.title}: processed chunk {prepared_number}/{total_prepared}."
                )

        _link_adjacent_chunks(chunks, chapter_chunk_ids)
        logger.info(
            f"Chapter {chapter.title} complete: produced {len(chapter_chunk_ids)} chunks."
        )
        _emit_progress(
            progress_callback,
            chapter_end,
            f"章节 {chapter_number}/{total_chapters} 完成：{chapter.title}",
        )

    return chunks


def _emit_progress(
    progress_callback: Callable[[int, str], None] | None,
    percent: int,
    message: str,
) -> None:
    if progress_callback is None:
        return
    try:
        progress_callback(max(0, min(100, int(percent))), message)
    except Exception:
        logger.debug("Progress callback failed.", exc_info=True)


def _progress_slice(start: int, end: int, index: int, total: int) -> tuple[int, int]:
    if total <= 0:
        return start, end
    span = max(0, end - start)
    item_start = start + int(span * index / total)
    item_end = start + int(span * (index + 1) / total)
    return item_start, max(item_start, item_end)


def _extract_volume_metadata(title: str, text: str, source_hint: str = "") -> dict[str, object]:
    match = (
        _find_volume_label_and_index(title or "")
        or _find_volume_label_and_index(text[:160])
        or _find_volume_label_and_index(source_hint or "")
        or _find_parenthesized_volume_index(source_hint or "")
    )
    if not match:
        return {}
    label, index = match
    return {
        "volume_label": label,
        "volume_index": index,
    }


def _file_volume_metadata(
    filename: str,
    *,
    volume_index: int,
    volume_id: str,
) -> dict[str, object]:
    label = Path(str(filename)).stem.strip() or str(filename).strip()
    if not label:
        raise ValueError("A file volume must have a visible filename label.")
    if int(volume_index) < 1:
        raise ValueError("A file volume index must be greater than zero.")
    if not str(volume_id).strip():
        raise ValueError("A file volume must have a stable volume_id.")
    return {
        "volume_id": str(volume_id),
        "volume_label": label,
        "volume_index": int(volume_index),
    }


def _find_volume_label_and_index(text: str) -> tuple[str, int] | None:
    match = VOLUME_PATTERN.search(text or "")
    if not match:
        match = re.search(r"第\s*([0-9零〇一二两三四五六七八九十百]+)\s*(卷|册|部)", text or "")
    if not match:
        return None
    raw_number = match.group(1)
    unit = match.group(2)
    volume_index = _parse_volume_number(raw_number)
    if volume_index is None:
        return None
    return f"第{raw_number}{unit}", volume_index


def _find_parenthesized_volume_index(text: str) -> tuple[str, int] | None:
    match = re.search(r"\(([1-9][0-9]{0,2})\)", text or "")
    if not match:
        return None
    value = int(match.group(1))
    return f"第{value}卷", value


def _parse_volume_number(raw: str) -> int | None:
    cleaned = str(raw).strip()
    if not cleaned:
        return None
    if cleaned.isdigit():
        value = int(cleaned)
        return value if value > 0 else None
    if cleaned == "十":
        return 10

    total = 0
    current = 0
    saw_unit = False
    for char in cleaned:
        if char in CN_NUMERAL_MAP:
            current = CN_NUMERAL_MAP[char]
            continue
        if char == "十":
            saw_unit = True
            total += (current or 1) * 10
            current = 0
            continue
        if char == "百":
            saw_unit = True
            total += (current or 1) * 100
            current = 0
            continue
        return None
    value = total + current
    if value <= 0 and saw_unit:
        return None
    return value or None
