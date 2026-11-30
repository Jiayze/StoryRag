from __future__ import annotations

import re
from collections.abc import Sized

from core.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
)

from .schema import (
    ChunkArtifact,
)

PLACEHOLDER_TITLE_PATTERNS = (
    re.compile(r"^\s*第[0-9零〇一二两三四五六七八九十百]+\s*[卷册部]\s*(插图|彩页)\s*$"),
    re.compile(r"^\s*(卷首插图|卷末插图|插图|彩页|封面|扉页|人物设定图)\s*$"),
)

PLACEHOLDER_TEXT_PATTERNS = (re.compile(r"(卷首插图|卷末插图|人物设定图|彩页|封面|扉页)"),)


def _is_placeholder_chunk(chapter_title: str, text: str, metadata: dict[str, object]) -> bool:
    compact_title = re.sub(r"\s+", "", chapter_title or "")
    compact_text = re.sub(r"\s+", "", text or "")
    if len(compact_text) > 120:
        return False

    title_match = any(pattern.match(compact_title) for pattern in PLACEHOLDER_TITLE_PATTERNS)
    text_match = any(pattern.search(compact_text) for pattern in PLACEHOLDER_TEXT_PATTERNS)
    if not (title_match or text_match):
        return False

    if any(metadata.get(key) for key in ("persons", "locations", "events", "objects", "aliases")):
        return False

    keywords = metadata.get("keywords")
    return not isinstance(keywords, Sized) or len(keywords) <= 4


def _split_text(text: str, *, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    segments = _segment_text(text, chunk_size=chunk_size)
    chunks: list[str] = []
    current = ""

    for segment in segments:
        segment = segment.strip()
        if not segment:
            continue
        if not current:
            current = segment
            continue
        if len(current) + len(segment) <= chunk_size:
            current += segment
            continue
        chunks.append(current.strip())
        overlap = current[-chunk_overlap:] if chunk_overlap > 0 else ""
        current = f"{overlap}{segment}"
        if len(current) > chunk_size:
            forced = _force_split(current, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            chunks.extend(forced[:-1])
            current = forced[-1] if forced else ""

    if current:
        chunks.append(current.strip())

    return [chunk for chunk in chunks if chunk]


def _segment_text(text: str, *, chunk_size: int = CHUNK_SIZE) -> list[str]:
    parts = re.split(r"(\n\n+|\n|[。！？；!?])", text)
    if len(parts) == 1:
        # 分句阶段只切连续片段，重叠由外层组块统一添加，避免重复拼接正文。
        return _force_split(text, overlap=0, chunk_size=chunk_size)

    segments: list[str] = []
    cursor = ""
    for part in parts:
        if not part:
            continue
        cursor += part
        if part.startswith("\n") or re.fullmatch(r"[。！？；!?]", part):
            segments.append(cursor)
            cursor = ""

    if cursor:
        segments.append(cursor)

    normalized: list[str] = []
    for segment in segments:
        if len(segment) <= chunk_size:
            normalized.append(segment)
            continue
        normalized.extend(_force_split(segment, overlap=0, chunk_size=chunk_size))
    return normalized


def _force_split(
    text: str, *, overlap: int | None = None, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP
) -> list[str]:
    text = text.strip()
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    step = max(chunk_size - (chunk_overlap if overlap is None else overlap), 1)
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start += step
    return chunks


def _locate_chunk_start(full_text: str, chunk_text: str, hint_start: int) -> int:
    offset = full_text.find(chunk_text, hint_start)
    if offset >= 0:
        return offset

    fallback = full_text.find(chunk_text)
    if fallback >= 0:
        return fallback

    return hint_start


def _link_adjacent_chunks(chunks: list[ChunkArtifact], chapter_chunk_ids: list[str]) -> None:
    if not chapter_chunk_ids:
        return

    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    for index, chunk_id in enumerate(chapter_chunk_ids):
        chunk = by_id[chunk_id]
        chunk.prev_chunk_id = chapter_chunk_ids[index - 1] if index > 0 else None
        chunk.next_chunk_id = chapter_chunk_ids[index + 1] if index + 1 < len(chapter_chunk_ids) else None
