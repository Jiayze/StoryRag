from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from core.text import sha1_hex as _sha1_hex, stable_id as _stable_id

from .schema import (
    ChapterArtifact,
)

ENCODINGS = ("utf-8-sig", "utf-8", "gb18030", "gbk")

DEFAULT_CHAPTER_TITLE = "Main Body"

CHAPTER_PATTERNS = (
    re.compile(r"^\s*第\s*[0-9零一二三四五六七八九十百千两]+\s*[章节卷部篇回幕集]\s*.*$"),
    re.compile(r"^\s*chapter\s+\d+.*$", re.IGNORECASE),
    re.compile(r"^\s*(prologue|epilogue)\s*$", re.IGNORECASE),
    re.compile(r"^\s*(序章|楔子|尾声|后记)\s*$"),
)

LINE_NOISE_PATTERN = re.compile(r"^\s*(page\s*\d+|\d+)\s*$", re.IGNORECASE)

CONTROL_CHAR_PATTERN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass(slots=True)
class LoadedText:
    path: Path
    relative_path: str
    encoding: str
    raw_text: str
    normalized_text: str
    raw_sha1: str
    normalized_sha1: str


def _load_text(path: Path, base_dir: Path) -> LoadedText:
    raw_text, encoding = _read_text_with_fallback(path)
    normalized_text = _normalize_text(raw_text)
    raw_sha1 = _sha1_hex(raw_text)
    normalized_sha1 = _sha1_hex(normalized_text)
    relative_path = path.resolve().relative_to(base_dir.resolve()).as_posix()

    return LoadedText(
        path=path.resolve(),
        relative_path=relative_path,
        encoding=encoding,
        raw_text=raw_text,
        normalized_text=normalized_text,
        raw_sha1=raw_sha1,
        normalized_sha1=normalized_sha1,
    )


def quick_text_signature(path: Path, base_dir: Path) -> dict[str, str]:
    actual_base = base_dir if path.resolve().is_relative_to(base_dir.resolve()) else path.parent
    loaded = _load_text(path, actual_base)
    return {
        "relative_path": loaded.relative_path,
        "normalized_sha1": loaded.normalized_sha1,
        "char_count": str(len(loaded.normalized_text)),
    }


def _read_text_with_fallback(path: Path) -> tuple[str, str]:
    last_error: UnicodeDecodeError | None = None
    for encoding in ENCODINGS:
        try:
            return path.read_text(encoding=encoding), encoding
        except UnicodeDecodeError as exc:
            last_error = exc

    raise UnicodeDecodeError(
        "unknown",
        b"",
        0,
        1,
        f"Unable to decode {path} with {', '.join(ENCODINGS)}: {last_error}",
    )


def _normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = CONTROL_CHAR_PATTERN.sub("", text)

    normalized_lines: list[str] = []
    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if LINE_NOISE_PATTERN.match(line):
            continue
        if line:
            line = re.sub(r"\s+", " ", line)
            normalized_lines.append(line)
            continue
        if normalized_lines and normalized_lines[-1] == "":
            continue
        normalized_lines.append("")

    cleaned = "\n".join(normalized_lines)
    cleaned = re.sub(r"\n{4,}", "\n\n\n", cleaned)
    return cleaned.strip()


def _split_into_chapters(loaded: LoadedText) -> list[ChapterArtifact]:
    lines = loaded.normalized_text.splitlines(keepends=True)
    positions: list[tuple[int, str]] = []
    offset = 0

    for line in lines:
        stripped = line.strip()
        if stripped and _is_chapter_heading(stripped):
            positions.append((offset, stripped))
        offset += len(line)

    if not positions:
        return [
            _build_chapter_artifact(
                loaded,
                doc_id=None,
                chapter_index=0,
                title=DEFAULT_CHAPTER_TITLE,
                char_start=0,
                char_end=len(loaded.normalized_text),
                text=loaded.normalized_text,
            )
        ]

    chapters: list[ChapterArtifact] = []
    for index, (char_start, title) in enumerate(positions):
        char_end = positions[index + 1][0] if index + 1 < len(positions) else len(loaded.normalized_text)
        text = loaded.normalized_text[char_start:char_end].strip()
        if not text:
            continue
        chapters.append(
            _build_chapter_artifact(
                loaded,
                doc_id=None,
                chapter_index=index,
                title=title,
                char_start=char_start,
                char_end=char_end,
                text=text,
            )
        )

    return chapters or [
        _build_chapter_artifact(
            loaded,
            doc_id=None,
            chapter_index=0,
            title=DEFAULT_CHAPTER_TITLE,
            char_start=0,
            char_end=len(loaded.normalized_text),
            text=loaded.normalized_text,
        )
    ]


def _build_chapter_artifact(
    loaded: LoadedText,
    *,
    doc_id: str | None,
    chapter_index: int,
    title: str,
    char_start: int,
    char_end: int,
    text: str,
) -> ChapterArtifact:
    chapter_id = _stable_id(
        "chapter",
        doc_id or "pending",
        str(chapter_index),
        title,
        str(char_start),
        str(char_end),
    )
    return ChapterArtifact(
        chapter_id=chapter_id,
        doc_id=doc_id or "",
        source_path=str(loaded.path),
        doc_name=loaded.path.name,
        corpus_name=_infer_corpus_name(loaded.relative_path),
        title=_normalize_title(title),
        chapter_index=chapter_index,
        char_start=char_start,
        char_end=char_end,
        text=text,
        summary="",
        keywords=[],
        metadata={"relative_path": loaded.relative_path},
    )


def _is_chapter_heading(text: str) -> bool:
    if len(text) > 80:
        return False
    return any(pattern.match(text) for pattern in CHAPTER_PATTERNS)


def _normalize_title(title: str) -> str:
    return re.sub(r"\s+", " ", title).strip() or DEFAULT_CHAPTER_TITLE


def _common_base_dir(file_paths: list[Path]) -> Path:
    resolved = [str(path.resolve()) for path in file_paths]
    return Path(os.path.commonpath(resolved))


def _infer_corpus_name(relative_path: str) -> str:
    normalized = str(relative_path or "").replace("\\", "/").strip("/")
    if not normalized:
        return "default"
    parts = [part for part in normalized.split("/") if part]
    if len(parts) >= 2:
        return parts[0]
    stem = Path(parts[0]).stem if parts else "default"
    return stem or "default"
