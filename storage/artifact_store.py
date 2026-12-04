from __future__ import annotations

import json
import os
import shutil
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp
from threading import RLock
from typing import Any

CORPORA_DIRNAME = "corpora"
ALIASES_FILENAME = "aliases.json"
_WRITE_LOCK = RLock()


def sanitize_corpus_name(name: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in "-_" else "_" for char in str(name).strip())
    return cleaned.strip("_") or "default"


def summarize_volumes(rows: Iterable[dict[str, Any]], managed: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if managed:
        counts: Counter[str] = Counter()
        for row in rows:
            if isinstance(row.get("metadata"), dict):
                volume_id = str(row["metadata"].get("volume_id") or "").strip()
                if volume_id:
                    counts[volume_id] += 1
        return [{**volume, "chunk_count": counts[str(volume["volume_id"])]} for volume in managed if volume.get("volume_id")]

    volumes: dict[int, dict[str, Any]] = {}
    unnumbered = 0
    for row in rows:
        metadata = row.get("metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}
        raw_index = row.get("volume_index", metadata.get("volume_index"))
        label = str(row.get("volume_label") or metadata.get("volume_label") or "").strip()
        try:
            index = int(raw_index)
        except (TypeError, ValueError):
            unnumbered += 1
            continue
        record = volumes.setdefault(index, {"volume_index": index, "volume_label": label or f"第{index}卷", "chunk_count": 0})
        record["chunk_count"] += 1
    result = [volumes[index] for index in sorted(volumes)]
    if unnumbered:
        result.append({"volume_index": None, "volume_label": "未标卷内容", "chunk_count": unnumbered})
    return result


@lru_cache(maxsize=64)
def _legacy_volume_catalog(
    path: Path, _file_version: tuple[int, int, int], managed_json: str,
) -> list[dict[str, Any]]:
    return summarize_volumes(ArtifactStore.iter_jsonl(path, ignore_invalid=True), json.loads(managed_json))


class ArtifactStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def volume_catalog(self, storage_name: str) -> list[dict[str, Any]]:
        corpus_dir = self.root / CORPORA_DIRNAME / storage_name
        try:
            manifest = self.read_json(corpus_dir / "manifest.json")
        except (ValueError, OSError):
            manifest = {}
        catalog = manifest.get("volume_catalog")
        if isinstance(catalog, list):
            return [dict(item) for item in catalog if isinstance(item, dict)]

        volumes = manifest.get("volumes")
        managed = sorted(
            (item for item in volumes if isinstance(item, dict) and item.get("volume_id")),
            key=lambda item: int(item.get("volume_index", 0) or 0),
        ) if isinstance(volumes, list) else []
        if managed and all(isinstance(item.get("chunk_count"), int) for item in managed):
            return [dict(item) for item in managed]
        chunks = corpus_dir / "chunks.jsonl"
        try:
            info = chunks.stat()
        except FileNotFoundError:
            return summarize_volumes((), managed)
        version = (info.st_mtime_ns, info.st_size, info.st_ino)
        return [dict(item) for item in _legacy_volume_catalog(chunks, version, json.dumps(managed))]

    @staticmethod
    def read_json(path: Path) -> dict[str, Any]:
        if not path.is_file():
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}

    @staticmethod
    def write_json(path: Path, payload: dict) -> None:
        staged = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
                staged = Path(handle.name)
                json.dump(payload, handle, ensure_ascii=False, indent=2)
            os.replace(staged, path)
        finally:
            if staged is not None:
                staged.unlink(missing_ok=True)

    @staticmethod
    def iter_jsonl(path: Path, *, ignore_invalid: bool = False) -> Iterator[dict[str, Any]]:
        if not path.is_file():
            return
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    if ignore_invalid:
                        continue
                    raise
                if isinstance(row, dict):
                    yield row
                elif not ignore_invalid:
                    raise ValueError(f"Expected a JSON object in {path}.")

    @staticmethod
    def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    @contextmanager
    def stage_corpus(self, corpus_dir: Path) -> Iterator[Path]:
        with _WRITE_LOCK:
            transaction = Path(mkdtemp(prefix=".artifact-", dir=self.root))
            staged = transaction / "staged"
            backup = transaction / "backup"
            staged.mkdir()
            corpus_dir.parent.mkdir(parents=True, exist_ok=True)
            try:
                yield staged
                if corpus_dir.exists():
                    corpus_dir.rename(backup)
                try:
                    staged.rename(corpus_dir)
                except BaseException:
                    if backup.exists():
                        backup.rename(corpus_dir)
                    raise
            finally:
                if corpus_dir.exists() or not backup.exists():
                    shutil.rmtree(transaction)
