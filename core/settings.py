from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock
from types import MappingProxyType

from env_loader import read_env_file, resolve_project_path


@dataclass(frozen=True, slots=True)
class AppPaths:
    root: Path
    env_file: Path
    docs: Path
    processed: Path
    chroma_db: Path
    preprocess_cache: Path
    query_enrichment_cache: Path
    rerank_cache: Path
    late_chunking_cache: Path

    @classmethod
    def from_values(cls, env_file: Path, values: Mapping[str, str]) -> AppPaths:
        root = env_file.parent

        def path(name: str, default: str) -> Path:
            return (root / (values.get(name, "").strip() or default)).resolve()

        return cls(
            root=root,
            env_file=env_file,
            docs=path("RAG_DOC_DIR", "docs"),
            processed=path("RAG_PROCESSED_DIR", "processed"),
            chroma_db=path("RAG_CHROMA_DB_DIR", "chroma_db"),
            preprocess_cache=path("RAG_PREPROCESS_CACHE_DIR", "cache/preprocessing_llm"),
            query_enrichment_cache=path("RAG_QUERY_PREPROCESS_CACHE_DIR", "cache/query_preprocessing_llm"),
            rerank_cache=path("RAG_RERANK_CACHE_DIR", "cache/rerank"),
            late_chunking_cache=path("RAG_LATE_CHUNKING_CACHE_DIR", "cache/hf/hub"),
        )


@dataclass(frozen=True, slots=True)
class AppSettings:
    paths: AppPaths
    values: Mapping[str, str] = field(repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", MappingProxyType(dict(self.values)))

    def get(self, name: str, default: str = "") -> str:
        return self.values.get(name, default)

    def get_bool(self, name: str, default: bool) -> bool:
        return self.get(name, str(default)).lower() == "true"

    @property
    def expand_neighbors(self) -> bool:
        return self.get_bool("RAG_EXPAND_NEIGHBORS", True)


class SettingsStore:
    def __init__(self, env_file: Path, *, environ: Mapping[str, str] | None = None) -> None:
        self.env_file = env_file.resolve()
        self._environ = os.environ if environ is None else environ
        self._lock = RLock()
        self._file_version: tuple[int, int] | None = None
        self._file_values: dict[str, str] = {}
        self._saved: dict[str, str] = {}
        self._snapshot: AppSettings | None = None

    def snapshot(self) -> AppSettings:
        with self._lock:
            try:
                info = self.env_file.stat()
                version = (info.st_mtime_ns, info.st_size)
            except FileNotFoundError:
                version = None
            if self._file_version != version:
                self._file_values = read_env_file(self.env_file)
                self._file_version = version
            values = {**self._file_values, **self._environ, **self._saved}
            if self._snapshot is None or self._snapshot.values != values:
                self._snapshot = AppSettings(AppPaths.from_values(self.env_file, values), values)
            return self._snapshot

    def save(self, updates: Mapping[str, str], *, env_file: Path | None = None) -> None:
        if not updates:
            return
        if any(not name or any(char in name for char in "=\r\n\0") for name in updates):
            raise ValueError("Invalid setting name.")
        if any(any(char in value for char in "\r\n\0") for value in updates.values()):
            raise ValueError("Settings values must fit on one line.")
        with self._lock:
            target = env_file or self.env_file
            existing = target.read_text(encoding="utf-8").splitlines() if target.exists() else []
            pending = dict(updates)
            lines: list[str] = []
            for line in existing:
                name, delimiter, _ = line.partition("=")
                name = name.strip()
                if delimiter and name in updates:
                    lines.append(f"{name}={updates[name]}")
                    pending.pop(name, None)
                else:
                    lines.append(line)
            lines.extend(f"{name}={value}" for name, value in pending.items())
            target.parent.mkdir(parents=True, exist_ok=True)
            staged: Path | None = None
            try:
                with NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, delete=False) as handle:
                    staged = Path(handle.name)
                    handle.write("\n".join(lines).rstrip() + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(staged, target)
            finally:
                if staged is not None:
                    staged.unlink(missing_ok=True)
            self._saved.update(updates)


@lru_cache(maxsize=8)
def _settings_store(env_file: Path) -> SettingsStore:
    return SettingsStore(env_file)


def get_settings_store() -> SettingsStore:
    return _settings_store(resolve_project_path(None, ".env"))


def get_settings() -> AppSettings:
    return get_settings_store().snapshot()
