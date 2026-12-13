"""Crash-recoverable commits for source files, artifacts and Chroma."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from array import array
from base64 import b64decode, b64encode
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path
from threading import Event
from typing import Any

from filelock import FileLock, Timeout

from core import get_logger, raise_if_cancelled
from core.zip_files import package_path_parts
from preprocessing.loader import quick_text_signature
from storage.artifact_store import CORPORA_DIRNAME, ArtifactStore, sanitize_corpus_name
from storage.vector_repo import ChromaRepository

logger = get_logger(__name__)
_BATCH = 256


def validate_name(name: str) -> str:
    if len(package_path_parts(name)) != 1 or name != name.strip():
        raise ValueError("知识库名或文件名必须是单一、有效的名称。")
    return name


def checked_child(root: Path, name: str) -> Path:
    path = root / validate_name(name)
    if path.is_symlink() or path.resolve() != root.resolve() / name:
        raise ValueError("知识库路径包含链接，操作已停止。")
    return path


def relative_document(name: str, path: str) -> str:
    parts = package_path_parts(path.replace("\\", "/"))
    if Path(parts[-1]).suffix.lower() != ".txt" or (
        (len(parts) > 1 and parts[0] != name) or (len(parts) == 1 and Path(parts[0]).stem != name)
    ):
        raise ValueError(f"Invalid source path for {name!r}.")
    return "/".join(parts)


def document_target(docs: Path, name: str, relative: str) -> Path:
    path = docs
    for part in relative_document(name, relative).split("/"):
        path = checked_child(path, part)
    return path


def _fingerprint(path: Path | None) -> str | None:
    if path is None or not path.exists():
        return None
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def assert_corpus_identity(name: str, docs: Path, processed: Path) -> None:
    checked_child(docs, name)
    storage = sanitize_corpus_name(name)
    target = checked_child(checked_child(processed, CORPORA_DIRNAME), storage)
    for root, requested in ((docs, name), (target.parent, storage)):
        if root.is_dir() and any(
            p.name != requested and p.name.casefold() == requested.casefold() for p in root.iterdir()
        ):
            raise ValueError("知识库名称与已有目录大小写冲突。")
    if target.exists():
        manifest = ArtifactStore.read_json(target / "manifest.json")
        records = manifest.get("documents") or []
        if not records or any(d.get("corpus_name") != name for d in records):
            raise ValueError("知识库目录与清单不匹配或名称冲突，请先检查原库。")


def pending_imports(processed: Path) -> list[Path]:
    return sorted(processed.glob(".ingest-*/active.json"))


@contextmanager
def library_lock(directory: Path, *, application: bool = False, recovery: bool = False) -> Iterator[None]:
    # Keep application ownership independent of the thread running a particular job.
    key = sha256(os.path.normcase(str(directory.resolve())).encode()).hexdigest()[:24]
    kind = "app" if application else "write"
    lock = FileLock(Path(tempfile.gettempdir()) / f"storyrag-{key}-{kind}.lock", is_singleton=not application)
    try:
        lock.acquire(timeout=0)
    except Timeout as exc:
        raise RuntimeError("此书库已由其他窗口或任务占用，请在操作完成后重试。") from exc
    try:
        if not recovery and pending_imports(directory):
            raise RuntimeError("存在未完成的书库写入，请先运行 python build_db.py --recover 恢复。")
        yield
    finally:
        lock.release()


@contextmanager
def application_lock(processed: Path, database: Path | str, *, recovery: bool = False) -> Iterator[None]:
    """Different processed directories may still refer to the same Chroma directory."""
    with ExitStack() as locks:
        for path in sorted({processed.resolve(), Path(database).resolve()}):
            locks.enter_context(library_lock(path, application=True, recovery=recovery))
        yield


def atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        shutil.copy2(source, staged)
        os.replace(staged, destination)
    finally:
        staged.unlink(missing_ok=True)


def corpus_ids(db: Any, name: str) -> list[str]:
    return ChromaRepository(db).get(where={"corpus_name": name}, include=[])["ids"]


def vector_batches(db: Any, name: str, ids: list[str], cancel_event: Event | None = None) -> Iterator[dict]:
    repo = ChromaRepository(db)
    for offset in range(0, len(ids), _BATCH):
        raise_if_cancelled(cancel_event)
        batch = ids[offset : offset + _BATCH]
        data = repo.get(ids=batch, where={"corpus_name": name}, include=["documents", "metadatas", "embeddings"])
        if set(data["ids"]) != set(batch) or any(
            data[k] is None or len(data[k]) != len(batch) for k in ("documents", "metadatas", "embeddings")
        ):
            raise RuntimeError("无法完整读取原有向量，操作已停止。")
        yield {k: data[k] for k in ("ids", "documents", "metadatas", "embeddings")}


def _snapshot_vectors(db: Any, name: str, ids: list[str], path: Path, cancel_event: Event | None) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for batch in vector_batches(db, name, ids, cancel_event):
            # Chroma stores float32.  Keep the journal compact and avoid executable serialization.
            batch["embeddings"] = [b64encode(array("f", row)).decode("ascii") for row in batch["embeddings"]]
            stream.write(json.dumps(batch, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _restore_vectors(db: Any, name: str, journal: Path, original: set[str]) -> None:
    repo = ChromaRepository(db)
    rows = journal / "vectors.jsonl"
    saved: set[str] = set()
    for batch in ArtifactStore.iter_jsonl(rows):
        if any(row.get("corpus_name") != name for row in batch["metadatas"]):
            raise ValueError("向量备份与目标库不匹配。")
        saved.update(batch["ids"])
    if saved != original:
        raise RuntimeError("向量备份缺失或不完整。")
    current = corpus_ids(db, name)
    for offset in range(0, len(current), _BATCH):
        db.delete(ids=current[offset : offset + _BATCH])
    for batch in ArtifactStore.iter_jsonl(rows):
        batch["embeddings"] = [array("f", b64decode(row, validate=True)).tolist() for row in batch["embeddings"]]
        repo.upsert(**batch)
    if set(corpus_ids(db, name)) != original:
        raise RuntimeError("恢复后向量 ID 校验失败。")


@dataclass(frozen=True)
class BookChange:
    name: str
    original_ids: list[str]
    expected_ids: set[str]
    # Keys are paths relative to docs. None means remove an explicitly superseded TXT.
    files: dict[str, Path | None]


def _backup_book(db, change: BookChange, docs: Path, processed: Path, journal: Path, cancel_event) -> dict:
    name = change.name
    target = processed / CORPORA_DIRNAME / sanitize_corpus_name(name)
    if change.original_ids and not target.is_dir():
        raise ValueError("已有向量缺少对应预处理清单，不能直接覆盖。")
    new_ids = list(change.expected_ids.difference(change.original_ids))
    for offset in range(0, len(new_ids), _BATCH):
        if ChromaRepository(db).get(ids=new_ids[offset : offset + _BATCH], include=[])["ids"]:
            raise ValueError("分块 ID 与其他知识库冲突。")
    journal.mkdir()
    if target.exists():
        shutil.copytree(target, journal / "artifacts")
    files = {}
    missing_dirs = set()
    for relative, source in change.files.items():
        raise_if_cancelled(cancel_event)
        original = document_target(docs, name, relative)
        backup = journal / "docs" / relative
        if original.exists():
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(original, backup)
        files[relative] = {"before": _fingerprint(backup), "after": _fingerprint(source)}
        parent = original.parent
        while parent != docs and not parent.exists():
            missing_dirs.add(parent.relative_to(docs).as_posix())
            parent = parent.parent
    _snapshot_vectors(db, name, change.original_ids, journal / "vectors.jsonl", cancel_event)
    return {
        "corpus": name,
        "ids": change.original_ids,
        "vector_hash": _fingerprint(journal / "vectors.jsonl"),
        "files": files,
        "missing_dirs": sorted(missing_dirs, reverse=True),
        "had_artifacts": target.is_dir(),
    }


def _restore_files(docs: Path, processed: Path, journal: Path, state: dict) -> None:
    name = validate_name(state["corpus"])
    for relative, hashes in state["files"].items():
        destination = document_target(docs, name, relative)
        current = _fingerprint(destination)
        if current == hashes["before"]:
            continue
        if current != hashes["after"]:
            logger.warning("保留书库操作期间在程序外修改的原文 %s，请核对索引。", relative)
            continue
        if hashes["before"] is not None:
            backup = journal / "docs" / relative
            if _fingerprint(backup) != hashes["before"]:
                raise RuntimeError("原文恢复记录不完整。")
            atomic_copy(backup, destination)
        else:
            destination.unlink(missing_ok=True)
    for relative in state["missing_dirs"]:
        parts = package_path_parts(relative)
        if parts[0] != name:
            raise ValueError("恢复目录不属于当前书库。")
        directory = docs
        for part in parts:
            directory = checked_child(directory, part)
        if directory.is_dir() and not any(directory.iterdir()):
            directory.rmdir()
    target = checked_child(checked_child(processed, CORPORA_DIRNAME), sanitize_corpus_name(name))
    if state["had_artifacts"]:
        with ArtifactStore(processed).stage_corpus(target) as staged:
            shutil.copytree(journal / "artifacts", staged, dirs_exist_ok=True)
    elif target.exists():
        target.rename(Path(tempfile.mkdtemp(dir=journal)) / "discarded")


_SHARED = ("manifest.json", "aliases.json")


def recover_import(db: Any, docs: Path, processed: Path, db_path: Path, marker: Path) -> None:
    journal = marker.parent
    state = ArtifactStore.read_json(marker)
    if journal.resolve().parent != processed.resolve() or state.get("db_key") != _db_key(db_path, docs):
        raise RuntimeError("未完成操作对应其他书库，请检查路径设置。")
    failures: list[Exception] = []
    for index, book in enumerate(state["books"]):
        name = validate_name(book["corpus"])
        backup = checked_child(journal, str(index))
        try:
            if _fingerprint(backup / "vectors.jsonl") != book["vector_hash"]:
                raise RuntimeError("原始向量恢复记录的校验和不匹配。")
            _restore_vectors(db, name, backup, set(book["ids"]))
        except Exception as error:
            failures.append(error)
        try:
            _restore_files(docs, processed, backup, book)
        except Exception as error:
            failures.append(error)
    for filename in _SHARED:
        try:
            destination = checked_child(processed, filename)
            if filename in state["shared"]:
                atomic_copy(journal / filename, destination)
            else:
                destination.unlink(missing_ok=True)
        except Exception as error:
            failures.append(error)
    if failures:
        raise ExceptionGroup(f"书库回滚未完成，已保留恢复记录 {journal}", failures)
    marker.unlink()


def _db_key(db_path: Path, docs: Path) -> str:
    return sha256(f"{db_path.resolve()}\0{docs.resolve()}".encode()).hexdigest()


def _verify_book(db, change: BookChange, processed: Path) -> None:
    name = change.name
    target = processed / CORPORA_DIRNAME / sanitize_corpus_name(name)
    if set(corpus_ids(db, name)) != change.expected_ids:
        raise RuntimeError("写入后的向量 ID 与预处理分块不一致。")
    persisted_ids = [row["chunk_id"] for row in ArtifactStore.iter_jsonl(target / "chunks.jsonl")]
    summary = ArtifactStore.read_json(target / "manifest.json")
    signatures = {row["relative_path"]: row.get("normalized_sha1") for row in summary.get("documents", [])}
    for relative, source in change.files.items():
        if source is None:
            if relative in signatures:
                raise RuntimeError("待移除原文仍被清单引用。")
        elif quick_text_signature(source, source.parent)["normalized_sha1"] != signatures.get(relative):
            raise RuntimeError("待发布原文与预处理结果不一致。")
    indexed = ArtifactStore.read_json(processed / "manifest.json").get("corpora", [])
    if (
        set(persisted_ids) != change.expected_ids
        or len(persisted_ids) != len(change.expected_ids)
        or summary.get("chunk_count") != len(change.expected_ids)
        or not any(
            row.get("corpus_name") == name and row.get("chunk_count") == len(change.expected_ids) for row in indexed
        )
    ):
        raise RuntimeError("保存的预处理结果与向量库不一致。")


@contextmanager
def library_transaction(
    db: Any,
    *,
    changes: list[BookChange],
    docs: Path,
    processed: Path,
    db_path: Path,
    cancel_event: Event | None,
) -> Iterator[None]:
    """Publish only after verifying all books. One marker covers the entire operation."""
    raise_if_cancelled(cancel_event)
    processed.mkdir(parents=True, exist_ok=True)
    journal = Path(tempfile.mkdtemp(prefix=".ingest-", dir=processed))
    marker = journal / "active.json"
    try:
        shared = []
        for filename in _SHARED:
            original = checked_child(processed, filename)
            if original.exists():
                shutil.copy2(original, journal / filename)
                shared.append(filename)
        books = [
            _backup_book(db, change, docs, processed, journal / str(index), cancel_event)
            for index, change in enumerate(changes)
        ]
        raise_if_cancelled(cancel_event)
        ArtifactStore.write_json(marker, {"db_key": _db_key(db_path, docs), "shared": shared, "books": books})
        try:
            yield
            for change in changes:
                raise_if_cancelled(cancel_event)
                _verify_book(db, change, processed)
            for change, book in zip(changes, books, strict=True):
                for relative, source in change.files.items():
                    raise_if_cancelled(cancel_event)
                    target = document_target(docs, change.name, relative)
                    hashes = book["files"][relative]
                    if _fingerprint(target) != hashes["before"] or _fingerprint(source) != hashes["after"]:
                        raise RuntimeError(f"导入期间原文发生变化，已停止写入：{relative}")
                    if source is None:
                        target.unlink(missing_ok=True)
                    else:
                        atomic_copy(source, target)
                    if _fingerprint(target) != hashes["after"]:
                        raise RuntimeError(f"原文写入校验失败：{relative}")
            raise_if_cancelled(cancel_event)
            marker.unlink()
        except BaseException:
            recover_import(db, docs, processed, db_path, marker)
            raise
    finally:
        if not marker.exists():
            shutil.rmtree(journal, ignore_errors=True)


def corpus_transaction(
    db: Any,
    *,
    name: str,
    docs: Path,
    processed: Path,
    db_path: Path,
    original_ids: list[str],
    expected_ids: set[str],
    sources: list[Path],
    cancel_event: Event | None,
):
    files: dict[str, Path | None] = {f"{name}/{source.name}": source for source in sources}
    if files:
        old = ArtifactStore.read_json(processed / CORPORA_DIRNAME / sanitize_corpus_name(name) / "manifest.json")
        known = {d["relative_path"]: d.get("normalized_sha1") for d in old.get("documents", [])}
        for relative, source in files.items():
            destination = document_target(docs, name, relative)
            if source and destination.exists():
                current = quick_text_signature(destination, docs)["normalized_sha1"]
                if current not in (known.get(relative), quick_text_signature(source, source.parent)["normalized_sha1"]):
                    raise RuntimeError(f"暂存期间原文发生变化，请重新核对：{relative}")
    return library_transaction(
        db,
        changes=[BookChange(name, original_ids, expected_ids, files)],
        docs=docs,
        processed=processed,
        db_path=db_path,
        cancel_event=cancel_event,
    )
