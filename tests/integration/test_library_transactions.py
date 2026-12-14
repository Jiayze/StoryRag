"""All files and Chroma databases here are synthetic and local to tmp_path."""

from __future__ import annotations

import hashlib
import json
import struct
import zipfile
from base64 import b64decode, b64encode
from functools import partial
from pathlib import Path
from threading import Event

import pytest
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from core import OperationCancelled
from knowledge_base import ingest_service as ingest, package_service as packages, service, transactions
from preprocessing.storage import list_corpora, load_aliases, load_corpus_result, save_aliases
from retrieval import close_vector_db, vectorstore
from storage.vector_repo import ChromaRepository


class OfflineEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        # Keep role summaries distinct even when they share none of the six marker words.
        markers = [float(word in text) for word in ("青铜钟", "旧木船", "银怀表", "冬雪", "秘信", "新地图")]
        # Unit basis vectors also make an exact round-trip assertion meaningful for cosine HNSW.
        index = hashlib.sha256(text.encode()).digest()[0] % 16
        return markers + [float(not any(markers) and i == index) for i in range(16)]


class Library:
    def __init__(self, root: Path):
        self.root = root
        self.docs = root / "docs"
        self.processed = root / "processed"
        self.chroma = root / "chroma"
        self.inbox = root / "inbox"
        self.inbox.mkdir(parents=True)

    def file(self, name: str, marker: str) -> Path:
        path = self.inbox / f"{name}.txt"
        path.write_text(f"第一章 初见\n林岚见到了{marker}。周明说：明天见。", encoding="utf-8")
        return path

    def add(self, *sources, book="甲书", **kwargs):
        return ingest.rebuild_knowledge_base_from_local_files(list(sources), corpus_name=book, **kwargs)

    def snapshot(self):
        files = {
            path.relative_to(self.root): hashlib.sha256(path.read_bytes()).digest()
            for root in (self.docs, self.processed)
            for path in root.rglob("*")
            if path.is_file() and not any(part.startswith(".ingest-") for part in path.parts)
        }
        db = vectorstore.load_vector_db(str(self.chroma))
        try:
            rows = db.get(include=["documents", "metadatas", "embeddings"])
            vectors = {
                key: (text, meta, vec.tolist())
                for key, text, meta, vec in zip(
                    rows["ids"], rows["documents"], rows["metadatas"], rows["embeddings"], strict=True
                )
            }
        finally:
            close_vector_db(db)
        return files, vectors


@pytest.fixture
def library(tmp_path, monkeypatch):
    lib = Library(tmp_path)
    for module in (service, ingest):
        monkeypatch.setattr(module, "DOC_DIR", lib.docs)
        monkeypatch.setattr(module, "PROCESSED_DIR", lib.processed)
    for module in (service, vectorstore):
        monkeypatch.setattr(module, "get_embedding_model", lambda **kwargs: OfflineEmbeddings())
    for func in ("build_corpus_vector_db", "update_corpus_vector_db_incremental", "rebuild_existing_corpus"):
        monkeypatch.setattr(
            ingest, func, partial(getattr(service, func), db_path=str(lib.chroma), use_llm_enrichment=False)
        )
    monkeypatch.setattr(ingest, "ensure_build_runtime", lambda: None)
    monkeypatch.setenv("RAG_EMBEDDING_MODE", "api")
    return lib


def add_books(lib):
    lib.add(lib.file("A", "青铜钟"), lib.file("B", "旧木船"))
    lib.add(lib.file("A", "秘信"), book="乙书")


def test_normal_import_preserves_unselected_files_and_searchable_vectors(library):
    lib = library
    add_books(lib)
    source = lib.file("C", "银怀表")
    preview = ingest.preview_incremental_update([source], corpus_name="甲书")
    assert preview["files"]["added"] == ["C.txt"]
    assert not preview["will_call_deepseek"]
    assert preview["will_call_embedding"]
    paths, count = lib.add(source)
    assert paths == [lib.docs / "甲书" / "C.txt"] and count == 4
    state = load_corpus_result("甲书", lib.processed)
    assert [d.doc_name for d in state.documents] == ["A.txt", "B.txt", "C.txt"]
    for group in (state.documents, state.chapters, state.chunks, state.relations):
        assert all(
            Path(row.source_path).is_relative_to(lib.docs) or row.source_path == "甲书/__role_index__" for row in group
        )
    assert all(d.metadata["base_dir"] == str(lib.docs) for d in state.documents)
    db = vectorstore.load_vector_db(str(lib.chroma))
    try:
        for word in ("青铜钟", "旧木船", "银怀表"):
            hits = db.similarity_search_with_score(word, k=40, filter={"corpus_name": "甲书"})
            hit, distance = hits[0]
            assert word in hit.page_content and distance < 0.01
            assert all(item.metadata["corpus_name"] == "甲书" for item, _ in hits)
            assert Path(hit.metadata["source"]).is_file()
    finally:
        close_vector_db(db)
    before = lib.snapshot()
    stats = ingest.update_corpus_incrementally([source], corpus_name="甲书")
    assert stats["skipped_files"] == 1 and not stats["saved_files"]
    assert lib.snapshot() == before
    lib.add(lib.file("A", "新地图"))
    assert "秘信" in (lib.docs / "乙书" / "A.txt").read_text(encoding="utf-8")
    after = load_corpus_result("甲书", lib.processed)
    assert {d.doc_name for d in after.documents} == {"A.txt", "B.txt", "C.txt"}
    assert {d.doc_name: d.metadata["volume_id"] for d in after.documents} == {
        d.doc_name: d.metadata["volume_id"] for d in state.documents
    }


@pytest.mark.parametrize("stage", ["copy", "write", "delete", "metadata", "persist", "source", "cancel", "silent"])
def test_failure_restores_both_books_and_all_original_vectors(library, monkeypatch, stage):
    lib = library
    add_books(lib)
    before = lib.snapshot()
    attempted = Event()
    cancel = Event()
    targets = {
        "copy": (ingest.shutil, "copy2"),
        "write": (service, "_add_documents"),
        "delete": (Chroma, "delete"),
        "metadata": (service, "_update_vector_metadata_from_result"),
        "persist": (service, "persist_corpus_result"),
        "source": (transactions, "atomic_copy"),
        "cancel": (service, "persist_corpus_result"),
        "silent": (service, "_add_documents"),
    }
    module, func = targets[stage]
    original = getattr(module, func)

    def injected(*args, **kwargs):
        if attempted.is_set():
            return original(*args, **kwargs)
        attempted.set()
        if stage == "silent":
            return None
        original(*args, **kwargs)
        if stage == "cancel":
            cancel.set()
            return None
        raise OSError("injected failure")

    monkeypatch.setattr(module, func, injected)
    error = {"silent": RuntimeError, "cancel": OperationCancelled}.get(stage, OSError)
    with pytest.raises(error):
        lib.add(lib.file("A", "新地图"), lib.file("C", "冬雪"), cancel_event=cancel)
    assert attempted.is_set()
    assert lib.snapshot() == before
    assert not list(lib.processed.glob(".ingest-*"))


def test_failed_rollback_is_restartable_and_blocks_new_writes(library, monkeypatch):
    lib = library
    add_books(lib)
    before = lib.snapshot()
    with monkeypatch.context() as m:

        def fail(*args, **kwargs):
            raise OSError("disk offline")

        m.setattr(service, "persist_corpus_result", fail)
        m.setattr(ChromaRepository, "upsert", fail)
        with pytest.raises(ExceptionGroup, match="回滚未完成"):
            lib.add(lib.file("A", "新地图"))
    assert len(transactions.pending_imports(lib.processed)) == 1
    with pytest.raises(RuntimeError, match="recover"):
        lib.add(lib.file("D", "冬雪"))
    service.recover_pending_imports(lib.docs, lib.processed, lib.chroma)
    assert lib.snapshot() == before
    assert not transactions.pending_imports(lib.processed)


def test_partial_rebuild_requires_explicit_removal_and_cannot_touch_another_book(library):
    lib = library
    add_books(lib)
    before = lib.snapshot()
    with pytest.raises(ValueError, match="移除"):
        service.build_corpus_vector_db("甲书", file_paths=[lib.docs / "甲书" / "A.txt"], db_path=str(lib.chroma))
    assert lib.snapshot() == before
    (lib.docs / "甲书" / "A.txt").unlink()
    removed = ingest.preview_rebuild("甲书")
    assert removed == ["甲书/A.txt"]
    with pytest.raises(ValueError, match="确认"):
        ingest.rebuild_selected_corpus("甲书")
    ingest.rebuild_selected_corpus("甲书", confirmed_removals=removed)
    assert len(load_corpus_result("甲书", lib.processed).documents) == 1
    assert "秘信" in (lib.docs / "乙书" / "A.txt").read_text(encoding="utf-8")


def test_invalid_sources_and_storage_collisions_rejected_before_modification(library):
    lib = library
    source = lib.file("A", "青铜钟")
    for name in ("..", "C:bad", "test/test", "con", " bad", "a."):
        with pytest.raises(ValueError):
            lib.add(source, book=name)
    with pytest.raises(ValueError):
        lib.add(source, source)
    with pytest.raises(ValueError):
        lib.add(source, lib.inbox / "missing.txt")
    assert not lib.chroma.exists()
    lib.add(source, book="甲 书")
    with pytest.raises(ValueError, match="名称冲突"):
        lib.add(source, book="甲_书")


def configure_package_workspace(lib, monkeypatch):
    monkeypatch.setattr(packages, "CHROMA_DB_DIR", str(lib.chroma))
    monkeypatch.setattr(vectorstore, "CHROMA_DB_DIR", str(lib.chroma))
    monkeypatch.setattr(packages, "DOC_DIR", lib.docs)
    monkeypatch.setattr(packages, "PROCESSED_DIR", lib.processed)
    monkeypatch.setattr(packages, "safe_list_processed_corpora", lambda: list_corpora(lib.processed))
    monkeypatch.setattr(
        packages, "available_corpus_names", lambda: [c["corpus_name"] for c in list_corpora(lib.processed)]
    )


def test_selected_package_is_portable_and_has_no_other_books_or_paths(library, monkeypatch):
    lib = library
    add_books(lib)
    aliases = {"甲书": [{"alias": "老林", "canonical": "林岚"}], "乙书": [{"alias": "乙书隐藏别名"}]}
    save_aliases(aliases, lib.processed)
    (lib.docs / "甲书" / "未入库.txt").write_text("未入库的秘密原文", encoding="utf-8")
    (lib.processed / "corpora" / "甲书" / "unrelated.json").write_text("unrelated note")
    configure_package_workspace(lib, monkeypatch)
    target = lib.root / "one.zip"
    before = lib.snapshot()
    monkeypatch.setattr(vectorstore, "get_embedding_model", lambda **_: pytest.fail("must not create a model"))
    stats = packages.export_knowledge_package(target, ["甲书"])
    assert stats["corpus_count"] == 1 and stats["document_count"] == 2
    with zipfile.ZipFile(target) as archive:
        assert archive.testzip() is None
        assert "docs/甲书/A.txt" in archive.namelist()
        assert "docs/甲书/B.txt" in archive.namelist()
        assert all("乙书" not in p and "未入库" not in p and "unrelated" not in p for p in archive.namelist())
        manifest = json.loads(archive.read(packages.PACKAGE_MANIFEST_NAME))
        assert manifest["package_version"] == 2
        assert set(p.split("/")[0] for p in archive.namelist()) == {
            packages.PACKAGE_MANIFEST_NAME,
            "docs",
            "processed",
            "vectors.jsonl",
        }
        assert "source_paths" not in manifest
        assert manifest["stats"]["vector_count"] == manifest["stats"]["chunk_count"]
        assert json.loads(archive.read("processed/aliases.json")) == {"甲书": aliases["甲书"]}
        for path in archive.namelist():
            raw = archive.read(path)
            for marker in (
                "秘信",
                "乙书",
                "乙书隐藏别名",
                "未入库的秘密原文",
                "unrelated note",
                lib.root.name,
                str(lib.root),
                lib.root.as_posix(),
                "storyrag-input-",
            ):
                assert marker.encode() not in raw, path
        header, *records = map(json.loads, archive.read("vectors.jsonl").splitlines())
    assert header == {"format": "float32-le", "signature": packages._embedding_signature(manifest)}
    expected = {k for k, (_t, m, _v) in before[1].items() if m["corpus_name"] == "甲书"}
    assert len(records) == len(expected) and {r["id"] for r in records} == expected
    for row in records:
        text, _, vector = before[1][row["id"]]
        assert row["document"] == text and not Path(row["metadata"]["source"]).is_absolute()
        assert b64decode(row["embedding"], validate=True) == struct.pack(f"<{len(vector)}f", *vector)
    dest = Library(lib.root / "restored")
    configure_package_workspace(dest, monkeypatch)
    assert packages.import_knowledge_package(target)["corpus_names"] == ["甲书"]
    assert load_aliases(dest.processed) == {"甲书": aliases["甲书"]}
    restored = load_corpus_result("甲书", dest.processed)
    assert all(
        Path(doc.source_path).is_relative_to(dest.docs) and Path(doc.source_path).is_file()
        for doc in restored.documents
    )
    db = packages.load_vector_db()
    try:
        rows2 = db.get(include=["metadatas", "documents", "embeddings"])
        assert set(rows2["ids"]) == expected
        for key, vec in zip(rows2["ids"], rows2["embeddings"], strict=True):
            assert vec.tolist() == before[1][key][2]
        hits = db.similarity_search_by_vector(OfflineEmbeddings().embed_query("青铜钟"), k=1)
        assert "青铜钟" in hits[0].page_content
        assert all(
            Path(row["source"]).is_relative_to(dest.docs) or row["source"] == "甲书/__role_index__"
            for row in rows2["metadatas"]
        )
    finally:
        close_vector_db(db)


def test_legacy_package_still_imports_from_its_chroma_collection(library, monkeypatch):
    lib = library
    lib.add(lib.file("A", "青铜钟"))
    configure_package_workspace(lib, monkeypatch)
    before = lib.snapshot()[1]
    target = lib.root / "legacy.zip"
    manifest = {
        "package_version": 1,
        "package_type": packages.PACKAGE_TYPE,
        "corpora": list_corpora(lib.processed),
        **packages._built_embedding_signature(),
    }
    with zipfile.ZipFile(target, "w") as archive:
        archive.writestr(packages.PACKAGE_MANIFEST_NAME, json.dumps(manifest))
        for root, member in ((lib.docs, "docs"), (lib.processed, "processed"), (lib.chroma, "chroma_db")):
            for path in root.rglob("*"):
                if path.is_file():
                    archive.write(path, Path(member) / path.relative_to(root))
    dest = Library(lib.root / "legacy-restored")
    configure_package_workspace(dest, monkeypatch)
    assert packages.import_knowledge_package(target)["corpus_names"] == ["甲书"]
    after = dest.snapshot()[1]
    assert before.keys() == after.keys()
    assert all(before[key][2] == after[key][2] for key in before)


@pytest.mark.parametrize("version", [0, 3, True, "2"])
def test_unknown_package_version_is_rejected_at_preview(tmp_path, version):
    path = tmp_path / "unknown.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            packages.PACKAGE_MANIFEST_NAME,
            json.dumps({"package_type": packages.PACKAGE_TYPE, "package_version": version}),
        )
    with pytest.raises(ValueError, match="Unsupported"):
        packages.inspect_knowledge_package(path)


def test_bad_vector_records_fail_before_opening_the_destination(library, monkeypatch):
    lib = library
    add_books(lib)
    configure_package_workspace(lib, monkeypatch)
    target = lib.root / "source.zip"
    packages.export_knowledge_package(target, ["甲书"])
    with zipfile.ZipFile(target) as archive:
        files = {p: archive.read(p) for p in archive.namelist()}
    header, *records = map(json.loads, files.pop("vectors.jsonl").splitlines())
    dest = Library(lib.root / "new")
    configure_package_workspace(dest, monkeypatch)
    monkeypatch.setattr(packages, "load_vector_db", lambda *_: pytest.fail("must finish preflight before opening a DB"))
    bad = lib.root / "bad.zip"
    for rows in (
        None,
        [header, *records[:-1]],
        [header, records[0], *records[:-1]],
        [dict(header, signature={}), *records],
        [header, dict(records[0], embedding="!"), *records[1:]],
        [header, dict(records[0], embedding="AAAAAA=="), *records[1:]],
        [header, dict(records[0], embedding=b64encode(struct.pack("<f", float("nan"))).decode()), *records[1:]],
        [header, dict(records[0], document="不符"), *records[1:]],
    ):
        with zipfile.ZipFile(bad, "w") as archive:
            for member, data in files.items():
                archive.writestr(member, data)
            if rows is not None:
                archive.writestr("vectors.jsonl", "\n".join(map(json.dumps, rows)))
        with pytest.raises(ValueError):
            packages.import_knowledge_package(bad)
        assert not dest.chroma.exists() and not dest.docs.exists()


def test_export_rejects_wrong_scope_changed_files_and_preserves_previous_zip(library, monkeypatch):
    lib = library
    lib.add(lib.file("A", "青铜钟"))
    configure_package_workspace(lib, monkeypatch)
    target = lib.root / "prev.zip"
    target.write_bytes(b"previous")
    for selection in ([], ["不存在"], ["甲书", "不存在"]):
        with pytest.raises(ValueError):
            packages.export_knowledge_package(target, selection)
    cancel = Event()
    original = packages.stage_package

    def cancel_after_copy(*args):
        result = original(*args)
        cancel.set()
        return result

    monkeypatch.setattr(packages, "stage_package", cancel_after_copy)
    with pytest.raises(OperationCancelled):
        packages.export_knowledge_package(target, ["甲书"], cancel_event=cancel)
    (lib.docs / "甲书" / "A.txt").write_text("changed")
    with pytest.raises(ValueError, match="原文"):
        packages.export_knowledge_package(target, ["甲书"])
    assert target.read_bytes() == b"previous"


def test_chapter_limit_excludes_future_and_synthetic_content_with_real_chroma(library, monkeypatch):
    from types import SimpleNamespace

    from qa import decomposition
    from qa.service import ask_story_question
    from retrieval import query, ranking
    from retrieval.reading import in_scope

    lib = library
    first = lib.file("A", "青铜钟")
    first.write_text("第一章 开始\n林岚敲响青铜钟。\n第二章 后来\n林岚取走银怀表。\n", encoding="utf-8")
    lib.add(first, lib.file("B", "冬雪"))
    limited = {"corpora": ["甲书"], "through": {"volume_index": 1, "chapter_index": 0}}

    def forbidden(*args, **kwargs):
        pytest.fail("restricted reading must not load full-book context")

    monkeypatch.setattr(query, "build_query_enricher", lambda **kwargs: None)
    monkeypatch.setattr(query, "relevant_alias_entries", forbidden)
    monkeypatch.setattr(decomposition, "relevant_alias_entries", forbidden)
    monkeypatch.setattr(query, "load_known_person_names", forbidden)
    monkeypatch.setattr(ranking, "load_relation_index", forbidden)
    requests = []

    def create(**kwargs):
        requests.append(kwargs["messages"])
        content = json.dumps(
            {
                "is_related": True,
                "answer": "林岚敲响青铜钟。",
                "reason": "原句",
                "evidence_quotes": ["林岚敲响青铜钟。"],
            }
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    db = vectorstore.load_vector_db(str(lib.chroma))
    try:
        result = ask_story_question(
            question="她敲响了什么？",
            vector_db=db,
            search_scope=limited,
            top_k=10,
            client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))),
            question_history=[{"role": "user", "content": "历史中的银怀表。"}],
            selected_contexts=[
                {"page_content": "以前看过冬雪", "metadata": {"corpus_name": "甲书", "volume_index": 2}}
            ],
        )
        assert len(requests) == 1
        prompt = requests[0][-1]["content"]
        assert "青铜钟" in prompt
        assert all(word not in prompt for word in ("银怀表", "冬雪", "角色总表"))
        assert all(in_scope(o["metadata"], limited) for o in result["followup_context_options"])
        assert result["validated_response"].citations[0].evidence_id == "E1"
        assert len(result["retrieval_result"].chunks) == 1
        assert not in_scope({"volume_index": 1, "chapter_index": -1, "corpus_name": "甲书"}, limited)
        assert not in_scope({"volume_index": 1, "chapter_index": 0, "corpus_name": "乙书"}, limited)
    finally:
        close_vector_db(db)


def test_cli_requires_scope_and_dry_run_does_not_open_the_database(library, monkeypatch, capsys):
    lib = library
    (lib.docs / "测试书").mkdir(parents=True)
    (lib.docs / "测试书" / "a.txt").write_text("nothing")
    monkeypatch.setattr(service, "_load_or_create_vector_db", lambda *_a, **_kw: pytest.fail("must not open"))
    service.main([])
    service.main(["--all", "--dry-run"])
    assert capsys.readouterr().out.count("a.txt") == 2
    assert not lib.chroma.exists() and not lib.processed.exists()


def test_package_overwrite_only_replaces_registered_txt_and_fails_on_edited_books(library, monkeypatch):
    lib = library
    add_books(lib)
    configure_package_workspace(lib, monkeypatch)
    package = lib.root / "replace.zip"
    packages.export_knowledge_package(package, ["甲书"])
    lib.add(lib.file("C", "冬雪"), lib.file("A", "银怀表"))
    folder = lib.docs / "甲书"
    notes = folder / "个人笔记.md"
    unindexed = folder / "未登记.txt"
    for path in (notes, unindexed):
        path.write_text("保留", encoding="utf-8")
    before = lib.snapshot()
    with pytest.raises(ValueError, match="conflicts"):
        packages.import_knowledge_package(package)
    assert before == lib.snapshot()
    packages.import_knowledge_package(package, overwrite_corpora=True)
    assert all(path.read_text(encoding="utf-8") == "保留" for path in (notes, unindexed))
    assert "青铜钟" in (folder / "A.txt").read_text(encoding="utf-8")
    assert not (folder / "C.txt").exists()
    assert "秘信" in (lib.docs / "乙书" / "A.txt").read_text(encoding="utf-8")
    (folder / "A.txt").write_text("后续编辑", encoding="utf-8")
    before = lib.snapshot()
    with pytest.raises(ValueError, match="已变更"):
        packages.import_knowledge_package(package, overwrite_corpora=True)
    assert before == lib.snapshot()


def test_package_rejects_unregistered_name_collision(library, monkeypatch):
    lib = library
    lib.add(lib.file("A", "青铜钟"))
    configure_package_workspace(lib, monkeypatch)
    target = lib.root / "one.zip"
    packages.export_knowledge_package(target)
    dest = Library(lib.root / "collision")
    configure_package_workspace(dest, monkeypatch)
    path = dest.docs / "甲书" / "A.txt"
    path.parent.mkdir(parents=True)
    path.write_text("未登记的原文", encoding="utf-8")
    with pytest.raises(ValueError, match="未登记"):
        packages.import_knowledge_package(target, overwrite_corpora=True)
    assert path.read_text(encoding="utf-8") == "未登记的原文"
    assert not any(f.is_file() for f in dest.processed.rglob("*"))
    assert not dest.chroma.exists()


@pytest.mark.parametrize("rollback_failure", [False, True])
def test_package_two_book_failure_recovers_exact_snapshot(library, monkeypatch, rollback_failure):
    lib = library
    add_books(lib)
    configure_package_workspace(lib, monkeypatch)
    target = lib.root / "all.zip"
    packages.export_knowledge_package(target)
    lib.add(lib.file("A", "新地图"), lib.file("C", "冬雪"))
    lib.add(lib.file("B", "青铜钟"), book="乙书")
    save_aliases({"乙书": [{"alias": "旧称", "canonical": "姓名"}]}, lib.processed)
    before = lib.snapshot()
    original = transactions.atomic_copy
    publish_count = 0

    def fail(source, destination):
        nonlocal publish_count
        if "package" in source.parts:
            publish_count += 1
            original(source, destination)
            if publish_count == 2:
                raise OSError("second published TXT failed")
        elif rollback_failure:
            raise OSError("rollback failed")
        else:
            original(source, destination)

    with monkeypatch.context() as m:
        m.setattr(transactions, "atomic_copy", fail)
        with pytest.raises(ExceptionGroup if rollback_failure else OSError):
            packages.import_knowledge_package(target, overwrite_corpora=True)
    assert publish_count == 2
    if rollback_failure:
        with pytest.raises(RuntimeError, match="recover"):
            lib.add(lib.file("D", "秘信"))
        assert service.recover_pending_imports(lib.docs, lib.processed, lib.chroma) == 1
    assert before == lib.snapshot()
    assert not list(lib.processed.glob(".ingest-*"))


def test_legacy_build_entry_cannot_erase_unselected_files_or_other_books(library):
    lib = library
    add_books(lib)
    before = lib.snapshot()
    kwargs = {"db_path": str(lib.chroma), "use_llm_enrichment": False}
    with pytest.raises(ValueError, match="移除"):
        service.build_vector_db_from_files([lib.docs / "甲书" / "A.txt"], **kwargs)
    assert lib.snapshot() == before
    added = lib.docs / "甲书" / "C.txt"
    added.write_text("第一章 冬雪", encoding="utf-8")
    db, written = service.build_vector_db_from_files([added], incremental=True, **kwargs)
    close_vector_db(db)
    assert written
    assert {doc.doc_name for doc in load_corpus_result("甲书", lib.processed).documents} == {"A.txt", "B.txt", "C.txt"}
    assert {k: v for k, v in lib.snapshot()[1].items() if v[1]["corpus_name"] == "乙书"} == {
        k: v for k, v in before[1].items() if v[1]["corpus_name"] == "乙书"
    }


def test_application_lock_covers_both_paths_even_with_different_settings(tmp_path):
    processed, database = tmp_path / "p", tmp_path / "db"
    with transactions.application_lock(processed, database):
        for other in ((processed, tmp_path / "db2"), (tmp_path / "p2", database)):
            with pytest.raises(RuntimeError, match="占用"), transactions.application_lock(*other):
                pytest.fail("another application opened the same workspace")
        with transactions.library_lock(processed), transactions.library_lock(processed):
            pass
    with transactions.application_lock(processed, database):
        pass


def test_cli_diagnostics_omit_credentials_and_provider_headers(monkeypatch, capsys):
    from scripts.build_corpus_db import print_diagnostics

    monkeypatch.setenv("DEEPSEEK_API_BASE", "https://name:private@test.invalid/secret?token=secret")
    monkeypatch.setenv("SILICONFLOW_API_BASE", "https://second.invalid/private")
    monkeypatch.setenv("RAG_EXTRA_HEADERS_JSON", '{"Authorization":"secret"}')
    monkeypatch.setenv("DEEPSEEK_API_KEY", "firstsix-hidden-last")
    assert print_diagnostics(expect_host="test.invalid")
    out = capsys.readouterr().out
    assert "test.invalid" in out and "second.invalid" in out
    assert not any(v in out for v in ("private", "secret", "firstsix", "last", "Authorization"))


def test_cosine_vectors_roundtrip_with_float32_precision_and_unchanged_rank(library, monkeypatch):
    lib = library
    query = OfflineEmbeddings.embed_query

    def decimal_vector(self, text):
        return query(self, text) + [0.123, 0.0456, 0.0789]

    monkeypatch.setattr(OfflineEmbeddings, "embed_query", decimal_vector)
    add_books(lib)
    before_files, before_rows = lib.snapshot()

    def fail(*args, **kwargs):
        raise OSError("force a rollback")

    monkeypatch.setattr(service, "persist_corpus_result", fail)
    with pytest.raises(OSError, match="rollback"):
        lib.add(lib.file("A", "新地图"))
    after_files, after_rows = lib.snapshot()
    assert before_files == after_files and before_rows.keys() == after_rows.keys()
    for key, (text, meta, embedding) in before_rows.items():
        assert (text, meta) == after_rows[key][:2]
        assert after_rows[key][2] == pytest.approx(embedding, abs=1e-7, rel=1e-6)
    db = vectorstore.load_vector_db(str(lib.chroma))
    try:
        for marker in ("青铜钟", "旧木船"):
            hit = db.similarity_search(marker, k=40, filter={"corpus_name": "甲书"})[0]
            assert marker in hit.page_content
    finally:
        close_vector_db(db)


def test_browser_catalog_rejects_same_count_wrong_ids_and_supports_old_chapters(library, monkeypatch):
    pytest.importorskip("fastapi")
    from knowledge_base import workspace_service
    from retrieval.reading import in_scope, limit_filter
    from web_api import library as catalog
    from web_api.contracts import Scope

    lib = library
    add_books(lib)
    for module in (workspace_service, catalog):
        monkeypatch.setattr(module, "CHROMA_DB_DIR", str(lib.chroma))
        monkeypatch.setattr(module, "PROCESSED_DIR", lib.processed)
    monkeypatch.setattr(workspace_service, "DOC_DIR", lib.docs)
    hidden = lib.docs / "未入库.txt"
    hidden.write_text("个人笔记", encoding="utf-8")
    snapshot = catalog.load_library()
    assert snapshot["indexed"] == 3 and snapshot["discovered"] == 4
    assert snapshot["unavailable"] == []
    assert len(catalog.require_book(snapshot, "甲书")["reading"]) == 2
    scope = catalog.validate_scope(snapshot, Scope(book="甲书", through={"volume_index": 1, "chapter_index": 0}))
    docs = load_corpus_result("甲书", lib.processed).documents
    assert scope["through"]["documents"] == [docs[0].doc_id]
    assert in_scope({"corpus_name": "甲书", "doc_id": docs[0].doc_id, "chapter_index": 0}, scope)
    assert not in_scope({"corpus_name": "甲书", "doc_id": docs[1].doc_id, "volume_index": 1, "chapter_index": 0}, scope)
    db = vectorstore.load_vector_db(str(lib.chroma))
    try:
        rows = db.get(where=limit_filter(scope), include=["metadatas", "documents"])
        assert rows["ids"] and all("青铜钟" in t for t in rows["documents"])
        both = catalog.validate_scope(snapshot, Scope(book="甲书", through={"volume_index": 2, "chapter_index": 0}))
        rows = db.get(where=limit_filter(both), include=["metadatas", "documents"])
        assert {"青铜钟", "旧木船"} == {m for m in ("青铜钟", "旧木船") if any(m in t for t in rows["documents"])}
        db.delete(ids=[rows["ids"][0]])
        db.add_texts(texts=["错误的块"], ids=["wrong-id"], metadatas=[{"corpus_name": "甲书"}])
    finally:
        close_vector_db(db)
    damaged = catalog.load_library()
    assert damaged["unavailable"] == ["甲书"]
    assert [b["name"] for b in damaged["books"]] == ["乙书"]
    assert damaged["indexed"] == 1


def test_old_profile_read_is_nondestructive_and_preserved_after_increment(library, monkeypatch):
    from knowledge_base import workspace_service
    from storage.artifact_store import ArtifactStore

    lib = library
    lib.add(lib.file("A", "青铜钟"))
    monkeypatch.setattr(workspace_service, "PROCESSED_DIR", lib.processed)
    folder = lib.processed / "corpora" / "甲书"
    path = folder / "documents.jsonl"
    records = list(ArtifactStore.iter_jsonl(path))
    records[0]["metadata"].pop("pipeline_version", None)
    records[0]["metadata"].update(chunk_size=710, chunk_overlap=55)
    ArtifactStore.write_jsonl(path, records)
    manifest = ArtifactStore.read_json(folder / "manifest.json")
    manifest["pipeline_version"] = "legacy"
    manifest.pop("preprocessing_profiles", None)
    ArtifactStore.write_json(folder / "manifest.json", manifest)
    before = lib.snapshot()
    legacy = workspace_service._with_profiles({"corpus_name": "甲书"})
    assert legacy["preprocessing_profiles"] == [
        {"pipeline_version": "legacy", "chunk_size": 710, "chunk_overlap": 55, "document_count": 1}
    ]
    assert lib.snapshot() == before
    lib.add(lib.file("B", "新地图"))
    (item,) = list_corpora(lib.processed)
    assert item["pipeline_version"] == "mixed"
    assert legacy["preprocessing_profiles"][0] in item["preprocessing_profiles"]
    assert sum(p["document_count"] for p in item["preprocessing_profiles"]) == 2


def test_external_edit_during_commit_is_never_overwritten_by_publish_or_rollback(library, monkeypatch):
    lib = library
    add_books(lib)
    before = lib.snapshot()
    original = service.persist_corpus_result
    target = lib.docs / "甲书" / "A.txt"

    def edit_after_index(*args, **kwargs):
        original(*args, **kwargs)
        target.write_text("编辑器里尚未入库的手工修改", encoding="utf-8")

    monkeypatch.setattr(service, "persist_corpus_result", edit_after_index)
    with pytest.raises(RuntimeError, match="导入期间原文发生变化"):
        lib.add(lib.file("A", "银怀表"))
    assert target.read_text(encoding="utf-8") == "编辑器里尚未入库的手工修改"
    after = lib.snapshot()
    assert after[1] == before[1]
    assert {p for p in before[0] if before[0][p] != after[0][p]} == {target.relative_to(lib.root)}
    assert not transactions.pending_imports(lib.processed)
    with pytest.raises(ValueError, match="本地修改"):
        ingest.preview_incremental_update([lib.file("A", "新地图")], corpus_name="甲书")


def test_txt_collision_with_unindexed_file_can_only_index_preserved_content(library):
    lib = library
    path = lib.docs / "甲书" / "A.txt"
    path.parent.mkdir(parents=True)
    path.write_text("第一章 初见\n青铜钟响了。", encoding="utf-8")
    with pytest.raises(ValueError, match="未登记"):
        lib.add(lib.file("A", "新地图"))
    assert "青铜钟" in path.read_text(encoding="utf-8")
    lib.add(path)
    assert load_corpus_result("甲书", lib.processed).documents[0].doc_name == "A.txt"


def test_cli_volume_order_and_exact_delete_confirmation(library, monkeypatch, capsys):
    from knowledge_base import volume_service

    lib = library
    add_books(lib)
    monkeypatch.setattr(service, "CHROMA_DB_DIR", str(lib.chroma))
    monkeypatch.setattr(volume_service, "DOC_DIR", lib.docs)
    monkeypatch.setattr(volume_service, "PROCESSED_DIR", lib.processed)
    monkeypatch.setattr(volume_service, "_load_or_create_vector_db", lambda _: vectorstore.load_vector_db(str(lib.chroma)))
    args = ["--corpus", "甲书"]
    service.main([*args, "--list-volumes"])
    first, second = [v["volume_id"] for v in load_corpus_result("甲书", lib.processed).volumes]
    assert f"1\t{first}\t甲书/A.txt" in capsys.readouterr().out
    service.main([*args, "--reorder", second, first])
    assert [v["volume_id"] for v in load_corpus_result("甲书", lib.processed).volumes] == [second, first]
    before = lib.snapshot()
    expected = "我确认删除原文和索引'甲书/A.txt'且操作无法撤销"
    monkeypatch.setattr("builtins.input", lambda _: expected + "x")
    service.main([*args, "--delete-volumes", first])
    assert lib.snapshot() == before
    monkeypatch.setattr("builtins.input", lambda _: expected)
    service.main([*args, "--delete-volumes", first])
    assert not (lib.docs / "甲书" / "A.txt").exists()
    assert (lib.docs / "乙书" / "A.txt").is_file()
    assert [v["volume_id"] for v in load_corpus_result("甲书", lib.processed).volumes] == [second]


def test_cli_rebuild_rechecks_missing_files_before_removing(library, monkeypatch):
    lib = library
    add_books(lib)
    monkeypatch.setattr(service, "CHROMA_DB_DIR", str(lib.chroma))
    missing = lib.docs / "甲书" / "A.txt"
    missing.unlink()
    args = ["--corpus", "甲书", "--rebuild", "--confirm-removals"]
    expected = "我确认移除缺卷索引'甲书/A.txt'且操作无法撤销"

    def restore_while_prompted(prompt):
        assert expected in prompt
        missing.write_text("旧木船", encoding="utf-8")
        return expected

    monkeypatch.setattr("builtins.input", restore_while_prompted)
    with pytest.raises(ValueError, match="重新确认"):
        service.main(args)
    assert len(load_corpus_result("甲书", lib.processed).documents) == 2
    missing.unlink()
    monkeypatch.setattr("builtins.input", lambda _: expected)
    service.main(args)
    assert [d.doc_name for d in load_corpus_result("甲书", lib.processed).documents] == ["B.txt"]


def test_cli_import_zip_requires_confirmation_for_conflicts(library, monkeypatch):
    lib = library
    add_books(lib)
    configure_package_workspace(lib, monkeypatch)
    monkeypatch.setattr(service, "CHROMA_DB_DIR", str(lib.chroma))
    archive = lib.root / "book.zip"
    packages.export_knowledge_package(archive, ["甲书"])
    lib.add(lib.file("A", "新地图"))
    before = lib.snapshot()
    monkeypatch.setattr("builtins.input", lambda _: "")
    service.main(["--import-zip", str(archive)])
    assert lib.snapshot() == before
    monkeypatch.setattr("builtins.input", lambda _: "我确认整书替换'甲书'且操作无法撤销")
    service.main(["--import-zip", str(archive)])
    assert "青铜钟" in (lib.docs / "甲书" / "A.txt").read_text(encoding="utf-8")
    assert "秘信" in (lib.docs / "乙书" / "A.txt").read_text(encoding="utf-8")
