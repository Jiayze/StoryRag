from __future__ import annotations

import pytest

from knowledge_base import service, volume_service
from preprocessing.pipeline import _file_volume_metadata, preprocess_files
from preprocessing.schema import (
    ChapterArtifact,
    ChunkArtifact,
    PreprocessingResult,
    RelationArtifact,
    SourceDocumentArtifact,
)
from preprocessing.storage import load_corpus_result, persist_corpus_result


class FakeCollection:
    def __init__(self, rows: dict[str, dict]) -> None:
        self.rows = rows
        self.fail_updates = False

    def get(self, *, where: dict, include: list[str]) -> dict:
        corpus = where.get("corpus_name")
        selected = [row for row in self.rows.values() if row["metadatas"].get("corpus_name") == corpus]
        payload = {"ids": [row["id"] for row in selected]}
        if "documents" in include:
            payload["documents"] = [row["document"] for row in selected]
        if "metadatas" in include:
            payload["metadatas"] = [dict(row["metadatas"]) for row in selected]
        if "embeddings" in include:
            payload["embeddings"] = [list(row["embedding"]) for row in selected]
        return payload

    def update(self, *, ids: list[str], metadatas: list[dict]) -> None:
        if self.fail_updates:
            raise RuntimeError("metadata update failed")
        for chunk_id, metadata in zip(ids, metadatas, strict=False):
            self.rows[chunk_id]["metadatas"] = dict(metadata)

    def upsert(self, *, ids, documents, metadatas, embeddings) -> None:
        for chunk_id, document, metadata, embedding in zip(ids, documents, metadatas, embeddings, strict=False):
            self.rows[chunk_id] = {
                "id": chunk_id,
                "document": document,
                "metadatas": dict(metadata),
                "embedding": list(embedding),
            }


class FakeVectorDB:
    def __init__(self, rows: dict[str, dict]) -> None:
        self._collection = FakeCollection(rows)

    def delete(self, *, ids: list[str]) -> None:
        for chunk_id in ids:
            self._collection.rows.pop(chunk_id, None)


def test_file_volume_metadata_uses_only_filename_and_caller_order() -> None:
    assert _file_volume_metadata("番外1 雇佣骑士.txt", volume_index=7, volume_id="doc-7") == {
        "volume_id": "doc-7",
        "volume_label": "番外1 雇佣骑士",
        "volume_index": 7,
    }


def test_preprocess_files_uses_filename_for_single_file_even_with_part_heading(tmp_path) -> None:
    corpus_dir = tmp_path / "冰与火之歌"
    corpus_dir.mkdir()
    extra_file = corpus_dir / "番外1 雇佣骑士.txt"
    extra_file.write_text("第二部分\n邓肯走进城堡。\n第三部分\n邓肯离开城堡。", encoding="utf-8")

    result = preprocess_files([extra_file], base_dir=tmp_path, use_llm_enrichment=False)

    assert {(chunk.metadata["volume_label"], chunk.metadata["volume_index"]) for chunk in result.chunks} == {
        ("番外1 雇佣骑士", 1)
    }
    assert {chunk.metadata["volume_id"] for chunk in result.chunks} == {result.documents[0].doc_id}
    assert any(chunk.chapter_title == "第二部分" for chunk in result.chunks)


def _make_result(corpus_name: str = "测试库") -> PreprocessingResult:
    documents = []
    chapters = []
    chunks = []
    relations = []
    volumes = []
    for index, label in enumerate(("卷甲", "卷乙", "卷丙"), start=1):
        doc_id = f"doc-{index}"
        volume_id = f"volume-{index}"
        document = SourceDocumentArtifact(
            doc_id=doc_id,
            source_path=f"{corpus_name}/{label}.txt",
            relative_path=f"{corpus_name}/{label}.txt",
            doc_name=f"{label}.txt",
            corpus_name=corpus_name,
            encoding="utf-8",
            raw_sha1=f"raw-{index}",
            normalized_sha1=f"normalized-{index}",
            char_count=10,
            chapter_count=1,
            chunk_count=1,
            metadata={"volume_id": volume_id, "volume_label": label, "volume_index": index},
        )
        chapter = ChapterArtifact(
            chapter_id=f"chapter-{index}",
            doc_id=doc_id,
            source_path=document.source_path,
            doc_name=document.doc_name,
            corpus_name=corpus_name,
            title="正文",
            chapter_index=0,
            char_start=0,
            char_end=10,
            text="正文",
            summary="",
            metadata=dict(document.metadata),
        )
        chunk = ChunkArtifact(
            chunk_id=f"chunk-{index}",
            doc_id=doc_id,
            chapter_id=chapter.chapter_id,
            source_path=document.source_path,
            doc_name=document.doc_name,
            corpus_name=corpus_name,
            chapter_title="正文",
            chapter_index=0,
            chunk_index=index,
            char_start=0,
            char_end=10,
            text=f"正文 {label}",
            summary="",
            metadata={**document.metadata, "persons": [label]},
        )
        relation = RelationArtifact(
            relation_id=f"relation-{index}",
            doc_id=doc_id,
            chapter_id=chapter.chapter_id,
            source_path=document.source_path,
            doc_name=document.doc_name,
            corpus_name=corpus_name,
            person_a="甲",
            person_b="乙",
            relation_type="认识",
            evidence_chunk_ids=[chunk.chunk_id],
        )
        documents.append(document)
        chapters.append(chapter)
        chunks.append(chunk)
        relations.append(relation)
        volumes.append(
            {
                "volume_id": volume_id,
                "volume_label": label,
                "volume_index": index,
                "doc_id": doc_id,
                "doc_name": document.doc_name,
                "relative_path": document.relative_path,
            }
        )
    return PreprocessingResult(
        pipeline_version="test",
        generated_at="now",
        documents=documents,
        chapters=chapters,
        chunks=chunks,
        relations=relations,
        volumes=volumes,
    )


def _fake_rows(result: PreprocessingResult) -> dict[str, dict]:
    rows = {}
    for chunk in result.chunks:
        rows[chunk.chunk_id] = {
            "id": chunk.chunk_id,
            "document": chunk.text,
            "metadatas": {
                "corpus_name": chunk.corpus_name,
                "chunk_id": chunk.chunk_id,
                **chunk.metadata,
            },
            "embedding": [float(chunk.chunk_index)],
        }
    return rows


@pytest.fixture()
def persisted_result(tmp_path, monkeypatch):
    corpus = "测试库"
    docs = tmp_path / "knowledge_base" / corpus
    docs.mkdir(parents=True)
    result = _make_result(corpus)
    for document in result.documents:
        (docs / document.doc_name).write_text(document.doc_name, encoding="utf-8")
    processed = tmp_path / "processed"
    persist_corpus_result(corpus, result, processed)
    monkeypatch.setattr(volume_service, "PROCESSED_DIR", processed)
    monkeypatch.setattr(volume_service, "DOC_DIR", tmp_path / "knowledge_base")
    monkeypatch.setattr(volume_service, "ensure_processed_dir", lambda directory: directory)
    return corpus, result, FakeVectorDB(_fake_rows(result)), processed, docs


def test_reorder_persists_and_updates_existing_vector_metadata(persisted_result) -> None:
    corpus, _result, vector_db, processed, _docs = persisted_result
    ordered = volume_service.reorder_corpus_volumes(corpus, ["volume-3", "volume-1", "volume-2"], vector_db=vector_db)

    assert [volume["volume_index"] for volume in ordered] == [1, 2, 3]
    reloaded = load_corpus_result(corpus, processed)
    assert [volume["volume_id"] for volume in reloaded.volumes] == ["volume-3", "volume-1", "volume-2"]
    assert vector_db._collection.rows["chunk-3"]["metadatas"]["volume_index"] == 1
    assert vector_db._collection.rows["chunk-1"]["metadatas"]["volume_index"] == 2
    assert not list((processed / ".volume_transactions").iterdir())


def test_reloaded_volume_order_survives_a_later_incremental_plan(persisted_result, tmp_path) -> None:
    corpus, _result, vector_db, processed, _docs = persisted_result
    volume_service.reorder_corpus_volumes(corpus, ["volume-3", "volume-1", "volume-2"], vector_db=vector_db)
    reloaded = load_corpus_result(corpus, processed)
    new_path = tmp_path / "knowledge_base" / corpus / "卷丁.txt"
    new_path.write_text("新正文", encoding="utf-8")

    plan = service._incremental_volume_plan(reloaded, [new_path], tmp_path / "knowledge_base")

    assert plan[f"{corpus}/卷丁.txt"]["volume_index"] == 4
    assert [volume["volume_id"] for volume in reloaded.volumes] == ["volume-3", "volume-1", "volume-2"]


def test_delete_multiple_volumes_removes_every_artifact_and_continuously_renumbers(persisted_result) -> None:
    corpus, _result, vector_db, processed, docs = persisted_result
    outcome = volume_service.delete_corpus_volumes(corpus, ["volume-1", "volume-3"], vector_db=vector_db)

    assert outcome["deleted_count"] == 2
    reloaded = load_corpus_result(corpus, processed)
    assert [document.doc_id for document in reloaded.documents] == ["doc-2"]
    assert [chapter.doc_id for chapter in reloaded.chapters] == ["doc-2"]
    assert [chunk.doc_id for chunk in reloaded.chunks] == ["doc-2"]
    assert [relation.doc_id for relation in reloaded.relations] == ["doc-2"]
    assert [(volume["volume_id"], volume["volume_index"]) for volume in reloaded.volumes] == [("volume-2", 1)]
    assert set(vector_db._collection.rows) == {"chunk-2"}
    assert vector_db._collection.rows["chunk-2"]["metadatas"]["volume_index"] == 1
    assert not (docs / "卷甲.txt").exists()
    assert not (docs / "卷丙.txt").exists()
    assert (docs / "卷乙.txt").exists()
    assert not list((processed / ".volume_transactions").iterdir())


@pytest.mark.parametrize("role_metadata", [
    {"source_chunk_ids": ["chunk-1", "chunk-2"]},
    {"role_index_scope": "全文", "source_chunk_ids": ["chunk-2"]},
])
def test_delete_removes_stale_corpus_role_index(persisted_result, role_metadata) -> None:
    corpus, result, vector_db, processed, _docs = persisted_result
    global_index = ChunkArtifact(
        chunk_id="global-role-index",
        doc_id="synthetic-role-index",
        chapter_id="synthetic-role-chapter",
        source_path="synthetic",
        doc_name="角色总表",
        corpus_name=corpus,
        chapter_title="角色总表",
        chapter_index=-1,
        chunk_index=99,
        char_start=0,
        char_end=0,
        text="旧汇总",
        summary="旧汇总",
        metadata={"is_synthetic_role_index": True, **role_metadata},
    )
    result.chunks.append(global_index)
    persist_corpus_result(corpus, result, processed)
    vector_db._collection.rows.update(_fake_rows(result))

    volume_service.delete_corpus_volumes(corpus, ["volume-1"], vector_db=vector_db)

    reloaded = load_corpus_result(corpus, processed)
    assert "global-role-index" not in {chunk.chunk_id for chunk in reloaded.chunks}
    assert "global-role-index" not in vector_db._collection.rows


def test_delete_rolls_back_vectors_processed_and_sources_when_metadata_update_fails(persisted_result) -> None:
    corpus, result, vector_db, processed, docs = persisted_result
    vector_db._collection.fail_updates = True

    with pytest.raises(RuntimeError, match="metadata update failed"):
        volume_service.delete_corpus_volumes(corpus, ["volume-1", "volume-2"], vector_db=vector_db)

    reloaded = load_corpus_result(corpus, processed)
    assert [document.doc_id for document in reloaded.documents] == [document.doc_id for document in result.documents]
    assert set(vector_db._collection.rows) == {"chunk-1", "chunk-2", "chunk-3"}
    assert all((docs / document.doc_name).exists() for document in result.documents)
    assert not list((processed / ".volume_transactions").iterdir())


def test_delete_keeps_disk_backup_when_rollback_fails(persisted_result, monkeypatch) -> None:
    corpus, _result, vector_db, processed, _docs = persisted_result
    vector_db._collection.fail_updates = True

    def failed_restore(*_args):
        raise RuntimeError("rollback failed")

    monkeypatch.setattr(volume_service, "_restore_corpus_vectors", failed_restore)
    with pytest.raises(RuntimeError, match="rollback failed"):
        volume_service.delete_corpus_volumes(corpus, ["volume-1"], vector_db=vector_db)

    [backup] = (processed / ".volume_transactions").iterdir()
    assert (backup / "processed").is_dir()
    assert (backup / "docs" / "卷甲.txt").is_file()


def test_delete_confirmation_requires_exact_text() -> None:
    from desktop_app.dialogs import build_delete_confirmation_text

    expected = "我确认删除'卷甲'、'卷乙'且删除后无法恢复"
    assert build_delete_confirmation_text(["卷甲", "卷乙"]) == expected
    assert build_delete_confirmation_text(["卷甲"]) == "我确认删除'卷甲'且删除后无法恢复"
    assert expected != "我确认删除'卷甲'、'卷乙'且删除后无法恢复x"
