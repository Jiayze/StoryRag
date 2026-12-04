from __future__ import annotations

import json
import stat
import zipfile

import pytest

from core.zip_files import package_path_parts, safe_extract_zip
from knowledge_base import package_service
from retrieval import COLLECTION_METADATA, vectorstore


class _FakeCollection:
    def __init__(self, payloads: dict[str, dict]) -> None:
        self.payloads = payloads

    def get(self, *, where: dict, include: list[str]) -> dict:
        return self.payloads.get(str(where.get("corpus_name", "")), {"ids": []})


class _FakeDb:
    def __init__(self, payloads: dict[str, dict]) -> None:
        self._collection = _FakeCollection(payloads)


def _write_package(zip_path, manifest: dict) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(package_service.PACKAGE_MANIFEST_NAME, json.dumps(manifest, ensure_ascii=False))


def test_read_package_manifest_missing_file(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        package_service._read_package_manifest(tmp_path / "missing.zip")


def test_read_package_manifest_rejects_missing_manifest(tmp_path) -> None:
    package_path = tmp_path / "empty.zip"
    with zipfile.ZipFile(package_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("other.json", "{}")

    with pytest.raises(ValueError, match="missing package manifest"):
        package_service._read_package_manifest(package_path)


def test_read_package_manifest_rejects_wrong_package_type(tmp_path) -> None:
    package_path = tmp_path / "wrong-type.zip"
    _write_package(package_path, {"package_type": "other"})

    with pytest.raises(ValueError, match="not a StoryRAG knowledge package"):
        package_service._read_package_manifest(package_path)


@pytest.mark.parametrize("name", ["../evil.txt", "/abs/evil.txt", r"docs\file.txt", "C:drive", "docs/NUL.txt"])
def test_rejects_nonportable_package_paths(name) -> None:
    with pytest.raises(ValueError, match="Invalid package path"):
        package_path_parts(name)


def test_import_rejects_unsupported_zip_entry_before_loading_artifacts(tmp_path, monkeypatch) -> None:
    package_path = tmp_path / "package.zip"
    _write_package(package_path, {"package_type": package_service.PACKAGE_TYPE})
    link = zipfile.ZipInfo("docs/基地/shortcut")
    link.create_system = 3
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(package_path, "a") as archive:
        archive.writestr(link, "target.txt")
    monkeypatch.setattr(package_service, "inspect_knowledge_package", lambda _: {})

    with pytest.raises(ValueError, match="Unsupported zip entry type"):
        package_service.import_knowledge_package(package_path)


def test_safe_extraction_limits_size_and_preserves_valid_nested_paths(tmp_path) -> None:
    package_path = tmp_path / "package.zip"
    target = tmp_path / "package"
    target.mkdir()
    with zipfile.ZipFile(package_path, "w") as archive:
        archive.writestr("docs/基地/第一卷.txt", "book")

    with zipfile.ZipFile(package_path) as archive:
        with pytest.raises(ValueError, match="uncompressed size limit"):
            safe_extract_zip(archive, target, max_total_bytes=3)
        assert not list(target.iterdir())
        safe_extract_zip(archive, target, max_total_bytes=4)

    assert (target / "docs" / "基地" / "第一卷.txt").read_text(encoding="utf-8") == "book"


def test_import_knowledge_package_rejects_embedding_model_mismatch(tmp_path, monkeypatch) -> None:
    package_path = tmp_path / "mismatch.zip"
    # 本地模型名现在来自**持久化的集合元数据**(built_embedding_model),不再来自配置标签;
    # 必须把向量库目录指向一个不存在的路径,否则这个用例会去打开开发机上真实的
    # chroma_db(既污染真实数据文件,又让断言依赖本机库内容)。
    monkeypatch.setattr(package_service, "CHROMA_DB_DIR", str(tmp_path / "no_such_db"))
    monkeypatch.setattr(vectorstore, "CHROMA_DB_DIR", str(tmp_path / "no_such_db"))
    monkeypatch.setitem(COLLECTION_METADATA, "embedding_model", "local-model")
    local_model = str(COLLECTION_METADATA.get("embedding_model"))
    package_model = f"{local_model}-different"
    _write_package(
        package_path,
        {
            "package_type": package_service.PACKAGE_TYPE,
            "package_version": package_service.PACKAGE_VERSION,
            "embedding_model": package_model,
            "corpora": [],
        },
    )

    with pytest.raises(ValueError, match="Embedding model mismatch"):
        package_service.import_knowledge_package(package_path)


def test_validate_vector_counts_rejects_missing_vectors() -> None:
    vector_db = _FakeDb({"基地": {"ids": ["chunk-1"]}})

    with pytest.raises(ValueError, match=r"基地: processed=2, vectors=1"):
        package_service._validate_vector_counts(
            vector_db,
            [{"corpus_name": "基地", "chunk_count": 2}],
            source_label="Knowledge package",
        )


def test_export_rejects_incomplete_workspace_and_closes_db(tmp_path, monkeypatch) -> None:
    db_dir = tmp_path / "chroma_db"
    db_dir.mkdir()
    target = tmp_path / "package.zip"
    vector_db = _FakeDb({"基地": {"ids": []}})
    closed = []
    corpus = {"corpus_name": "基地", "storage_name": "基地", "chunk_count": 2}

    monkeypatch.setattr(package_service, "CHROMA_DB_DIR", str(db_dir))
    monkeypatch.setattr(package_service, "safe_load_processed_manifest", lambda: {"chunk_count": 2})
    monkeypatch.setattr(package_service, "_selected_corpora_for_package", lambda _: [corpus])
    monkeypatch.setattr(package_service, "load_vector_db", lambda: vector_db)
    monkeypatch.setattr(package_service, "close_vector_db", closed.append)

    with pytest.raises(ValueError, match="Current workspace is incomplete"):
        package_service.export_knowledge_package(target)

    assert closed == [vector_db]
    assert not target.exists()


def test_import_preflight_failure_does_not_open_local_db(tmp_path, monkeypatch) -> None:
    package_path = tmp_path / "package.zip"
    corpus = {"corpus_name": "基地", "storage_name": "基地", "chunk_count": 2}
    _write_package(
        package_path,
        {
            "package_type": package_service.PACKAGE_TYPE,
            "package_version": package_service.PACKAGE_VERSION,
            "embedding_model": str(COLLECTION_METADATA.get("embedding_model", "")),
            "corpora": [corpus],
        },
    )

    monkeypatch.setattr(
        package_service,
        "inspect_knowledge_package",
        lambda _: {
            "corpora": [corpus],
            "conflicts": [],
            "embedding_model": str(COLLECTION_METADATA.get("embedding_model", "")),
            "local_embedding_model": str(COLLECTION_METADATA.get("embedding_model", "")),
        },
    )
    monkeypatch.setattr(package_service, "_validate_imported_artifacts", lambda *_: None)
    monkeypatch.setattr(
        package_service,
        "_load_validated_import_payloads",
        lambda *_: (_ for _ in ()).throw(ValueError("missing vectors")),
    )
    monkeypatch.setattr(
        package_service,
        "load_vector_db",
        lambda: (_ for _ in ()).throw(AssertionError("local DB must not open before preflight")),
    )

    with pytest.raises(ValueError, match="missing vectors"):
        package_service.import_knowledge_package(package_path)


def test_imported_vector_db_is_closed_when_validation_fails(tmp_path, monkeypatch) -> None:
    imported_dir = tmp_path / "chroma_db"
    imported_dir.mkdir()
    vector_db = _FakeDb({"基地": {"ids": ["chunk-1"]}})
    closed = []

    monkeypatch.setattr(package_service, "load_vector_db", lambda _: vector_db)
    monkeypatch.setattr(package_service, "close_vector_db", closed.append)

    with pytest.raises(ValueError, match="Knowledge package is incomplete"):
        package_service._load_validated_import_payloads(
            imported_dir,
            [{"corpus_name": "基地", "chunk_count": 2}],
        )

    assert closed == [vector_db]


def test_validate_imported_artifacts_rejects_chunk_count_mismatch(tmp_path) -> None:
    chunks_dir = tmp_path / "processed" / package_service.CORPORA_DIRNAME / "基地"
    chunks_dir.mkdir(parents=True)
    (chunks_dir / "chunks.jsonl").write_text('{"chunk_id":"chunk-1"}\n', encoding="utf-8")
    source_dir = tmp_path / "docs" / "基地"
    source_dir.mkdir(parents=True)
    (source_dir / "基地.txt").write_text("text", encoding="utf-8")

    with pytest.raises(ValueError, match=r"manifest=2, chunks.jsonl=1"):
        package_service._validate_imported_artifacts(
            tmp_path,
            [
                {
                    "corpus_name": "基地",
                    "storage_name": "基地",
                    "chunk_count": 2,
                    "documents": [{"relative_path": "基地/基地.txt"}],
                }
            ],
        )
