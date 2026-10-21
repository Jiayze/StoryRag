"""Late chunking 建库包必须保留编码来源并拒绝混合向量。"""

from __future__ import annotations

import json
import os
import zipfile
from types import SimpleNamespace

import pytest

import app_services
import retrieval.config as retrieval_config


MODEL = "BAAI/bge-m3"
API_SIGNATURE = {
    "embedding_model": MODEL,
    "embedding_mode": "api",
    "embedding_pooling": "provider",
    "late_chunking_window_tokens": 0,
    "late_chunking_overlap_tokens": 0,
}
LATE_SIGNATURE = {
    "embedding_model": MODEL,
    "embedding_mode": "late_chunking",
    "embedding_pooling": "mean",
    "late_chunking_window_tokens": 7000,
    "late_chunking_overlap_tokens": 500,
}


def _write_package(path, signature: dict) -> None:
    manifest = {
        "package_type": app_services.PACKAGE_TYPE,
        "package_version": app_services.PACKAGE_VERSION,
        "corpora": [{"corpus_name": "测试库", "chunk_count": 2}],
        **signature,
    }
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(app_services.PACKAGE_MANIFEST_NAME, json.dumps(manifest, ensure_ascii=False))


def _collection_info(signature: dict) -> SimpleNamespace:
    return SimpleNamespace(available=True, vector_count=2, **signature)


def test_legacy_manifest_is_interpreted_as_api() -> None:
    assert app_services._embedding_signature({"embedding_model": MODEL}) == API_SIGNATURE


def test_empty_api_collection_rejects_late_package_even_when_current_config_is_late(tmp_path, monkeypatch) -> None:
    package = tmp_path / "late.zip"
    _write_package(package, LATE_SIGNATURE)
    empty_collection = _collection_info(API_SIGNATURE)
    empty_collection.vector_count = 0
    monkeypatch.setattr(app_services, "read_collection_info", lambda: empty_collection)
    monkeypatch.setattr(app_services, "available_corpus_names", lambda: [])
    monkeypatch.setattr(retrieval_config, "embedding_collection_metadata", lambda: LATE_SIGNATURE.copy())

    with pytest.raises(ValueError, match="Embedding configuration mismatch"):
        app_services.import_knowledge_package(package)


def test_export_records_stored_late_encoding_even_when_current_config_is_api(tmp_path, monkeypatch) -> None:
    chroma_dir = tmp_path / "chroma_db"
    chroma_dir.mkdir()
    corpus = {"corpus_name": "测试库", "document_count": 1, "chunk_count": 2, "relation_count": 0}
    monkeypatch.setattr(app_services, "CHROMA_DB_DIR", str(chroma_dir))
    monkeypatch.setattr(app_services, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(app_services, "read_collection_info", lambda: _collection_info(LATE_SIGNATURE))
    monkeypatch.setattr(retrieval_config, "embedding_collection_metadata", lambda: API_SIGNATURE.copy())
    monkeypatch.setattr(app_services, "safe_load_processed_manifest", lambda: {"chunk_count": 2})
    monkeypatch.setattr(app_services, "_selected_corpora_for_package", lambda _: [corpus])
    monkeypatch.setattr(app_services, "load_vector_db", lambda: object())
    monkeypatch.setattr(app_services, "close_vector_db", lambda _: None)
    monkeypatch.setattr(app_services, "_validate_vector_counts", lambda *_args, **_kwargs: {"测试库": 2})
    monkeypatch.setattr(app_services, "_write_selected_docs_to_zip", lambda *_args: None)
    monkeypatch.setattr(app_services, "_write_selected_processed_to_zip", lambda *_args: None)
    monkeypatch.setattr(app_services, "_write_directory_to_zip", lambda *_args: None)

    target = tmp_path / "package.zip"
    app_services.export_knowledge_package(target)

    with zipfile.ZipFile(target) as archive:
        manifest = json.loads(archive.read(app_services.PACKAGE_MANIFEST_NAME))
    assert app_services._embedding_signature(manifest) == LATE_SIGNATURE


@pytest.mark.parametrize(
    ("package_signature", "local_signature"),
    [
        (LATE_SIGNATURE, API_SIGNATURE),
        (API_SIGNATURE, LATE_SIGNATURE),
        ({**LATE_SIGNATURE, "embedding_pooling": "cls"}, LATE_SIGNATURE),
        ({**LATE_SIGNATURE, "late_chunking_window_tokens": 6000}, LATE_SIGNATURE),
        ({**LATE_SIGNATURE, "late_chunking_overlap_tokens": 300}, LATE_SIGNATURE),
    ],
)
def test_import_rejects_different_encodings_with_same_model(
    tmp_path, monkeypatch, package_signature, local_signature,
) -> None:
    monkeypatch.setattr(app_services, "inspect_knowledge_package", lambda _: {
        **package_signature,
        "local_embedding_model": MODEL,
        "local_embedding_signature": local_signature,
        "conflicts": [],
    })

    with pytest.raises(ValueError, match="Embedding configuration mismatch"):
        app_services.import_knowledge_package(tmp_path / "package.zip")


def test_import_accepts_legacy_api_metadata_before_artifact_validation(tmp_path, monkeypatch) -> None:
    package = tmp_path / "legacy.zip"
    _write_package(package, {"embedding_model": MODEL})
    monkeypatch.setattr(app_services, "available_corpus_names", lambda: [])
    monkeypatch.setattr(app_services, "_built_embedding_signature", lambda: API_SIGNATURE.copy())
    monkeypatch.setattr(app_services, "_validate_imported_artifacts", lambda *_args: (
        _ for _ in ()
    ).throw(ValueError("artifact validation reached")))

    info = app_services.inspect_knowledge_package(package)
    assert app_services._embedding_signature(info) == API_SIGNATURE
    with pytest.raises(ValueError, match="artifact validation reached"):
        app_services.import_knowledge_package(package)


def test_import_rejects_manifest_that_mislabels_stored_vectors(tmp_path, monkeypatch) -> None:
    package = tmp_path / "mislabeled.zip"
    _write_package(package, LATE_SIGNATURE)
    monkeypatch.setattr(app_services, "available_corpus_names", lambda: [])
    monkeypatch.setattr(app_services, "_built_embedding_signature", lambda: LATE_SIGNATURE.copy())
    monkeypatch.setattr(app_services, "_validate_imported_artifacts", lambda *_args: None)
    monkeypatch.setattr(app_services, "read_collection_info", lambda _: _collection_info(API_SIGNATURE))
    monkeypatch.setattr(app_services, "_load_validated_import_payloads", lambda *_args: (
        _ for _ in ()
    ).throw(AssertionError("mislabeled vectors must not be loaded")))

    with pytest.raises(ValueError, match="does not match its stored vector collection"):
        app_services.import_knowledge_package(package)


def test_save_runtime_settings_preserves_late_chunking_parameters(tmp_path, monkeypatch) -> None:
    env_path = tmp_path / ".env"
    monkeypatch.setattr(app_services, "resolve_project_path", lambda *_args: env_path)
    settings = {
        "RAG_EMBEDDING_MODE": "late_chunking",
        "RAG_LATE_CHUNKING_MODEL": MODEL,
        "RAG_LATE_CHUNKING_WINDOW_TOKENS": "6000",
        "RAG_LATE_CHUNKING_OVERLAP_TOKENS": "300",
        "RAG_LATE_CHUNKING_CACHE_DIR": "cache/hf/hub",
        "RAG_LATE_CHUNKING_DEVICE": "cpu",
    }
    for key in settings:
        # 即使原值不存在也登记恢复动作,避免保存后的新增变量污染其他测试。
        monkeypatch.setenv(key, os.environ.get(key, ""))

    app_services.save_runtime_settings(settings)

    loaded = app_services.load_runtime_settings()
    for key, value in settings.items():
        assert os.environ[key] == value
        assert loaded[key] == value
        assert f"{key}={value}" in env_path.read_text(encoding="utf-8")


def test_local_late_chunking_build_does_not_require_api_key(monkeypatch) -> None:
    monkeypatch.setattr(retrieval_config, "embedding_mode", lambda: "late_chunking")
    monkeypatch.setattr(app_services, "ensure_embedding_key", lambda: (
        _ for _ in ()
    ).throw(AssertionError("local encoding must not require an API key")))

    app_services.ensure_build_runtime()
