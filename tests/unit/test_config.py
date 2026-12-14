from __future__ import annotations

import pytest

import env_loader
from core import config
from core.settings import SettingsStore, get_settings


def test_env_int_invalid_value_raises_value_error(monkeypatch) -> None:
    monkeypatch.setenv("STORYRAG_TEST_INT", "not-an-int")

    with pytest.raises(ValueError):
        config.env_int("STORYRAG_TEST_INT", 3)


def test_env_float_invalid_value_raises_value_error(monkeypatch) -> None:
    monkeypatch.setenv("STORYRAG_TEST_FLOAT", "not-a-float")

    with pytest.raises(ValueError):
        config.env_float("STORYRAG_TEST_FLOAT", 0.5)


def test_empty_max_distance_is_unbounded(monkeypatch) -> None:
    monkeypatch.setenv("RAG_MAX_DISTANCE", "")
    assert not get_settings().get("RAG_MAX_DISTANCE")


def test_settings_snapshot_is_immutable_and_save_is_atomic(tmp_path, monkeypatch) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text("# keep\nRAG_TOP_K=4\n", encoding="utf-8")
    store = SettingsStore(env_path, environ={"RAG_TOP_K": "5"})
    before = store.snapshot()

    store.save({"RAG_TOP_K": "8", "RAG_EXPAND_NEIGHBORS": "false"})
    saved = store.snapshot()
    assert before.get("RAG_TOP_K") == "5"
    assert saved.get("RAG_TOP_K") == "8"
    assert not saved.expand_neighbors
    assert env_path.read_text(encoding="utf-8").startswith("# keep\n")

    def fail_replace(*_args):
        raise PermissionError("could not replace settings")

    monkeypatch.setattr("core.settings.os.replace", fail_replace)
    with pytest.raises(PermissionError, match="could not replace settings"):
        store.save({"RAG_TOP_K": "9"})
    assert store.snapshot() is saved
    assert list(tmp_path.iterdir()) == [env_path]


def test_frozen_paths_use_local_app_data_or_portable_marker(tmp_path, monkeypatch) -> None:
    bin_dir = tmp_path / "install"
    bin_dir.mkdir()
    app_data = tmp_path / "local"
    monkeypatch.setattr(env_loader.sys, "frozen", True, raising=False)
    monkeypatch.setattr(env_loader.sys, "executable", str(bin_dir / "StoryRAGDesktop.exe"))
    monkeypatch.setenv("LOCALAPPDATA", str(app_data))

    assert get_settings().paths.docs == app_data / "StoryRAG" / "docs"

    (bin_dir / env_loader.PORTABLE_MARKER).touch()
    assert get_settings().paths.env_file == bin_dir / "data" / ".env"


def test_wheel_paths_keep_books_and_settings_outside_site_packages(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(env_loader, "PROJECT_ROOT", tmp_path / "Lib" / "site-packages")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "user-data"))
    assert get_settings().paths.env_file == tmp_path / "user-data" / "StoryRAG" / ".env"


def test_data_directory_override_opens_existing_settings_and_library(tmp_path, monkeypatch) -> None:
    root = tmp_path / "portable" / "data"
    root.mkdir(parents=True)
    (root / ".env").write_text("RAG_DOC_DIR=existing-books\n", encoding="utf-8")
    monkeypatch.setenv("STORYRAG_DATA_DIR", str(root))
    assert get_settings().paths.docs == root / "existing-books"
    assert env_loader.resolve_project_path(None, "processed") == root / "processed"
    monkeypatch.setenv("STORYRAG_DATA_DIR", str(root / "missing"))
    with pytest.raises(ValueError, match="STORYRAG_DATA_DIR"):
        get_settings()
