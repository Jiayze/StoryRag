"""全局测试防护。"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import chromadb
import pytest

import env_loader

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_VECTOR_DB = (REPO_ROOT / "chroma_db").resolve()


def pytest_addoption(parser):
    parser.addoption("--real-corpus", action="store_true", help="Run the opt-in tests against local docs/.")


def pytest_configure(config):
    # Application modules still compute their path defaults during collection.
    sandbox = tempfile.TemporaryDirectory(prefix="storyrag-tests-")
    patch = pytest.MonkeyPatch()
    config.add_cleanup(sandbox.cleanup)
    config.add_cleanup(patch.undo)
    patch.setattr(env_loader, "PROJECT_ROOT", Path(sandbox.name))
    for key in list(os.environ):
        if key.startswith(("RAG_", "STORYRAG_", "DEEPSEEK_", "SILICONFLOW_")):
            patch.delenv(key)
    patch.setenv("QT_QPA_PLATFORM", "offscreen")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--real-corpus"):
        return
    for item in items:
        if item.get_closest_marker("real_corpus"):
            item.add_marker(pytest.mark.skip(reason="Requires --real-corpus and local docs/."))


@pytest.fixture(autouse=True)
def restore_process_environment(monkeypatch, tmp_path):
    original = os.environ.copy()
    monkeypatch.setattr(env_loader, "PROJECT_ROOT", tmp_path)
    yield
    for key in os.environ.keys() - original.keys():
        del os.environ[key]
    os.environ.update({key: value for key, value in original.items() if os.environ.get(key) != value})


@pytest.fixture(autouse=True)
def forbid_touching_the_real_vector_db(monkeypatch):
    """禁止任何测试打开仓库里真实的 ``chroma_db``。

    为什么需要这条硬保险:打开向量库(哪怕只是读集合元数据)就会让 Chroma 写
    ``chroma.sqlite3`` —— 等于测试改动了用户的真实数据文件;而且断言会变成
    "依赖本机库内容",换台机器就可能红。

    正确做法是把 ``CHROMA_DB_DIR`` 指向 ``tmp_path``(或用不存在的目录),
    这条 fixture 会在越界时直接失败并说明怎么改。
    """
    original = chromadb.PersistentClient

    def guarded(path=None, **kwargs):
        candidate = Path(path or ".").resolve()
        if candidate == REAL_VECTOR_DB or REAL_VECTOR_DB in candidate.parents:
            raise AssertionError(
                f"测试试图打开真实的向量库 {candidate};"
                "请把 CHROMA_DB_DIR / vectorstore.CHROMA_DB_DIR 指向 tmp_path 下的目录。"
            )
        if path is None:
            return original(**kwargs)
        return original(path=path, **kwargs)

    monkeypatch.setattr(chromadb, "PersistentClient", guarded)


@pytest.fixture(autouse=True)
def block_modal_dialogs(monkeypatch):
    """把 ``QMessageBox`` 的模态弹窗换成记录器:任何测试都不允许卡在弹窗上。

    Qt 的 ``QMessageBox.information/warning`` 是**阻塞式**静态调用(内部 exec() 等人点)。
    无头环境里没人能点,于是测试会一直挂到超时 —— 表现为"任务卡住"而不是"测试失败",
    极难定位(本仓库确实踩过一次:JSON 校验被绕过后,流程落到成功分支的弹窗,变异测试直接挂死)。

    需要断言弹窗内容的测试自己再 monkeypatch 一次即可(测试内的覆盖本 fixture)。
    ``question`` 统一返回 No:无人值守时破坏性确认按"取消"处理。
    """
    try:
        from PySide6.QtWidgets import QMessageBox
    except Exception:  # pragma: no cover - 无 PySide6 的环境照常跑非 UI 测试
        yield []
        return

    calls: list[tuple[str, tuple]] = []

    def _recorder(name):
        def _record(*args, **_kwargs):
            calls.append((name, args))
            return QMessageBox.StandardButton.No

        return staticmethod(_record)

    for _name in ("information", "warning", "critical", "question"):
        monkeypatch.setattr(QMessageBox, _name, _recorder(_name), raising=False)

    yield calls
