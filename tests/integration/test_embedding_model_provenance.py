"""A+B 回归测试:向量库的"真实 embedding 模型"与"配置标签"必须区分开。

场景(用户报告的那类问题):
  1. 用 model-A 建库 —— 向量是 model-A 算的,集合元数据记录的也是 model-A;
  2. 在设置页把 Embedding 模型改成 model-B 并保存 —— 配置标签立刻变成 model-B,
     但库里的向量仍然全是 model-A 算的;
  3. 此时:导出包必须按 model-A 标注,导入校验必须按 model-A 比对,
     并且要提醒用户"需要强制重建"。

Chroma 的行为(已实测):集合 metadata 只在**创建**时写入,之后打开时传入的新值会被忽略,
所以配置标签不能代表向量真实来源 —— 只能读持久化的元数据。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from langchain_chroma import Chroma
from langchain_core.documents import Document

import app_services
import retrieval.config as retrieval_config
from knowledge_base import package_service, workspace_service
from retrieval import vectorstore

COLLECTION = retrieval_config.CHROMA_COLLECTION_NAME
BUILT_MODEL = "model-that-built-the-index"
NEW_LABEL = "model-newly-chosen-in-settings"
OTHER_MODEL = "model-from-some-other-machine"


class _DummyEmbeddings:
    """只提供维度,不联网。"""

    def embed_documents(self, texts):
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

    def embed_query(self, text):
        return [0.1, 0.2, 0.3, 0.4]


def _build_index(chroma_dir, *, model: str = BUILT_MODEL) -> None:
    db = Chroma.from_documents(
        documents=[
            Document(page_content="正文一", metadata={"chunk_id": "1", "corpus_name": "测试库"}),
            Document(page_content="正文二", metadata={"chunk_id": "2", "corpus_name": "测试库"}),
        ],
        embedding=_DummyEmbeddings(),
        ids=["1", "2"],
        collection_name=COLLECTION,
        persist_directory=str(chroma_dir),
        collection_metadata={"description": "test", "embedding_model": model},
    )
    # 必须真正 close:Chroma 的共享 System 不会被 del / GC 释放,
    # 不关会在 Windows 上留下文件锁,也会掩盖"读取后是否释放"的回归。
    vectorstore.close_vector_db(db)


@pytest.fixture
def built_db(tmp_path, monkeypatch):
    """造一个"用 BUILT_MODEL 建好"的向量库,并把应用指向它。"""
    chroma_dir = tmp_path / "chroma_db"
    _build_index(chroma_dir)
    monkeypatch.setattr(vectorstore, "CHROMA_DB_DIR", str(chroma_dir))
    for module in (package_service, workspace_service):
        monkeypatch.setattr(module, "CHROMA_DB_DIR", str(chroma_dir))
    return chroma_dir


def _save_new_embedding_model(tmp_path, monkeypatch, model: str) -> None:
    """走设置页使用的原子保存路径。"""
    env_path = tmp_path / ".env"
    monkeypatch.setattr(app_services, "resolve_project_path", lambda _value, _default: env_path)
    monkeypatch.setenv("RAG_EMBEDDING_MODEL", model)
    monkeypatch.setattr(retrieval_config, "EMBEDDING_MODEL", retrieval_config.EMBEDDING_MODEL)
    monkeypatch.setitem(
        retrieval_config.COLLECTION_METADATA,
        "embedding_model",
        retrieval_config.COLLECTION_METADATA.get("embedding_model"),
    )
    app_services.save_runtime_settings({"RAG_EMBEDDING_MODEL": model})


def _write_package(path, *, model: str) -> None:
    """最小可用建库包:只需要 manifest 就能触发导入前的校验。"""
    manifest = {
        "package_type": app_services.PACKAGE_TYPE,
        "package_version": app_services.PACKAGE_VERSION,
        "app_name": "StoryRAG",
        "corpora": [{"corpus_name": "测试库", "document_count": 1, "chunk_count": 2, "relation_count": 0}],
        "embedding_model": model,
    }
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(app_services.PACKAGE_MANIFEST_NAME, json.dumps(manifest, ensure_ascii=False))


# --------------------------------------------------------------------------- #
# B:真实来源 = 持久化的集合元数据
# --------------------------------------------------------------------------- #


def test_read_collection_info_reports_recorded_model(built_db) -> None:
    info = vectorstore.read_collection_info()

    assert info.available is True
    assert info.embedding_model == BUILT_MODEL
    assert info.vector_count == 2


def test_read_collection_info_never_raises_on_missing_or_foreign_dir(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(vectorstore, "CHROMA_DB_DIR", str(tmp_path / "does_not_exist"))
    missing = vectorstore.read_collection_info()
    assert missing.available is False
    assert missing.embedding_model == ""

    foreign = tmp_path / "not_a_chroma_db"
    foreign.mkdir()
    monkeypatch.setattr(vectorstore, "CHROMA_DB_DIR", str(foreign))
    bogus = vectorstore.read_collection_info()
    assert bogus.available is False
    assert bogus.embedding_model == ""


def test_built_model_wins_over_newly_saved_config_label(built_db, tmp_path, monkeypatch) -> None:
    _save_new_embedding_model(tmp_path, monkeypatch, NEW_LABEL)

    # 配置标签已经变成新模型,但库里真实记录仍然是建库时的模型
    assert app_services.configured_embedding_model() == NEW_LABEL
    assert app_services.built_embedding_model() == BUILT_MODEL

    notice = app_services.embedding_model_change_notice(NEW_LABEL)
    assert BUILT_MODEL in notice
    assert NEW_LABEL in notice
    assert "强制重建" in notice


def test_notice_is_silent_when_model_matches_or_index_empty(built_db, tmp_path, monkeypatch) -> None:
    # 保存的就是建库时的模型 -> 不需要提醒
    _save_new_embedding_model(tmp_path, monkeypatch, BUILT_MODEL)
    assert app_services.embedding_model_change_notice(BUILT_MODEL) == ""

    # 库里没有数据 -> 不需要提醒
    monkeypatch.setattr(vectorstore, "CHROMA_DB_DIR", str(tmp_path / "empty_db"))
    assert app_services.embedding_model_change_notice("anything") == ""


def test_export_manifest_stamps_the_built_model_not_the_label(built_db, tmp_path, monkeypatch) -> None:
    _save_new_embedding_model(tmp_path, monkeypatch, NEW_LABEL)
    monkeypatch.setattr(package_service, "safe_load_processed_manifest", lambda: {"chunk_count": 2})
    monkeypatch.setattr(
        package_service,
        "_selected_corpora_for_package",
        lambda _names: [
            {"corpus_name": "测试库", "document_count": 1, "chunk_count": 2, "relation_count": 0}
        ],
    )
    monkeypatch.setattr(package_service, "load_vector_db", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(package_service, "close_vector_db", lambda _db: None)
    monkeypatch.setattr(
        package_service, "_validate_vector_counts", lambda _db, _corpora, **_kwargs: {"测试库": 2}
    )
    monkeypatch.setattr(package_service, "_write_selected_docs_to_zip", lambda _archive, _corpora: None)
    monkeypatch.setattr(package_service, "_write_selected_processed_to_zip", lambda _archive, _corpora: None)
    monkeypatch.setattr(package_service, "_write_directory_to_zip", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(package_service, "PROCESSED_DIR", tmp_path / "processed")

    target = tmp_path / "package.zip"
    app_services.export_knowledge_package(str(target), ["测试库"])

    with zipfile.ZipFile(target) as archive:
        manifest = json.loads(archive.read(app_services.PACKAGE_MANIFEST_NAME).decode("utf-8"))
    assert manifest["embedding_model"] == BUILT_MODEL


# --------------------------------------------------------------------------- #
# B:导入校验用真实模型比对
# --------------------------------------------------------------------------- #


def test_import_preflight_compares_against_the_built_model(built_db, tmp_path, monkeypatch) -> None:
    _save_new_embedding_model(tmp_path, monkeypatch, NEW_LABEL)
    package = tmp_path / "same_source.zip"
    _write_package(package, model=BUILT_MODEL)

    info = app_services.inspect_knowledge_package(package)

    assert info["embedding_model"] == BUILT_MODEL
    assert info["local_embedding_model"] == BUILT_MODEL  # 与包同源,校验通过
    assert info["configured_embedding_model"] == NEW_LABEL


def test_import_rejects_package_whose_source_model_differs(built_db, tmp_path, monkeypatch) -> None:
    _save_new_embedding_model(tmp_path, monkeypatch, NEW_LABEL)
    package = tmp_path / "foreign.zip"
    _write_package(package, model=OTHER_MODEL)

    with pytest.raises(ValueError, match="Embedding model mismatch"):
        app_services.import_knowledge_package(package)


def test_import_rejects_package_labelled_with_stale_config_value(built_db, tmp_path, monkeypatch) -> None:
    """旧版本导出的包会带"配置标签"而不是真实模型,现在应被拦下并提示重建。"""
    _save_new_embedding_model(tmp_path, monkeypatch, NEW_LABEL)
    package = tmp_path / "stale_label.zip"
    _write_package(package, model=NEW_LABEL)

    with pytest.raises(ValueError, match="Embedding model mismatch"):
        app_services.import_knowledge_package(package)


# --------------------------------------------------------------------------- #
# A:清空模型输入框也必须提醒(空值会回退成默认模型,同样可能与库不一致)
# --------------------------------------------------------------------------- #


def test_blank_embedding_model_still_triggers_a_rebuild_notice(built_db) -> None:
    """用户把 Embedding 模型清空并保存:生效的是默认模型,一样要提醒重建。

    旧实现 ``if not new_model: return ""`` 会因为"输入框是空的"而直接放弃提醒。
    """
    assert app_services.embedding_model() != BUILT_MODEL  # 默认模型与库里记录的不同

    notice = app_services.embedding_model_change_notice("")

    assert notice, "清空模型后生效的是默认模型,与库里的记录不同,必须提醒重建"
    assert BUILT_MODEL in notice


def test_clearing_a_previously_saved_model_still_warns_after_clearing(tmp_path, monkeypatch) -> None:
    """先保存 model-A、再清空输入框保存:生效模型变成默认值,必须提醒。

    旧实现 ``if embedding_model:`` 会让空值**跳过**派生常量同步,于是进程内继续用
    陈旧的 model-A;如果库正是 model-A 建的,比较结果就是"没变化",静默不提醒 ——
    而下一个进程实际会用默认模型去查旧向量。
    """
    chroma_dir = tmp_path / "chroma_db"
    _build_index(chroma_dir, model=NEW_LABEL)
    monkeypatch.setattr(vectorstore, "CHROMA_DB_DIR", str(chroma_dir))
    for module in (package_service, workspace_service):
        monkeypatch.setattr(module, "CHROMA_DB_DIR", str(chroma_dir))

    _save_new_embedding_model(tmp_path, monkeypatch, NEW_LABEL)
    assert app_services.configured_embedding_model() == NEW_LABEL

    _save_new_embedding_model(tmp_path, monkeypatch, "")

    # 进程内生效模型必须与"新进程会用的默认模型"一致
    assert app_services.configured_embedding_model() == "BAAI/bge-m3"
    assert app_services.embedding_model() == "BAAI/bge-m3"
    assert app_services.embedding_model_change_notice("") != ""


def test_blank_embedding_model_falls_back_to_default_in_a_new_process(tmp_path) -> None:
    """跨进程回归:``.env`` 里留下 ``RAG_EMBEDDING_MODEL=`` 时,新进程仍须落到默认模型。

    ``env_str`` 是 ``os.getenv(name, default)`` —— 变量**存在但为空**时拿到的是空串
    而不是默认值,所以"留空即回退默认"的承诺必须在常量处兜住,否则新进程会拿到
    空模型名,连请求都会失败。
    """
    repo_root = Path(__file__).resolve().parents[2]
    out_path = tmp_path / "child.json"
    log_path = tmp_path / "child.log"
    child_code = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "import env_loader\n"
        "env_loader.PROJECT_ROOT = Path(sys.argv[1]).parent\n"
        "from core.config import EMBEDDING_MODEL\n"
        "from retrieval.config import COLLECTION_METADATA, embedding_model\n"
        "json.dump({'constant': EMBEDDING_MODEL, 'live': embedding_model(),\n"
        "           'label': COLLECTION_METADATA.get('embedding_model')},\n"
        "          open(sys.argv[1], 'w', encoding='utf-8'))\n"
    )
    env = {**os.environ, "RAG_EMBEDDING_MODEL": ""}

    with open(log_path, "w", encoding="utf-8") as log:
        completed = subprocess.run(  # noqa: S603 — 固定用当前解释器跑固定代码
            [sys.executable, "-c", child_code, str(out_path)],
            cwd=str(repo_root),
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )

    assert completed.returncode == 0, log_path.read_text(encoding="utf-8")
    result = json.loads(out_path.read_text(encoding="utf-8"))
    assert result["constant"] == "BAAI/bge-m3"
    assert result["live"] == "BAAI/bge-m3"
    assert result["label"] == "BAAI/bge-m3"
