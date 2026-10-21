"""桌面端对话框与建库操作区布局的回归测试(无需真实显示器)。

覆盖两类前端问题:
1. “导入本地 TXT 并建库”的目标选择必须是二选一：只显示当前模式对应的输入区。
2. “强制重建”不再把知识库下拉框摆在主界面，而是点按钮后再选库，并与“管理别名”同排。
"""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from desktop_app.dialogs import CorpusPickerDialog, CorpusTargetDialog  # noqa: E402


@pytest.fixture(scope="module")
def qt_app():
    try:
        app = QApplication.instance() or QApplication([])
    except Exception as exc:  # pragma: no cover - 无可用 Qt 平台插件时跳过
        pytest.skip(f"Qt application unavailable: {exc}")
    return app


def test_import_target_shows_only_the_selected_mode(qt_app) -> None:
    dialog = CorpusTargetDialog(["哈利波特", "庆余年"])

    # 默认“新建知识库”：只显示新建输入区
    assert dialog.new_radio.isChecked() is True
    assert dialog.new_box.isHidden() is False
    assert dialog.existing_box.isHidden() is True

    dialog.existing_radio.setChecked(True)
    assert dialog.new_box.isHidden() is True
    assert dialog.existing_box.isHidden() is False
    assert dialog.selected_corpus_name() == "哈利波特"

    dialog.new_radio.setChecked(True)
    assert dialog.new_box.isHidden() is False
    assert dialog.existing_box.isHidden() is True
    dialog.new_name_input.setText("新书")
    assert dialog.selected_corpus_name() == "新书"


def test_import_target_locked_to_existing_hides_new_option(qt_app) -> None:
    dialog = CorpusTargetDialog(["哈利波特"], locked_mode="existing")

    assert dialog.new_radio.isHidden() is True
    assert dialog.existing_radio.isChecked() is True
    assert dialog.new_box.isHidden() is True
    assert dialog.existing_box.isHidden() is False
    assert dialog.selected_corpus_name() == "哈利波特"


def test_import_target_without_existing_corpora_disables_picker(qt_app) -> None:
    dialog = CorpusTargetDialog([], locked_mode="existing")

    assert dialog.existing_combo.isEnabled() is False
    assert dialog.selected_corpus_name() == ""


def test_import_target_ok_button_tracks_the_required_input(qt_app) -> None:
    from PySide6.QtWidgets import QDialogButtonBox

    dialog = CorpusTargetDialog(["哈利波特"])
    ok_button = dialog.buttons.button(QDialogButtonBox.Ok)

    assert ok_button is not None
    assert ok_button.isEnabled() is False, "新建知识库名称为空时不应允许确定"

    dialog.new_name_input.setText("新书")
    assert ok_button.isEnabled() is True

    dialog.existing_radio.setChecked(True)
    assert ok_button.isEnabled() is True


def test_corpus_picker_returns_current_selection(qt_app) -> None:
    picker = CorpusPickerDialog(["哈利波特", "庆余年"], title="选择要强制重建的知识库", label="重建目标")

    assert picker.selected_corpus_name() == "哈利波特"
    picker.corpus_combo.setCurrentIndex(1)
    assert picker.selected_corpus_name() == "庆余年"


def _window_without_workspace_refresh(monkeypatch, window_module):
    monkeypatch.setattr(window_module.StoryRagWindow, "refresh_workspace", lambda self: None)
    return window_module.StoryRagWindow(auto_refresh_models=False)


def test_settings_tab_exposes_the_custom_headers_field(qt_app, monkeypatch) -> None:
    """自定义请求头必须能在设置页填写,否则用户无法为 opencode 之类接口补充请求头。"""
    from desktop_app import window as window_module

    window = _window_without_workspace_refresh(monkeypatch, window_module)

    assert "RAG_EXTRA_HEADERS_JSON" in window.settings_inputs
    assert "RAG_EXTRA_HEADERS_JSON" in window_module.SettingsDialog.FIELD_LABELS
    assert window_module.SettingsDialog.FIELD_HINTS.get("RAG_EXTRA_HEADERS_JSON")


def test_save_settings_warns_when_embedding_model_needs_a_rebuild(qt_app, monkeypatch) -> None:
    """保存设置后,若 embedding 模型与向量库真实模型不一致,必须给出重建提醒。"""
    from desktop_app import window as window_module

    window = _window_without_workspace_refresh(monkeypatch, window_module)
    monkeypatch.setattr(window, "refresh_model_options", lambda **_kwargs: None)
    monkeypatch.setattr(window_module, "save_runtime_settings", lambda _settings: None)

    warnings: list[tuple] = []
    infos: list[tuple] = []
    monkeypatch.setattr(window_module.QMessageBox, "warning", lambda *args, **_kwargs: warnings.append(args))
    monkeypatch.setattr(window_module.QMessageBox, "information", lambda *args, **_kwargs: infos.append(args))
    monkeypatch.setattr(
        window_module, "embedding_model_change_notice", lambda _model: "向量库需要强制重建"
    )

    window.settings_inputs["RAG_EMBEDDING_MODEL"].setText("model-x")
    window.save_settings()

    assert warnings, "模型与向量库不一致时必须弹出提醒"
    assert "向量库需要强制重建" in warnings[0][2]
    assert infos == []

    # 无需重建时回到常规的“设置已保存”提示
    warnings.clear()
    monkeypatch.setattr(window_module, "embedding_model_change_notice", lambda _model: "")
    window.save_settings()

    assert warnings == []
    assert infos, "正常保存仍要给出成功反馈"


def test_custom_headers_field_is_multiline_and_round_trips(qt_app, monkeypatch) -> None:
    """长 JSON 挤在单行输入框里既难读也难改。"""
    from PySide6.QtWidgets import QPlainTextEdit

    from desktop_app import window as window_module

    window = _window_without_workspace_refresh(monkeypatch, window_module)
    field = window.settings_inputs["RAG_EXTRA_HEADERS_JSON"]

    assert isinstance(field, QPlainTextEdit)

    payload = '{\n  "x-opencode-session": "my-session"\n}'
    field.setText(payload)
    assert field.text() == payload


def test_save_settings_rejects_invalid_custom_headers_json(qt_app, monkeypatch) -> None:
    """填错 JSON 必须当场拦住 —— 否则运行时只是静默忽略,用户完全看不到。"""
    from desktop_app import window as window_module

    window = _window_without_workspace_refresh(monkeypatch, window_module)
    saved: list[dict] = []
    warnings: list[tuple] = []
    monkeypatch.setattr(window_module, "save_runtime_settings", saved.append)
    # 两个弹窗都要替换:一旦校验被绕过,流程会走到 else 分支的 information(),
    # 那是个**阻塞式**模态框 —— 测试会挂住而不是失败。
    monkeypatch.setattr(window_module.QMessageBox, "warning", lambda *args, **_kwargs: warnings.append(args))
    monkeypatch.setattr(window_module.QMessageBox, "information", lambda *args, **_kwargs: warnings.append(args))
    monkeypatch.setattr(window, "refresh_model_options", lambda **_kwargs: None)
    monkeypatch.setattr(window_module, "embedding_model_change_notice", lambda _model: "")

    window.settings_inputs["RAG_EXTRA_HEADERS_JSON"].setText("{这不是 JSON")

    window.save_settings()

    assert len(warnings) == 1, "非法 JSON 必须给出提示,而且不应继续保存"
    assert saved == [], "格式不对时不应该写入 .env"


def test_save_settings_accepts_multiline_custom_headers_json(qt_app, monkeypatch) -> None:
    from desktop_app import window as window_module

    window = _window_without_workspace_refresh(monkeypatch, window_module)
    saved: list[dict] = []
    monkeypatch.setattr(window_module, "save_runtime_settings", saved.append)
    monkeypatch.setattr(window, "refresh_model_options", lambda **_kwargs: None)
    monkeypatch.setattr(window_module.QMessageBox, "warning", lambda *args, **_kwargs: None)
    monkeypatch.setattr(window_module.QMessageBox, "information", lambda *args, **_kwargs: None)
    monkeypatch.setattr(window_module, "embedding_model_change_notice", lambda _model: "")

    payload = '{\n  "HTTP-Referer": "https://example.com",\n  "x-opencode-session": "fixed"\n}'
    window.settings_inputs["RAG_EXTRA_HEADERS_JSON"].setText(payload)

    window.save_settings()

    assert saved, "合法的多行 JSON 应该能保存"
    assert saved[0]["RAG_EXTRA_HEADERS_JSON"] == payload


def test_rebuild_button_opens_picker_instead_of_inline_combo(qt_app, monkeypatch) -> None:
    from desktop_app import window as window_module

    window = _window_without_workspace_refresh(monkeypatch, window_module)

    assert not hasattr(window, "rebuild_combo")

    vbox = window.rebuild_button.parentWidget().layout()
    rows = [vbox.itemAt(index).layout() for index in range(vbox.count())]
    button_row = next(
        (row for row in rows if row is not None and row.indexOf(window.rebuild_button) != -1),
        None,
    )
    assert button_row is not None
    assert button_row.count() == 2
    assert button_row.indexOf(window.alias_button) != -1
    assert button_row.indexOf(window.rebuild_button) < button_row.indexOf(window.alias_button)
    assert "选择" in window.rebuild_button.toolTip()


def test_rebuild_corpus_rebuilds_the_library_chosen_in_the_picker(qt_app, monkeypatch) -> None:
    from desktop_app import window as window_module

    window = _window_without_workspace_refresh(monkeypatch, window_module)
    opened: list[str] = []

    class FakePicker:
        def __init__(self, corpus_names, parent=None, **_kwargs) -> None:
            opened.append("constructed")
            self.corpus_names = list(corpus_names)

        def exec(self):
            return window_module.QDialog.DialogCode.Accepted

        def selected_corpus_name(self) -> str:
            return "庆余年"

    monkeypatch.setattr(window_module, "available_corpus_names", lambda: ["哈利波特", "庆余年"])
    monkeypatch.setattr(window_module, "CorpusPickerDialog", FakePicker)
    monkeypatch.setattr(
        window_module.QMessageBox,
        "question",
        lambda *_args, **_kwargs: window_module.QMessageBox.StandardButton.Yes,
    )

    calls: dict = {}
    monkeypatch.setattr(
        window,
        "_run_async",
        lambda fn, *args, **kwargs: calls.update(fn=fn, args=args, kwargs=kwargs),
    )

    window.rebuild_corpus()

    assert opened == ["constructed"], "强制重建必须先弹出选库对话框"
    assert calls, "确认后必须真正启动重建"
    assert calls["fn"] is window_module.rebuild_selected_corpus
    assert calls["args"] == ("庆余年",)


def test_rebuild_corpus_stops_when_picker_is_cancelled(qt_app, monkeypatch) -> None:
    from desktop_app import window as window_module

    window = _window_without_workspace_refresh(monkeypatch, window_module)
    opened: list[str] = []

    class CancelledPicker:
        def __init__(self, corpus_names, parent=None, **_kwargs) -> None:
            opened.append("constructed")

        def exec(self):
            return window_module.QDialog.DialogCode.Rejected

        def selected_corpus_name(self) -> str:
            return ""

    monkeypatch.setattr(window_module, "available_corpus_names", lambda: ["哈利波特"])
    monkeypatch.setattr(window_module, "CorpusPickerDialog", CancelledPicker)

    calls: dict = {}
    monkeypatch.setattr(
        window,
        "_run_async",
        lambda fn, *args, **kwargs: calls.update(fn=fn, args=args, kwargs=kwargs),
    )

    window.rebuild_corpus()

    assert opened == ["constructed"]
    assert calls == {}, "取消选库后不应启动任何重建任务"
