from __future__ import annotations

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QRadioButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
    QCheckBox,
    QPushButton,
)

from core.http_headers import EXTRA_HEADERS_SETTING

from .widgets import DropdownSelect


class LogViewerDialog(QDialog):
    clearRequested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("详细日志")
        self.resize(960, 620)

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(12)

        title = QLabel("运行详细日志")
        title.setProperty("sectionTitle", True)
        root.addWidget(title)

        tip = QLabel("这里会实时显示建库、检索、模型调用和界面后台任务日志。")
        tip.setProperty("muted", True)
        tip.setWordWrap(True)
        root.addWidget(tip)

        self.log_output = QPlainTextEdit()
        self.log_output.setReadOnly(True)
        self.log_output.setLineWrapMode(QPlainTextEdit.NoWrap)
        root.addWidget(self.log_output, 1)

        buttons = QHBoxLayout()
        self.clear_button = QPushButton("清空")
        self.clear_button.setProperty("quiet", True)
        self.clear_button.clicked.connect(self.clearRequested.emit)
        buttons.addWidget(self.clear_button)

        self.copy_button = QPushButton("复制全部")
        self.copy_button.setProperty("secondary", True)
        self.copy_button.clicked.connect(self.copy_all)
        buttons.addWidget(self.copy_button)

        buttons.addStretch(1)
        close_button = QPushButton("关闭")
        close_button.setProperty("primary", True)
        close_button.clicked.connect(self.close)
        buttons.addWidget(close_button)
        root.addLayout(buttons)

    def set_lines(self, lines: list[str]) -> None:
        self.log_output.setPlainText("\n".join(lines))
        self._scroll_to_bottom()

    def append_line(self, line: str) -> None:
        self.log_output.appendPlainText(line)
        self._scroll_to_bottom()

    def clear(self) -> None:
        self.log_output.clear()

    def copy_all(self) -> None:
        QApplication.clipboard().setText(self.log_output.toPlainText())

    def _scroll_to_bottom(self) -> None:
        scrollbar = self.log_output.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())


class ConfirmTextLineEdit(QLineEdit):
    """A confirmation field that only accepts text physically typed by the user."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)

    def keyPressEvent(self, event) -> None:
        blocked = {
            QKeySequence.Paste,
            QKeySequence.Copy,
            QKeySequence.Cut,
        }
        if any(event.matches(sequence) for sequence in blocked) or (
            event.key() == Qt.Key_Insert and bool(event.modifiers() & Qt.ShiftModifier)
        ):
            event.accept()
            return
        super().keyPressEvent(event)

    def insertFromMimeData(self, source) -> None:
        return

    def paste(self) -> None:
        return

    def copy(self) -> None:
        return

    def cut(self) -> None:
        return

    def dragEnterEvent(self, event) -> None:
        event.ignore()

    def dragMoveEvent(self, event) -> None:
        event.ignore()

    def dropEvent(self, event) -> None:
        event.ignore()

    def contextMenuEvent(self, event) -> None:
        event.accept()

    def event(self, event) -> bool:
        if event.type() == QEvent.Drop:
            event.accept()
            return True
        return super().event(event)


class DeleteVolumesDialog(QDialog):
    def __init__(self, volume_labels: list[str], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("确认删除文件卷")
        self.setModal(True)
        self.resize(620, 310)
        self.volume_labels = list(volume_labels)
        self.confirmation_text = build_delete_confirmation_text(self.volume_labels)

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(12)
        title = QLabel("删除文件卷")
        title.setProperty("sectionTitle", True)
        root.addWidget(title)
        message = QLabel("将永久删除以下文件卷及其原始文本、处理结果、关系和既有向量：")
        message.setWordWrap(True)
        root.addWidget(message)
        target = QLabel("\n".join(self.volume_labels))
        target.setProperty("warningText", True)
        target.setTextInteractionFlags(Qt.NoTextInteraction)
        target.setWordWrap(True)
        root.addWidget(target)
        instruction = QLabel("请手动逐字输入以下确认文本：")
        root.addWidget(instruction)
        self.required_label = QLabel(self.confirmation_text)
        self.required_label.setTextInteractionFlags(Qt.NoTextInteraction)
        self.required_label.setWordWrap(True)
        self.required_label.setProperty("muted", True)
        root.addWidget(self.required_label)
        self.confirm_input = ConfirmTextLineEdit()
        self.confirm_input.setAcceptDrops(False)
        self.confirm_input.textChanged.connect(self._sync_confirm_button)
        root.addWidget(self.confirm_input)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = QPushButton("取消")
        cancel.setProperty("quiet", True)
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        self.delete_button = QPushButton("永久删除")
        self.delete_button.setProperty("danger", True)
        self.delete_button.setEnabled(False)
        self.delete_button.clicked.connect(self.accept)
        buttons.addWidget(self.delete_button)
        root.addLayout(buttons)

    def _sync_confirm_button(self, text: str) -> None:
        self.delete_button.setEnabled(text == self.confirmation_text)


def build_delete_confirmation_text(volume_labels: list[str]) -> str:
    quoted = "、".join(f"'{str(label)}'" for label in volume_labels)
    return f"我确认删除{quoted}且删除后无法恢复"


class BuildProgressDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("建库进度")
        self.setWindowModality(Qt.WindowModal)
        self.resize(560, 190)

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(12)

        self.title_label = QLabel("正在处理知识库")
        self.title_label.setProperty("sectionTitle", True)
        root.addWidget(self.title_label)

        self.status_label = QLabel("正在准备...")
        self.status_label.setProperty("muted", True)
        self.status_label.setWordWrap(True)
        root.addWidget(self.status_label)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        root.addWidget(self.progress_bar)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.hide_button = QPushButton("后台运行")
        self.hide_button.setProperty("quiet", True)
        self.hide_button.clicked.connect(self.hide)
        buttons.addWidget(self.hide_button)

        self.close_button = QPushButton("关闭")
        self.close_button.setProperty("primary", True)
        self.close_button.setEnabled(False)
        self.close_button.clicked.connect(self.close)
        buttons.addWidget(self.close_button)
        root.addLayout(buttons)

    def start(self, title: str, status: str) -> None:
        self.setWindowTitle(title)
        self.title_label.setText(title)
        self.status_label.setText(status)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("0%")
        self.close_button.setEnabled(False)
        self.hide_button.setEnabled(True)

    def set_progress(self, percent: int, message: str) -> None:
        percent = max(0, min(100, int(percent)))
        self.progress_bar.setValue(percent)
        self.progress_bar.setFormat(f"{percent}%")
        self.status_label.setText(message)

    def set_status(self, text: str) -> None:
        self.status_label.setText(text)

    def append_log(self, line: str) -> None:
        return

    def finish(self, *, success: bool, message: str) -> None:
        self.status_label.setText(message)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100 if success else self.progress_bar.value())
        self.progress_bar.setFormat("100%" if success else "失败")
        self.close_button.setEnabled(True)
        if success:
            self.hide_button.setEnabled(False)

    def reject(self) -> None:
        if self.close_button.isEnabled():
            super().reject()
            return
        self.hide()


class CorpusTargetDialog(QDialog):
    """选择新文本的导入目标。

    “新建知识库”和“导入到现有知识库”是二选一：切换单选项时只显示当前模式
    对应的输入区，不再同时把另一个输入区摆在界面上。
    ``locked_mode`` 供增量更新这类只允许既有知识库的入口锁定模式(会隐藏另一项)。
    """

    def __init__(self, corpus_names: list[str], parent=None, *, locked_mode: str | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("选择导入目标")
        self.setModal(True)
        self.resize(420, 220)
        self._has_existing = bool(corpus_names)

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(14)

        title = QLabel("把新文本导入到哪个知识库？")
        title.setProperty("sectionTitle", True)
        root.addWidget(title)

        self.mode_group = QButtonGroup(self)
        self.new_radio = QRadioButton("新建知识库")
        self.existing_radio = QRadioButton("导入到现有知识库")
        self.mode_group.addButton(self.new_radio)
        self.mode_group.addButton(self.existing_radio)
        self.new_radio.setChecked(True)

        radio_row = QHBoxLayout()
        radio_row.addWidget(self.new_radio)
        radio_row.addWidget(self.existing_radio)
        radio_row.addStretch(1)
        root.addLayout(radio_row)

        self.new_name_input = QLineEdit()
        self.new_name_input.setPlaceholderText("例如：哈利波特 / 庆余年 / 某系列第六卷")

        self.existing_combo = DropdownSelect(max_popup_height=180)
        self.existing_combo.addItems(corpus_names)

        new_box = QWidget()
        new_layout = QVBoxLayout(new_box)
        new_layout.setContentsMargins(0, 0, 0, 0)
        new_layout.setSpacing(6)
        new_layout.addWidget(QLabel("新知识库名称"))
        new_layout.addWidget(self.new_name_input)
        root.addWidget(new_box)

        existing_box = QWidget()
        existing_layout = QVBoxLayout(existing_box)
        existing_layout.setContentsMargins(0, 0, 0, 0)
        existing_layout.setSpacing(6)
        existing_layout.addWidget(QLabel("现有知识库"))
        existing_layout.addWidget(self.existing_combo)
        root.addWidget(existing_box)
        self.new_box = new_box
        self.existing_box = existing_box

        tip = QLabel("导入后只会重建目标知识库，不会动其他小说。")
        tip.setProperty("muted", True)
        tip.setWordWrap(True)
        root.addWidget(tip)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, Qt.Horizontal, self)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self.buttons = buttons
        self.new_name_input.textChanged.connect(self._sync_ok_button)
        self.existing_combo.currentTextChanged.connect(self._sync_ok_button)

        if locked_mode == "existing":
            self.existing_radio.setChecked(True)
            self.new_radio.setVisible(False)
        elif locked_mode == "new":
            self.new_radio.setChecked(True)
            self.existing_radio.setVisible(False)
        else:
            self.new_radio.toggled.connect(self._sync_mode)
        self._sync_mode()
        self._sync_ok_button()

    def selected_corpus_name(self) -> str:
        if self.new_radio.isChecked():
            return self.new_name_input.text().strip()
        return self.existing_combo.currentText().strip()

    def accept(self) -> None:
        if self.selected_corpus_name():
            super().accept()

    def _sync_mode(self) -> None:
        is_new = self.new_radio.isChecked()
        self.new_box.setVisible(is_new)
        self.existing_box.setVisible(not is_new)
        self.new_name_input.setEnabled(is_new)
        self.existing_combo.setEnabled(not is_new and self._has_existing)
        self._sync_ok_button()

    def _sync_ok_button(self, *_args) -> None:
        """名称/知识库为空时直接禁用 OK,避免点击"确定"却没有任何反应。"""
        ok_button = self.buttons.button(QDialogButtonBox.Ok)
        if ok_button is not None:
            ok_button.setEnabled(bool(self.selected_corpus_name()))


class CorpusPickerDialog(QDialog):
    """从现有知识库中挑选一个(强制重建等单库操作用)。"""

    def __init__(
        self,
        corpus_names: list[str],
        parent=None,
        *,
        title: str = "选择知识库",
        label: str = "知识库",
        tip: str = "",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.resize(420, 170)

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(12)

        heading = QLabel(title)
        heading.setProperty("sectionTitle", True)
        root.addWidget(heading)

        row = QHBoxLayout()
        row.addWidget(QLabel(label))
        self.corpus_combo = DropdownSelect(max_popup_height=220)
        self.corpus_combo.addItems(corpus_names)
        row.addWidget(self.corpus_combo, 1)
        root.addLayout(row)

        if tip:
            tip_label = QLabel(tip)
            tip_label.setProperty("muted", True)
            tip_label.setWordWrap(True)
            root.addWidget(tip_label)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, Qt.Horizontal, self)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self.buttons = buttons
        self.corpus_combo.currentTextChanged.connect(self._sync_ok_button)
        self._sync_ok_button()

    def selected_corpus_name(self) -> str:
        return self.corpus_combo.currentText().strip()

    def accept(self) -> None:
        if self.selected_corpus_name():
            super().accept()

    def _sync_ok_button(self, *_args) -> None:
        ok_button = self.buttons.button(QDialogButtonBox.Ok)
        if ok_button is not None:
            ok_button.setEnabled(bool(self.selected_corpus_name()))


class JsonSettingsField(QPlainTextEdit):
    """多行 JSON 输入框,对外提供与 ``QLineEdit`` 相同的 ``text()/setText()`` 接口。

    为什么要多行:自定义请求头是一个 JSON 对象,挤在一行里既难读也难改。
    设置页其余字段都是 ``QLineEdit``(读取走 ``field.text()``、写入走 ``setText()``),
    所以这里做成"显示多行、接口不变"的适配器,避免为它单独改一遍读写逻辑。
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setTabChangesFocus(True)
        self.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.setFixedHeight(64)

    def text(self) -> str:  # noqa: N802 — 与 QLineEdit 对齐
        return self.toPlainText()

    def setText(self, value: str) -> None:  # noqa: N802 — 与 QLineEdit 对齐
        self.setPlainText(value)


class SettingsDialog(QDialog):
    FIELD_LABELS = {
        "DEEPSEEK_API_KEY": "DeepSeek API Key",
        "DEEPSEEK_API_BASE": "DeepSeek API Base",
        "DEEPSEEK_MODEL": "默认聊天模型",
        "SILICONFLOW_API_KEY": "Embedding API Key",
        "SILICONFLOW_API_BASE": "Embedding API Base",
        "RAG_EMBEDDING_MODEL": "Embedding 模型",
        "RAG_TOP_K": "最终保留数量（top_k）",
        "RAG_EXTRA_HEADERS_JSON": "自定义请求头（JSON）",
    }

    FIELD_HINTS = {
        "DEEPSEEK_API_KEY": "用于问题分析、重排、回答生成",
        "DEEPSEEK_API_BASE": "例如：https://api.deepseek.com",
        "DEEPSEEK_MODEL": "例如：deepseek-v4-pro / deepseek-chat / gpt-4o-mini",
        "SILICONFLOW_API_KEY": "用于向量化建库和检索 query embedding",
        "SILICONFLOW_API_BASE": "例如：https://api.siliconflow.cn/v1",
        "RAG_EMBEDDING_MODEL": "例如：BAAI/bge-m3",
        "RAG_TOP_K": "1 到 10，默认 3",
        "RAG_EXTRA_HEADERS_JSON": '例如：{"x-opencode-session": "my-session"}；使用 opencode 接口时该项可留空（会自动带上会话标识）',
    }

    def __init__(self, settings: dict[str, str], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("运行设置")
        self.setModal(True)
        self.resize(660, 540)
        self.inputs: dict[str, QLineEdit] = {}
        self.query_preprocess_checkbox = QCheckBox("启用查询预处理与自动问题拆分")
        self.query_preprocess_checkbox.setChecked(
            str(settings.get("RAG_QUERY_PREPROCESS_USE_DEEPSEEK", "true")).strip().lower() == "true"
        )
        self.build_fallback_checkbox = QCheckBox("允许建库增强失败时使用本地结果继续")
        self.build_fallback_checkbox.setChecked(
            str(settings.get("RAG_PREPROCESS_ALLOW_FALLBACK", "false")).strip().lower() == "true"
        )
        self.show_debug_checkbox = QCheckBox("显示调试面板")
        self.show_debug_checkbox.setChecked(str(settings.get("STORYRAG_SHOW_DEBUG_PANEL", "0")).strip() == "1")

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 20, 20, 20)
        root.setSpacing(14)

        title = QLabel("API 与模型设置")
        title.setProperty("sectionTitle", True)
        root.addWidget(title)

        tip = QLabel("保存后会写入项目 .env，并立即应用到本次运行。建库模型和提问模型仍可在主界面单独切换。")
        tip.setProperty("muted", True)
        tip.setWordWrap(True)
        root.addWidget(tip)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        form.setFormAlignment(Qt.AlignTop)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(10)

        for key, label in self.FIELD_LABELS.items():
            field = JsonSettingsField() if key == EXTRA_HEADERS_SETTING else QLineEdit()
            field.setText(settings.get(key, ""))
            field.setPlaceholderText(self.FIELD_HINTS.get(key, ""))
            if key.endswith("API_KEY"):
                field.setEchoMode(QLineEdit.Password)
            self.inputs[key] = field
            form.addRow(label, field)
        enhancement_box = QWidget()
        enhancement_layout = QVBoxLayout(enhancement_box)
        enhancement_layout.setContentsMargins(0, 0, 0, 0)
        enhancement_layout.setSpacing(4)
        enhancement_layout.addWidget(self.query_preprocess_checkbox)
        query_tip = QLabel(
            "让模型改写问题，使其更适合搜索；复杂问题会自动拆分为多路检索。开启会显著增加回答延迟，但可提升检索与复杂问题回答质量。"
        )
        query_tip.setProperty("muted", True)
        query_tip.setWordWrap(True)
        enhancement_layout.addWidget(query_tip)
        form.addRow("回答质量增强", enhancement_box)
        build_fallback_box = QWidget()
        build_fallback_layout = QVBoxLayout(build_fallback_box)
        build_fallback_layout.setContentsMargins(0, 0, 0, 0)
        build_fallback_layout.setSpacing(4)
        build_fallback_layout.addWidget(self.build_fallback_checkbox)
        build_fallback_tip = QLabel(
            "默认关闭：余额不足、鉴权失败或重试耗尽会终止建库并保留旧结果。开启后会继续建库，并标记发生降级的内容。"
        )
        build_fallback_tip.setProperty("muted", True)
        build_fallback_tip.setWordWrap(True)
        build_fallback_layout.addWidget(build_fallback_tip)
        form.addRow("建库失败策略", build_fallback_box)
        form.addRow("高级", self.show_debug_checkbox)

        root.addLayout(form, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, Qt.Horizontal, self)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def settings(self) -> dict[str, str]:
        values = {key: field.text().strip() for key, field in self.inputs.items()}
        values["RAG_QUERY_PREPROCESS_USE_DEEPSEEK"] = "true" if self.query_preprocess_checkbox.isChecked() else "false"
        values["RAG_PREPROCESS_ALLOW_FALLBACK"] = "true" if self.build_fallback_checkbox.isChecked() else "false"
        values["STORYRAG_SHOW_DEBUG_PANEL"] = "1" if self.show_debug_checkbox.isChecked() else "0"
        return values


class AliasManagerDialog(QDialog):
    def __init__(self, corpus_names: list[str], aliases_by_corpus: dict[str, list[dict]], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("别名管理")
        self.setModal(True)
        self.resize(680, 460)
        self.aliases_by_corpus = {
            name: [dict(item) for item in aliases_by_corpus.get(name, [])]
            for name in corpus_names
        }
        self._current_corpus = ""

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(12)

        title = QLabel("按知识库维护检索别名")
        title.setProperty("sectionTitle", True)
        root.addWidget(title)

        tip = QLabel("例如：老八 -> 八奈见，老马 -> 天爱星。保存后会立刻用于查询扩展和关键词召回。")
        tip.setProperty("muted", True)
        tip.setWordWrap(True)
        root.addWidget(tip)

        top = QHBoxLayout()
        top.addWidget(QLabel("知识库"))
        self.corpus_combo = DropdownSelect(max_popup_height=180)
        self.corpus_combo.addItems(corpus_names)
        self.corpus_combo.currentTextChanged.connect(self._load_current_corpus)
        top.addWidget(self.corpus_combo, 1)
        root.addLayout(top)

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["别名", "标准名", "备注"])
        root.addWidget(self.table, 1)

        row_buttons = QHBoxLayout()
        add_button = QPushButton("新增")
        add_button.clicked.connect(self._add_row)
        remove_button = QPushButton("删除选中")
        remove_button.clicked.connect(self._remove_selected_rows)
        row_buttons.addWidget(add_button)
        row_buttons.addWidget(remove_button)
        row_buttons.addStretch(1)
        root.addLayout(row_buttons)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, Qt.Horizontal, self)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self._load_current_corpus()

    def aliases(self) -> dict[str, list[dict]]:
        self._save_current_corpus()
        return self.aliases_by_corpus

    def _load_current_corpus(self) -> None:
        if self._current_corpus:
            self._save_corpus_from_table(self._current_corpus)
        corpus_name = self.corpus_combo.currentText().strip()
        self._current_corpus = corpus_name
        self.table.setRowCount(0)
        for item in self.aliases_by_corpus.get(corpus_name, []):
            self._add_row(item)

    def _save_current_corpus(self) -> None:
        corpus_name = self._current_corpus or self.corpus_combo.currentText().strip()
        self._save_corpus_from_table(corpus_name)

    def _save_corpus_from_table(self, corpus_name: str) -> None:
        if not corpus_name:
            return
        rows = []
        for row in range(self.table.rowCount()):
            alias = self._table_text(row, 0)
            canonical = self._table_text(row, 1)
            note = self._table_text(row, 2)
            if alias and canonical:
                rows.append({"alias": alias, "canonical": canonical, "note": note})
        self.aliases_by_corpus[corpus_name] = rows

    def _add_row(self, item: dict | None = None) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)
        payload = item or {}
        for col, key in enumerate(("alias", "canonical", "note")):
            self.table.setItem(row, col, QTableWidgetItem(str(payload.get(key, ""))))

    def _remove_selected_rows(self) -> None:
        for row in sorted({index.row() for index in self.table.selectedIndexes()}, reverse=True):
            self.table.removeRow(row)

    def _table_text(self, row: int, col: int) -> str:
        item = self.table.item(row, col)
        return item.text().strip() if item is not None else ""

    def accept(self) -> None:
        self._save_current_corpus()
        super().accept()
