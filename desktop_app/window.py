from __future__ import annotations

import html
import logging
import traceback
from functools import partial
from typing import Any

from PySide6.QtCore import QEvent, QObject, QSignalBlocker, Qt, QThreadPool, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSplitter,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app_services import (
    ask_story_question,
    available_corpus_names,
    data_flow_notice,
    delete_file_volumes,
    embedding_model_change_notice,
    export_knowledge_package,
    import_knowledge_package,
    inspect_knowledge_package,
    load_alias_entries,
    load_chat_model_options,
    load_runtime_settings,
    load_workspace_snapshot,
    normalize_top_k,
    preview_incremental_update,
    preview_rebuild,
    rebuild_knowledge_base_from_local_files,
    rebuild_selected_corpus,
    reorder_file_volumes,
    save_alias_entries,
    save_runtime_settings,
    update_corpus_incrementally,
)
from core import get_logger
from core.http_headers import EXTRA_HEADERS_SETTING, parse_extra_headers_json
from qa.context import format_selected_contexts
from retrieval import format_debug_table
from storage.artifact_store import sanitize_corpus_name

from .dialogs import (
    AliasManagerDialog,
    BuildProgressDialog,
    CorpusPickerDialog,
    CorpusTargetDialog,
    DeleteVolumesDialog,
    JsonSettingsField,
    LogViewerDialog,
)
from .widgets import DropdownSelect
from .workers import FunctionWorker

SETTINGS_FIELD_LABELS = {
    "DEEPSEEK_API_KEY": "DeepSeek API Key",
    "DEEPSEEK_API_BASE": "DeepSeek API Base",
    "DEEPSEEK_MODEL": "默认聊天模型",
    "SILICONFLOW_API_KEY": "Embedding API Key",
    "SILICONFLOW_API_BASE": "Embedding API Base",
    "RAG_EMBEDDING_MODEL": "Embedding 模型",
    "RAG_TOP_K": "最终保留数量（top_k）",
    "RAG_EXTRA_HEADERS_JSON": "自定义请求头（JSON）",
}

SETTINGS_FIELD_HINTS = {
    "DEEPSEEK_API_KEY": "用于问题分析、重排、回答生成",
    "DEEPSEEK_API_BASE": "例如：https://api.deepseek.com",
    "DEEPSEEK_MODEL": "例如：deepseek-v4-pro / deepseek-chat / gpt-4o-mini",
    "SILICONFLOW_API_KEY": "用于向量化建库和检索 query embedding",
    "SILICONFLOW_API_BASE": "例如：https://api.siliconflow.cn/v1",
    "RAG_EMBEDDING_MODEL": "例如：BAAI/bge-m3",
    "RAG_TOP_K": "1 到 10，默认 3",
    "RAG_EXTRA_HEADERS_JSON": '例如：{"x-opencode-session": "my-session"}；使用 opencode 接口时该项可留空（会自动带上会话标识）',
}

logger = get_logger(__name__)

DEBUG_PANEL_SETTING = "STORYRAG_SHOW_DEBUG_PANEL"
QUERY_PREPROCESS_SETTING = "RAG_QUERY_PREPROCESS_USE_DEEPSEEK"
BUILD_FALLBACK_SETTING = "RAG_PREPROCESS_ALLOW_FALLBACK"
EXPAND_NEIGHBORS_SETTING = "RAG_EXPAND_NEIGHBORS"
MAX_LOG_LINES = 3000


class _QtLogEmitter(QObject):
    lineReceived = Signal(str)


class _QtLogHandler(logging.Handler):
    def __init__(self, emitter: _QtLogEmitter) -> None:
        super().__init__()
        self.emitter = emitter

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.emitter.lineReceived.emit(self.format(record))
        except RuntimeError:
            return


class StoryRagWindow(QMainWindow):
    def __init__(self, *, auto_refresh_models: bool = True) -> None:
        super().__init__()
        self.setWindowTitle("StoryRAG Desktop")
        self.resize(1660, 980)

        self.thread_pool = QThreadPool.globalInstance()
        # A stopped request can still hold Chroma open while it unwinds.
        self.question_pool = QThreadPool(self)
        self.question_pool.setMaxThreadCount(1)
        self.foreground_worker: FunctionWorker | None = None
        self.chat_history: list[dict[str, str]] = []
        self.current_followup_options: list[dict] = []
        self.pinned_contexts: list[dict] = []
        self.active_workers: list[FunctionWorker] = []
        self.chat_message_index = 0
        self.query_records: list[dict[str, Any]] = []
        self.pending_question: str = ""
        self.pending_chat_widget: QWidget | None = None
        self.evidence_cards: list[dict[str, Any]] = []
        self.pinned_cards: list[dict[str, Any]] = []
        self.scope_catalog: dict[str, dict[str, Any]] = {}
        self.has_corpora = False
        self.busy = False
        self.right_tabs: QTabWidget | None = None
        self.debug_tab: QWidget | None = None
        self.debug_tab_visible = False
        self.settings_inputs: dict[str, QLineEdit] = {}
        self.show_debug_checkbox: QCheckBox | None = None
        self.query_preprocess_checkbox: QCheckBox | None = None
        self.build_fallback_checkbox: QCheckBox | None = None
        self.save_settings_button: QPushButton | None = None
        self.refresh_models_button: QPushButton | None = None
        self.model_options: list[dict[str, str]] = []
        self.model_refresh_worker: FunctionWorker | None = None
        self.log_lines: list[str] = []
        self.log_dialog: LogViewerDialog | None = None
        self.build_progress_dialog: BuildProgressDialog | None = None
        self.build_progress_worker: FunctionWorker | None = None
        self._close_after_workers = False
        self._log_emitter = _QtLogEmitter(self)
        self._log_emitter.lineReceived.connect(self._record_log_line)
        self._log_handler = _QtLogHandler(self._log_emitter)
        self._log_handler.setLevel(logging.DEBUG)
        self._log_handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                datefmt="%H:%M:%S",
            )
        )
        logging.getLogger("storyrag").addHandler(self._log_handler)

        self._build_ui()
        self.refresh_workspace()
        if auto_refresh_models:
            self.refresh_model_options(show_message=False)

    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(16, 16, 16, 14)
        root.setSpacing(12)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._build_left_panel())
        splitter.addWidget(self._build_center_panel())
        splitter.addWidget(self._build_right_panel())
        splitter.setHandleWidth(8)
        splitter.setChildrenCollapsible(False)
        splitter.setSizes([340, 850, 470])
        root.addWidget(splitter, 1)

        self.setCentralWidget(central)

        status_bar = QStatusBar()
        self.status_label = QLabel("就绪")
        status_bar.addWidget(self.status_label)
        self.log_button = QPushButton("详细日志")
        self.log_button.setProperty("compact", True)
        self.log_button.setProperty("quiet", True)
        self.log_button.clicked.connect(self.open_log_window)
        status_bar.addPermanentWidget(self.log_button)
        self.setStatusBar(status_bar)

    def _build_left_panel(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.NoFrame)

        wrapper = QWidget()
        layout = QVBoxLayout(wrapper)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        stats_card = self._card()
        stats_layout = QGridLayout(stats_card)
        stats_layout.setContentsMargins(16, 16, 16, 16)
        stats_layout.setHorizontalSpacing(12)
        stats_layout.setVerticalSpacing(10)
        stats_layout.addWidget(self._section_label("工作区概览"), 0, 0, 1, 2)
        self.indexed_files_value = QLabel("--")
        self.vector_chunks_value = QLabel("--")
        self.processed_chunks_value = QLabel("--")
        self.relations_value = QLabel("--")
        for label, value, row, col in (
            ("已入库文件", self.indexed_files_value, 1, 0),
            ("向量块", self.vector_chunks_value, 1, 1),
            ("处理块", self.processed_chunks_value, 2, 0),
            ("关系数", self.relations_value, 2, 1),
        ):
            block_frame = QFrame()
            block_frame.setProperty("statBlock", True)
            block = QVBoxLayout(block_frame)
            block.setContentsMargins(10, 9, 10, 9)
            block.setSpacing(3)
            top = QLabel(label)
            top.setProperty("statLabel", True)
            value.setProperty("statValue", True)
            block.addWidget(top)
            block.addWidget(value)
            stats_layout.addWidget(block_frame, row, col)
        layout.addWidget(stats_card)

        corpus_card = self._card()
        corpus_layout = QVBoxLayout(corpus_card)
        corpus_layout.setContentsMargins(16, 16, 16, 16)
        corpus_layout.setSpacing(10)
        corpus_layout.addWidget(self._section_label("搜索范围"))
        corpus_tip = QLabel("可多选书和卷。勾选具体卷时会严格排除未标卷旧内容。")
        corpus_tip.setProperty("muted", True)
        corpus_tip.setWordWrap(True)
        corpus_layout.addWidget(corpus_tip)
        self.scope_warning_label = QLabel("")
        self.scope_warning_label.setProperty("warningText", True)
        self.scope_warning_label.setWordWrap(True)
        self.scope_warning_label.setVisible(False)
        corpus_layout.addWidget(self.scope_warning_label)
        self.corpus_tree = QTreeWidget()
        self.corpus_tree.setHeaderHidden(True)
        self.corpus_tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.corpus_tree.setDragEnabled(True)
        self.corpus_tree.viewport().setAcceptDrops(True)
        self.corpus_tree.setDropIndicatorShown(True)
        self.corpus_tree.setDragDropMode(QAbstractItemView.InternalMove)
        self.corpus_tree.setDefaultDropAction(Qt.MoveAction)
        self.corpus_tree.setFocusPolicy(Qt.StrongFocus)
        self.corpus_tree.setMinimumHeight(190)
        self.corpus_tree.setMaximumHeight(340)
        self.corpus_tree.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.corpus_tree.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.corpus_tree.itemChanged.connect(self._handle_scope_item_changed)
        self.corpus_tree.model().rowsMoved.connect(self._handle_volume_rows_moved)
        self.corpus_tree.itemSelectionChanged.connect(self._sync_volume_actions)
        corpus_layout.addWidget(self.corpus_tree)
        corpus_buttons = QHBoxLayout()
        select_all_button = QPushButton("全选")
        select_all_button.setProperty("compact", True)
        select_all_button.setProperty("quiet", True)
        select_all_button.clicked.connect(lambda: self._set_all_corpora_checked(True))
        clear_button = QPushButton("清空")
        clear_button.setProperty("compact", True)
        clear_button.setProperty("quiet", True)
        clear_button.clicked.connect(lambda: self._set_all_corpora_checked(False))
        corpus_buttons.addWidget(select_all_button)
        corpus_buttons.addWidget(clear_button)
        self.delete_volumes_button = QPushButton("删除选中卷")
        self.delete_volumes_button.setProperty("danger", True)
        self.delete_volumes_button.setEnabled(False)
        self.delete_volumes_button.clicked.connect(self.delete_selected_volumes)
        corpus_buttons.addWidget(self.delete_volumes_button)
        corpus_layout.addLayout(corpus_buttons)
        layout.addWidget(corpus_card)

        ingest_card = self._card()
        ingest_layout = QVBoxLayout(ingest_card)
        ingest_layout.setContentsMargins(16, 16, 16, 16)
        ingest_layout.setSpacing(10)
        ingest_layout.addWidget(self._section_label("导入与重建"))
        self.doc_dir_label = QLabel("--")
        self.doc_dir_label.setProperty("muted", True)
        self.doc_dir_label.setWordWrap(True)
        ingest_layout.addWidget(self.doc_dir_label)
        build_model_row = QHBoxLayout()
        build_model_row.addWidget(QLabel("建库模型"))
        self.build_model_combo = DropdownSelect()
        self._populate_model_combo(self.build_model_combo)
        build_model_row.addWidget(self.build_model_combo, 1)
        refresh_build_models_button = QPushButton("刷新")
        refresh_build_models_button.setProperty("compact", True)
        refresh_build_models_button.setProperty("quiet", True)
        refresh_build_models_button.clicked.connect(lambda: self.refresh_model_options(show_message=True))
        build_model_row.addWidget(refresh_build_models_button)
        ingest_layout.addLayout(build_model_row)
        self.import_button = QPushButton("导入本地 TXT 并建库")
        self.import_button.setProperty("primary", True)
        self.import_button.clicked.connect(self.import_files)
        ingest_layout.addWidget(self.import_button)
        self.incremental_button = QPushButton("增量更新现有知识库")
        self.incremental_button.setProperty("secondary", True)
        self.incremental_button.clicked.connect(self.incremental_update)
        ingest_layout.addWidget(self.incremental_button)
        package_row = QHBoxLayout()
        self.export_package_button = QPushButton("导出建库包")
        self.export_package_button.setProperty("quiet", True)
        self.export_package_button.clicked.connect(self.export_package)
        self.import_package_button = QPushButton("导入建库包")
        self.import_package_button.setProperty("quiet", True)
        self.import_package_button.clicked.connect(self.import_package)
        package_row.addWidget(self.export_package_button)
        package_row.addWidget(self.import_package_button)
        ingest_layout.addLayout(package_row)
        rebuild_row = QHBoxLayout()
        self.rebuild_button = QPushButton("强制重建")
        self.rebuild_button.setProperty("danger", True)
        self.rebuild_button.setToolTip("点按后选择要重建的知识库，再确认重建。")
        self.rebuild_button.clicked.connect(self.rebuild_corpus)
        self.alias_button = QPushButton("管理别名")
        self.alias_button.setProperty("quiet", True)
        self.alias_button.clicked.connect(self.manage_aliases)
        rebuild_row.addWidget(self.rebuild_button)
        rebuild_row.addWidget(self.alias_button)
        ingest_layout.addLayout(rebuild_row)
        layout.addWidget(ingest_card)

        session_card = self._card()
        session_layout = QVBoxLayout(session_card)
        session_layout.setContentsMargins(16, 16, 16, 16)
        session_layout.setSpacing(10)
        session_layout.addWidget(self._section_label("追问上下文"))
        self.pinned_summary_label = QLabel("已固定证据 0 条")
        self.pinned_summary_label.setProperty("muted", True)
        session_layout.addWidget(self.pinned_summary_label)
        session_tip = QLabel("提问时会自动带上已固定证据，以及本轮右侧勾选证据。")
        session_tip.setProperty("caption", True)
        session_tip.setWordWrap(True)
        session_layout.addWidget(session_tip)
        self.clear_pinned_button = QPushButton("清空固定证据")
        self.clear_pinned_button.setProperty("danger", True)
        self.clear_pinned_button.clicked.connect(self.clear_pinned_contexts)
        session_layout.addWidget(self.clear_pinned_button)
        layout.addWidget(session_card)

        layout.addStretch(1)
        scroll.setWidget(wrapper)
        return scroll

    def _build_center_panel(self) -> QWidget:
        return self._build_chat_tab()

    def _build_chat_tab(self) -> QWidget:
        wrapper = QWidget()
        layout = QVBoxLayout(wrapper)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        self.chat_scroll = QScrollArea()
        self.chat_scroll.setObjectName("chatScroll")
        self.chat_scroll.setWidgetResizable(True)
        self.chat_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.chat_scroll.setFrameShape(QFrame.NoFrame)
        self.chat_view = QWidget()
        self.chat_layout = QVBoxLayout(self.chat_view)
        self.chat_layout.setContentsMargins(14, 14, 14, 14)
        self.chat_layout.setSpacing(14)
        self.chat_layout.addStretch(1)
        self.chat_scroll.setWidget(self.chat_view)
        layout.addWidget(self.chat_scroll, 1)

        composer = self._card()
        composer.setProperty("composer", True)
        composer_layout = QVBoxLayout(composer)
        composer_layout.setContentsMargins(16, 16, 16, 16)
        composer_layout.setSpacing(10)

        hint = QLabel("提问时会结合本轮检索结果、固定证据，以及最近几轮问题历史。")
        hint.setProperty("caption", True)
        composer_layout.addWidget(hint)

        self.question_input = QPlainTextEdit()
        self.question_input.setPlaceholderText("需要先建库，点击这里选择 TXT 并建库")
        self.question_input.installEventFilter(self)
        self.question_input.setFixedHeight(110)
        composer_layout.addWidget(self.question_input)

        composer_buttons = QHBoxLayout()
        composer_buttons.setSpacing(8)
        composer_buttons.addWidget(QLabel("提问模型"))
        self.ask_model_combo = DropdownSelect(popup_direction="up")
        self._populate_model_combo(self.ask_model_combo)
        composer_buttons.addWidget(self.ask_model_combo)
        refresh_ask_models_button = QPushButton("刷新")
        refresh_ask_models_button.setProperty("compact", True)
        refresh_ask_models_button.setProperty("quiet", True)
        refresh_ask_models_button.clicked.connect(lambda: self.refresh_model_options(show_message=True))
        composer_buttons.addWidget(refresh_ask_models_button)
        composer_buttons.addStretch(1)
        self.clear_chat_button = QPushButton("清空对话")
        self.clear_chat_button.setProperty("quiet", True)
        self.clear_chat_button.clicked.connect(self.clear_chat)
        composer_buttons.addWidget(self.clear_chat_button)
        self.stop_question_button = QPushButton("停止回答")
        self.stop_question_button.clicked.connect(self.cancel_question)
        self.stop_question_button.hide()
        composer_buttons.addWidget(self.stop_question_button)
        self.send_button = QPushButton("发送问题")
        self.send_button.setProperty("primary", True)
        self.send_button.setMinimumWidth(104)
        self.send_button.clicked.connect(self.ask_question)
        composer_buttons.addWidget(self.send_button)
        composer_layout.addLayout(composer_buttons)

        layout.addWidget(composer)
        return wrapper

    def _build_right_panel(self) -> QWidget:
        self.right_tabs = QTabWidget()
        self.right_tabs.addTab(self._build_evidence_tab(), "证据")
        self.debug_tab = self._build_debug_tab()
        self.right_tabs.addTab(self._build_details_tab(), "详情")
        self.right_tabs.addTab(self._build_settings_tab(), "设置")
        self._sync_debug_tab_visibility()
        return self.right_tabs

    def eventFilter(self, watched, event) -> bool:
        if (
            watched is getattr(self, "question_input", None)
            and event.type() == QEvent.MouseButtonPress
            and not self.has_corpora
            and not self._workspace_busy()
        ):
            self.import_files()
            return True
        return super().eventFilter(watched, event)

    def closeEvent(self, event) -> None:
        if self.active_workers:
            if self._close_after_workers:
                event.ignore()
                return
            reply = QMessageBox.question(
                self,
                "后台任务仍在运行",
                "后台任务仍在运行。是否安全取消可取消的建库和问答任务，并在其余请求结束后退出？\n\n"
                "已经成功的增强缓存和旧知识库结果会保留。",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply == QMessageBox.Yes:
                self._close_after_workers = True
                if self.pending_question:
                    self._restore_pending_question()
                    self.foreground_worker = None
                cancelled_count = sum(1 for worker in self.active_workers if worker.cancel())
                logger.info("Window close requested; cancellation sent to %d workers.", cancelled_count)
                self._set_busy_state(True, "正在安全取消后台任务")
                if self.build_progress_worker is not None:
                    self._handle_build_progress(0, "正在安全取消后台任务")
                if not self.active_workers:
                    QTimer.singleShot(0, self.close)
            event.ignore()
            return
        logging.getLogger("storyrag").removeHandler(self._log_handler)
        super().closeEvent(event)

    def _build_evidence_tab(self) -> QWidget:
        wrapper = QWidget()
        layout = QVBoxLayout(wrapper)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        layout.addWidget(self._section_label("查询历史"))
        self.query_record_list = QListWidget()
        self.query_record_list.setMaximumHeight(150)
        self.query_record_list.currentRowChanged.connect(self.restore_query_record)
        layout.addWidget(self.query_record_list)

        layout.addWidget(self._section_label("固定证据"))
        self.pinned_scroll = QScrollArea()
        self.pinned_scroll.setWidgetResizable(True)
        self.pinned_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.pinned_scroll.setMaximumHeight(210)
        self.pinned_view = QWidget()
        self.pinned_layout = QVBoxLayout(self.pinned_view)
        self.pinned_layout.setContentsMargins(0, 0, 0, 0)
        self.pinned_layout.setSpacing(8)
        self.pinned_layout.addStretch(1)
        self.pinned_scroll.setWidget(self.pinned_view)
        layout.addWidget(self.pinned_scroll, 1)
        pinned_buttons = QHBoxLayout()
        remove_pinned_button = QPushButton("移除选中")
        remove_pinned_button.setProperty("quiet", True)
        remove_pinned_button.clicked.connect(self.remove_selected_pinned_contexts)
        pinned_buttons.addWidget(remove_pinned_button)
        pinned_buttons.addWidget(self.clear_pinned_button_proxy())
        layout.addLayout(pinned_buttons)

        layout.addWidget(self._section_label("本轮检索证据"))
        self.followup_scroll = QScrollArea()
        self.followup_scroll.setWidgetResizable(True)
        self.followup_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.followup_view = QWidget()
        self.followup_layout = QVBoxLayout(self.followup_view)
        self.followup_layout.setContentsMargins(0, 0, 0, 0)
        self.followup_layout.setSpacing(8)
        self.followup_layout.addStretch(1)
        self.followup_scroll.setWidget(self.followup_view)
        layout.addWidget(self.followup_scroll, 2)
        followup_buttons = QHBoxLayout()
        pin_button = QPushButton("固定勾选证据")
        pin_button.setProperty("secondary", True)
        pin_button.clicked.connect(self.pin_checked_followup_contexts)
        followup_buttons.addWidget(pin_button)
        followup_buttons.addStretch(1)
        layout.addLayout(followup_buttons)
        return wrapper

    def _build_debug_tab(self) -> QWidget:
        wrapper = QWidget()
        layout = QVBoxLayout(wrapper)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)
        self.debug_table = QTableWidget(0, 0)
        self.debug_table.verticalHeader().setVisible(False)
        self.debug_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.debug_table.setSelectionBehavior(QTableWidget.SelectRows)
        layout.addWidget(self.debug_table)
        return wrapper

    def _build_details_tab(self) -> QWidget:
        wrapper = QWidget()
        layout = QVBoxLayout(wrapper)
        layout.setContentsMargins(12, 12, 12, 12)
        self.details_browser = QTextBrowser()
        layout.addWidget(self.details_browser)
        return wrapper

    def _build_settings_tab(self) -> QWidget:
        wrapper = QWidget()
        layout = QVBoxLayout(wrapper)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)

        layout.addWidget(self._section_label("运行设置"))

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        form.setFormAlignment(Qt.AlignTop)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(10)

        settings = load_runtime_settings()
        self.settings_inputs.clear()
        for key, label in SETTINGS_FIELD_LABELS.items():
            field = JsonSettingsField() if key == EXTRA_HEADERS_SETTING else QLineEdit()
            field.setText(settings.get(key, ""))
            field.setPlaceholderText(SETTINGS_FIELD_HINTS.get(key, ""))
            if key.endswith("API_KEY"):
                field.setEchoMode(QLineEdit.Password)
            self.settings_inputs[key] = field
            form.addRow(label, field)

        self.show_debug_checkbox = QCheckBox("显示调试面板")
        self.show_debug_checkbox.setChecked(str(settings.get(DEBUG_PANEL_SETTING, "0")).strip() == "1")
        self.query_preprocess_checkbox = QCheckBox("启用查询预处理与自动问题拆分")
        self.query_preprocess_checkbox.setChecked(
            str(settings.get(QUERY_PREPROCESS_SETTING, "true")).strip().lower() == "true"
        )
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
        self.expand_neighbors_checkbox = QCheckBox("启用本地相邻上下文扩展")
        self.expand_neighbors_checkbox.setChecked(settings.get(EXPAND_NEIGHBORS_SETTING, "true").lower() == "true")
        form.addRow("相邻上下文", self.expand_neighbors_checkbox)
        self.build_fallback_checkbox = QCheckBox("允许建库增强失败时使用本地结果继续")
        self.build_fallback_checkbox.setChecked(
            str(settings.get(BUILD_FALLBACK_SETTING, "false")).strip().lower() == "true"
        )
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
        self.data_flow_label = QLabel("\n".join(data_flow_notice() + data_flow_notice(building=True)))
        self.data_flow_label.setTextFormat(Qt.PlainText)
        self.data_flow_label.setWordWrap(True)
        self.data_flow_label.setProperty("muted", True)
        form.addRow("当前数据流向", self.data_flow_label)
        layout.addLayout(form, 1)

        button_row = QHBoxLayout()
        button_row.addStretch(1)
        self.refresh_models_button = QPushButton("刷新模型列表")
        self.refresh_models_button.setProperty("secondary", True)
        self.refresh_models_button.clicked.connect(lambda: self.refresh_model_options(show_message=True))
        button_row.addWidget(self.refresh_models_button)
        self.save_settings_button = QPushButton("保存设置")
        self.save_settings_button.setProperty("primary", True)
        self.save_settings_button.clicked.connect(self.save_settings)
        button_row.addWidget(self.save_settings_button)
        layout.addLayout(button_row)
        return wrapper

    def refresh_workspace(self) -> None:
        snapshot = load_workspace_snapshot()
        manifest = snapshot.get("manifest", {})
        corpora = snapshot.get("corpora", [])
        self.scope_catalog = snapshot.get("scope_catalog", {}) or {}
        self.has_corpora = bool(corpora)

        self.doc_dir_label.setText(f"文档目录：{snapshot.get('doc_dir', '--')}")
        self.indexed_files_value.setText(str(snapshot.get("indexed_file_count", 0)))
        self.indexed_files_value.setToolTip(f"文档目录共有 {snapshot.get('source_file_count', 0)} 份 TXT，包含未入库文件")
        self.vector_chunks_value.setText(str(snapshot.get("vector_chunk_count", 0)))
        self.processed_chunks_value.setText(str(manifest.get("chunk_count", 0)))
        self.relations_value.setText(str(manifest.get("relation_count", 0)))

        self._populate_corpus_selector(corpora)
        self._update_question_placeholder()
        self._append_log("已刷新工作区状态。")

    def save_settings(self) -> None:
        settings = {key: field.text().strip() for key, field in self.settings_inputs.items()}
        raw_top_k = settings.get("RAG_TOP_K", "")
        try:
            parsed_top_k = int(raw_top_k)
        except ValueError:
            QMessageBox.warning(self, "设置值无效", "最终保留数量（top_k）必须是 1 到 10 之间的整数。")
            return
        if not 1 <= parsed_top_k <= 10:
            QMessageBox.warning(self, "设置值无效", "最终保留数量（top_k）必须是 1 到 10 之间的整数。")
            return
        settings["RAG_TOP_K"] = str(normalize_top_k(parsed_top_k))
        try:
            parse_extra_headers_json(settings.get(EXTRA_HEADERS_SETTING, ""))
        except ValueError as exc:
            QMessageBox.warning(
                self,
                "自定义请求头格式错误",
                f"{exc}\n\n请修正后再保存（留空表示不附加任何自定义请求头）。",
            )
            return
        settings[DEBUG_PANEL_SETTING] = (
            "1" if self.show_debug_checkbox is not None and self.show_debug_checkbox.isChecked() else "0"
        )
        settings[QUERY_PREPROCESS_SETTING] = (
            "true" if self.query_preprocess_checkbox is not None and self.query_preprocess_checkbox.isChecked() else "false"
        )
        settings[BUILD_FALLBACK_SETTING] = (
            "true" if self.build_fallback_checkbox is not None and self.build_fallback_checkbox.isChecked() else "false"
        )
        settings[EXPAND_NEIGHBORS_SETTING] = str(self.expand_neighbors_checkbox.isChecked()).lower()
        try:
            previous_embedding_model = load_runtime_settings().get("RAG_EMBEDDING_MODEL", "")
        except Exception:
            previous_embedding_model = ""
        try:
            save_runtime_settings(settings)
        except Exception:
            traceback_text = traceback.format_exc()
            self._append_log(traceback_text)
            QMessageBox.critical(
                self,
                "保存设置失败",
                traceback_text.splitlines()[-1] if traceback_text else "未知错误",
            )
            return
        self._sync_debug_tab_visibility()
        self._append_log("运行设置已保存并应用。")
        self.data_flow_label.setText("\n".join(data_flow_notice() + data_flow_notice(building=True)))
        self.refresh_model_options(show_message=False)
        # 读向量库元数据在真实库上约 0.5s(250MB / 8000+ 向量),而且这里是 GUI 线程;
        # 只有用户确实改了 embedding 模型时才值得付这个代价。
        new_embedding_model = settings.get("RAG_EMBEDDING_MODEL", "")
        notice = ""
        if new_embedding_model != previous_embedding_model:
            notice = embedding_model_change_notice(new_embedding_model)
        if notice:
            QMessageBox.warning(self, "设置已保存,但需重建向量库", f"设置已保存并应用。\n\n{notice}")
        else:
            QMessageBox.information(self, "设置已保存", "API、模型与回答质量增强设置已写入 .env，并应用到当前运行。")

    def refresh_model_options(self, *, show_message: bool = True) -> None:
        if self.model_refresh_worker is not None:
            return
        settings = self._current_settings_payload()
        worker = FunctionWorker(load_chat_model_options, settings, fetch_from_api=True)
        self.model_refresh_worker = worker
        self.active_workers.append(worker)
        if self.refresh_models_button is not None:
            self.refresh_models_button.setEnabled(False)
        if not self.busy:
            self.status_label.setText("正在读取模型列表")
        worker.signals.result.connect(partial(self._handle_model_options_loaded, show_message))
        worker.signals.error.connect(partial(self._handle_model_options_error, show_message))
        worker.signals.finished.connect(partial(self._handle_model_options_finished, worker))
        self.thread_pool.start(worker)

    def _current_settings_payload(self) -> dict[str, str]:
        if not self.settings_inputs:
            return load_runtime_settings()
        settings = {key: field.text().strip() for key, field in self.settings_inputs.items()}
        settings[DEBUG_PANEL_SETTING] = (
            "1" if self.show_debug_checkbox is not None and self.show_debug_checkbox.isChecked() else "0"
        )
        settings[QUERY_PREPROCESS_SETTING] = (
            "true" if self.query_preprocess_checkbox is not None and self.query_preprocess_checkbox.isChecked() else "false"
        )
        return settings

    def _handle_model_options_loaded(self, show_message: bool, payload: dict) -> None:
        options = list(payload.get("options", []) or [])
        if not options:
            return
        self.model_options = options
        source = str(payload.get("source") or "configured")
        ask_current = self._preserved_model_value(
            self._combo_model_value(self.ask_model_combo) if hasattr(self, "ask_model_combo") else "",
            options,
            source=source,
        )
        build_current = self._preserved_model_value(
            self._combo_model_value(self.build_model_combo) if hasattr(self, "build_model_combo") else "",
            options,
            source=source,
        )
        self._populate_model_combo(self.ask_model_combo, options=options, preferred_value=ask_current)
        self._populate_model_combo(self.build_model_combo, options=options, preferred_value=build_current)
        error = str(payload.get("error") or "").strip()
        if source == "api":
            self._append_log(f"已从 API 读取 {len(options)} 个模型。")
            if show_message:
                QMessageBox.information(self, "模型列表已刷新", f"已从当前 API 读取 {len(options)} 个模型。")
        elif error:
            self._append_log(f"读取 API 模型列表失败，已使用默认模型：{error}")
            if show_message:
                QMessageBox.warning(self, "模型列表读取失败", f"已回退到设置中的默认模型。\n{error}")

    def _handle_model_options_error(self, show_message: bool, traceback_text: str) -> None:
        self._append_log(traceback_text)
        if show_message:
            QMessageBox.warning(
                self,
                "模型列表读取失败",
                traceback_text.splitlines()[-1] if traceback_text else "未知错误",
            )

    def _handle_model_options_finished(self, worker: FunctionWorker) -> None:
        self._handle_worker_finished(worker)
        if self.model_refresh_worker is worker:
            self.model_refresh_worker = None
        if self.refresh_models_button is not None:
            self.refresh_models_button.setEnabled(True)
        if not self._workspace_busy():
            self.status_label.setText("就绪")

    def import_files(self) -> None:
        file_paths, _ = QFileDialog.getOpenFileNames(
            self,
            "选择 TXT 文件",
            "",
            "Text Files (*.txt)",
        )
        if not file_paths:
            return

        existing = available_corpus_names()
        dialog = CorpusTargetDialog(existing, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return

        corpus_name = dialog.selected_corpus_name()
        if not corpus_name:
            QMessageBox.warning(self, "缺少知识库名称", "请先提供知识库名称。")
            return
        if dialog.existing_radio.isChecked():
            self._confirm_incremental_update(file_paths, corpus_name)
            return
        if any(sanitize_corpus_name(name).casefold() == sanitize_corpus_name(corpus_name).casefold() for name in existing):
            QMessageBox.warning(self, "知识库名称重复", "该名称对应的存储目录已存在，请选择导入到现有知识库或更换名称。")
            return

        try:
            preview = preview_incremental_update(file_paths, corpus_name=corpus_name)
        except Exception as exc:
            QMessageBox.warning(self, "无法预览导入", str(exc))
            return
        message = (
            f"将新建“{corpus_name}”，共 {preview['added_files']} 份 TXT，预计 {preview['estimated_chunks']} 个正文分块。\n"
            + "\n".join(data_flow_notice(building=True)) + "\n是否继续？"
        )
        if QMessageBox.question(self, "确认新建书库", message, QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        self._run_async(
            rebuild_knowledge_base_from_local_files,
            file_paths,
            corpus_name=corpus_name,
            model=self._selected_build_model(),
            busy_text=f"正在导入并构建知识库：{corpus_name}",
            progress_title="导入并构建知识库",
            success_handler=partial(self._handle_import_success, corpus_name),
            error_title="导入失败",
            cancellable=True,
        )

    def rebuild_corpus(self) -> None:
        corpus_names = available_corpus_names()
        if not corpus_names:
            QMessageBox.information(self, "没有可重建的知识库", "请先导入至少一个知识库。")
            return
        dialog = CorpusPickerDialog(
            corpus_names,
            self,
            title="选择要强制重建的知识库",
            label="重建目标",
            tip="重建会重新处理该知识库下全部 TXT，并重新生成向量，成本较高。",
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        corpus_name = dialog.selected_corpus_name()
        if not corpus_name:
            return
        try:
            removed = preview_rebuild(corpus_name)
        except Exception as exc:
            QMessageBox.warning(self, "无法预览重建", str(exc))
            return
        warning = "\n以下原文已缺失，将移除对应索引：\n" + "\n".join(removed) if removed else ""
        reply = QMessageBox.question(
            self,
            "确认强制重建",
            f"将重新处理“{corpus_name}”下全部 TXT，并重新生成向量。这个操作成本较高。{warning}\n"
            + "\n".join(data_flow_notice(building=True)) + "\n是否继续？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        self._run_async(
            rebuild_selected_corpus,
            corpus_name,
            confirmed_removals=removed,
            model=self._selected_build_model(),
            busy_text=f"正在重建知识库：{corpus_name}",
            progress_title="重建知识库",
            success_handler=partial(self._handle_rebuild_success, corpus_name),
            error_title="重建失败",
            cancellable=True,
        )

    def incremental_update(self) -> None:
        corpus_names = available_corpus_names()
        if not corpus_names:
            QMessageBox.information(self, "没有可更新的知识库", "请先创建至少一个知识库。")
            return
        file_paths, _ = QFileDialog.getOpenFileNames(
            self,
            "选择要增量导入的 TXT 文件",
            "",
            "Text Files (*.txt)",
        )
        if not file_paths:
            return
        dialog = CorpusTargetDialog(corpus_names, self, locked_mode="existing")
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        corpus_name = dialog.selected_corpus_name()
        if not corpus_name:
            return
        self._confirm_incremental_update(file_paths, corpus_name)

    def _confirm_incremental_update(self, file_paths: list[str], corpus_name: str) -> None:
        try:
            preview = preview_incremental_update(file_paths, corpus_name=corpus_name)
        except Exception as exc:
            QMessageBox.warning(self, "无法预览增量更新", str(exc))
            return
        message = (
            f"将增量更新“{corpus_name}”。\n\n"
            f"新增文件：{preview.get('added_files', 0)}\n"
            f"更新文件：{preview.get('updated_files', 0)}\n"
            f"跳过未变化文件：{preview.get('skipped_files', 0)}\n"
            f"预计新增/重建 chunks：{preview.get('estimated_chunks', 0)}\n"
            f"会调用 DS 预处理：{'是' if preview.get('will_call_deepseek') else '否'}\n"
            f"会调用远程 Embedding：{'是' if preview.get('will_call_embedding') else '否'}\n"
            f"将替换：{'、'.join(preview.get('files', {}).get('updated', [])) or '无'}\n\n"
            + "\n".join(data_flow_notice(building=True)) + "\n更新会替换同名文件，保留未选中的卷。是否继续？"
        )
        reply = QMessageBox.question(
            self,
            "确认增量更新",
            message,
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return
        self._run_async(
            update_corpus_incrementally,
            file_paths,
            corpus_name=corpus_name,
            model=self._selected_build_model(),
            busy_text=f"正在增量更新知识库：{corpus_name}",
            progress_title="增量更新知识库",
            success_handler=partial(self._handle_incremental_success, corpus_name),
            error_title="增量更新失败",
            cancellable=True,
        )

    def manage_aliases(self) -> None:
        corpus_names = available_corpus_names()
        if not corpus_names:
            QMessageBox.information(self, "没有可管理的知识库", "请先创建至少一个知识库。")
            return
        aliases = load_alias_entries()
        dialog = AliasManagerDialog(corpus_names, aliases if isinstance(aliases, dict) else {}, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        for corpus_name, entries in dialog.aliases().items():
            save_alias_entries(corpus_name, entries)
        self._append_log("别名表已保存，后续检索会自动使用。")
        QMessageBox.information(self, "别名已保存", "别名表已保存，后续检索会自动扩展关键词。")

    def export_package(self) -> None:
        scope = self._selected_search_scope()
        if not scope["corpora"]:
            QMessageBox.warning(self, "请选择知识库", "导出前请勾选至少一个知识库。")
            return
        if scope["volumes"]:
            QMessageBox.warning(self, "只支持整本导出", "当前选择包含部分卷，请勾选需要导出的整本知识库。")
            return
        target_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出 StoryRAG 建库包",
            "storyrag_kb_package.zip",
            "StoryRAG Package (*.zip)",
        )
        if not target_path:
            return
        self._run_async(
            export_knowledge_package,
            target_path,
            corpus_names=scope["corpora"],
            busy_text="正在导出建库包",
            success_handler=self._handle_export_package_success,
            error_title="导出失败",
            cancellable=True,
        )

    def import_package(self) -> None:
        package_path, _ = QFileDialog.getOpenFileName(
            self,
            "导入 StoryRAG 建库包",
            "",
            "StoryRAG Package (*.zip)",
        )
        if not package_path:
            return
        try:
            info = inspect_knowledge_package(package_path)
        except Exception:
            traceback_text = traceback.format_exc()
            self._append_log(traceback_text)
            QMessageBox.critical(self, "导入失败", "只能导入通过本软件导出的 StoryRAG 建库包。")
            return
        conflicts = list(info.get("conflicts", []))
        corpus_names = ", ".join(info.get("corpus_names", []))
        message = (
            "只能导入通过本软件导出的建库包。\n\n"
            f"包内知识库：{corpus_names or '未知'}\n"
            "导入会恢复原始 TXT、预处理结果和向量索引。"
        )
        if conflicts:
            message += f"\n\n检测到同名知识库：{', '.join(conflicts)}\n继续导入将覆盖这些本地知识库。"
        reply = QMessageBox.question(
            self,
            "确认导入建库包",
            message,
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return
        self._run_async(
            import_knowledge_package,
            package_path,
            overwrite_corpora=bool(conflicts),
            busy_text="正在导入建库包",
            success_handler=self._handle_import_package_success,
            error_title="导入失败",
        )

    def ask_question(self) -> None:
        if self.busy or self._close_after_workers:
            return
        original_question = self.question_input.toPlainText()
        question = original_question.strip()
        if not question:
            return

        selected_contexts = self._selected_context_payloads()
        search_scope = self._selected_search_scope()
        if not search_scope.get("corpora"):
            QMessageBox.information(self, "未选择搜索范围", "请先在左侧至少勾选一个知识库或卷册。")
            return
        corpus_names = list(search_scope.get("corpora", []))
        request_history = [message.copy() for message in self.chat_history]
        request_history.append({"role": "user", "content": question})
        self.pending_question = original_question
        self.pending_chat_widget = self._append_chat("user", question)
        self.question_input.clear()

        self._run_async(
            ask_story_question,
            question=question,
            corpus_names=corpus_names,
            search_scope=search_scope,
            question_history=request_history,
            selected_contexts=selected_contexts,
            model=self._selected_ask_model(),
            busy_text="正在检索证据并生成回答",
            success_handler=partial(self._handle_answer_success, question, search_scope, selected_contexts),
            error_title="问答失败",
            cancellable=True,
            is_question=True,
        )

    def cancel_question(self) -> None:
        worker = self.foreground_worker
        if worker is None or not self.pending_question:
            return
        worker.cancel()
        self._restore_pending_question()
        self._finish_foreground("问答已停止")
        if self.question_pool.tryTake(worker):
            self._handle_worker_finished(worker)

    def _restore_pending_question(self) -> None:
        if not self.pending_question:
            return
        self.question_input.setPlainText(self.pending_question)
        self.pending_question = ""
        if self.pending_chat_widget is not None:
            self._remove_chat_row(self.pending_chat_widget)
            self.pending_chat_widget = None

    def clear_chat(self) -> None:
        if self.pending_question:
            return
        self.chat_history.clear()
        self.chat_message_index = 0
        self._clear_chat_widgets()
        self.details_browser.clear()
        self.debug_table.clearContents()
        self.debug_table.setRowCount(0)
        self._clear_followup_cards()
        self.current_followup_options.clear()
        self._clear_query_records()
        self._append_log("已清空当前对话。")

    def pin_checked_followup_contexts(self) -> None:
        added = 0
        known_ids = {str(item.get("option_id")) for item in self.pinned_contexts}
        for card in self.evidence_cards:
            checkbox = card.get("checkbox")
            if checkbox is None or not checkbox.isChecked():
                continue
            payload = card.get("payload") or {}
            option_id = str(payload.get("option_id", ""))
            if not option_id or option_id in known_ids:
                continue
            self.pinned_contexts.append(payload)
            known_ids.add(option_id)
            added += 1
        self._refresh_pinned_list()
        if added:
            self._append_log(f"已固定 {added} 条证据，供后续追问复用。")

    def clear_pinned_contexts(self) -> None:
        self.pinned_contexts.clear()
        self._refresh_pinned_list()
        self._append_log("已清空固定证据。")

    def remove_selected_pinned_contexts(self) -> None:
        selected_ids = {
            str((card.get("payload") or {}).get("option_id", ""))
            for card in getattr(self, "pinned_cards", [])
            if card.get("checkbox") is not None and card["checkbox"].isChecked()
        }
        if not selected_ids:
            return
        self.pinned_contexts = [
            item for item in self.pinned_contexts if str(item.get("option_id", "")) not in selected_ids
        ]
        self._refresh_pinned_list()
        self._append_log(f"已移除 {len(selected_ids)} 条固定证据。")

    def _handle_import_success(self, corpus_name: str, result) -> None:
        saved_paths, file_count = result
        self.refresh_workspace()
        self._append_log(
            f"知识库“{corpus_name}”导入完成，新增 {len(saved_paths)} 个文件，当前总文本数 {file_count}。"
        )
        QMessageBox.information(
            self,
            "导入完成",
            f"知识库“{corpus_name}”已完成构建。\n导入文件数：{len(saved_paths)}\n当前总文本数：{file_count}",
        )

    def _handle_rebuild_success(self, corpus_name: str, file_count: int) -> None:
        self.refresh_workspace()
        self._append_log(f"知识库“{corpus_name}”重建完成，当前总文本数 {file_count}。")
        QMessageBox.information(
            self,
            "重建完成",
            f"知识库“{corpus_name}”已完成重建。\n当前总文本数：{file_count}",
        )

    def _handle_incremental_success(self, corpus_name: str, result: dict) -> None:
        self.refresh_workspace()
        message = (
            f"知识库“{corpus_name}”增量更新完成。\n"
            f"新增文件：{result.get('added_files', 0)}\n"
            f"更新文件：{result.get('updated_files', 0)}\n"
            f"跳过未变化文件：{result.get('skipped_files', 0)}\n"
            f"新增正文 chunks：{result.get('new_chunks', 0)}\n"
            f"写入向量 chunks：{result.get('written_chunks', 0)}\n"
            f"角色表重算：{'是' if result.get('role_index_rebuilt') else '否'}"
        )
        self._append_log(message)
        QMessageBox.information(self, "增量更新完成", message)

    def _handle_export_package_success(self, result: dict) -> None:
        self._append_log(
            f"建库包导出完成：{result.get('path')}，知识库 {result.get('corpus_count')} 个，chunks {result.get('chunk_count')}。"
        )
        QMessageBox.information(
            self,
            "导出完成",
            f"建库包已导出。\n路径：{result.get('path')}\n知识库：{result.get('corpus_count')} 个\nChunks：{result.get('chunk_count')}",
        )

    def _handle_import_package_success(self, result: dict) -> None:
        self.refresh_workspace()
        names = ", ".join(result.get("corpus_names", []))
        self._append_log(f"建库包导入完成：{names}")
        QMessageBox.information(self, "导入完成", f"已导入知识库：{names or '未知'}")

    def _handle_answer_success(
        self, question: str, search_scope: dict, selected_contexts: list[dict], payload: dict
    ) -> None:
        logger.info("Desktop answer UI update started.")
        retrieval_result = payload["retrieval_result"]
        validated = payload["validated_response"]
        record = {
            "question": question,
            "retrieval_result": retrieval_result,
            "validated": validated,
            "followup_options": list(payload.get("followup_context_options", [])),
            "selected_contexts": selected_contexts,
            "search_scope": search_scope,
            "debug_rows": format_debug_table(retrieval_result.chunks),
        }
        self._render_query_record(record)
        answer_row = self._append_chat("assistant", validated.answer, blocked=validated.is_blocked)
        try:
            self._store_query_record(record)
        except Exception:
            self._remove_chat_row(answer_row)
            raise
        self.chat_history.extend([
            {"role": "user", "content": question},
            {"role": "assistant", "content": validated.answer},
        ])
        self.pending_question = ""
        self.pending_chat_widget = None
        self._append_log("问答完成，已刷新证据与调试面板。")

    def _run_async(
        self,
        fn,
        *args,
        busy_text: str,
        success_handler,
        error_title: str,
        progress_title: str | None = None,
        cancellable: bool = False,
        is_question: bool = False,
        **kwargs,
    ) -> None:
        if self.busy or self._close_after_workers or (not is_question and self._workspace_busy()):
            return
        worker = FunctionWorker(fn, *args, cancellable=cancellable, **kwargs)
        self.foreground_worker = worker
        self._set_busy_state(True, busy_text)
        if progress_title:
            worker.kwargs["progress_callback"] = (
                lambda percent, message="", _worker=worker: _worker._emit("progress", int(percent), str(message))
            )
            worker.signals.progress.connect(self._handle_build_progress)
            self.build_progress_worker = worker
            self._show_build_progress(progress_title, busy_text)
        self.active_workers.append(worker)
        worker.signals.result.connect(partial(self._handle_worker_success, worker, success_handler))
        worker.signals.error.connect(partial(self._handle_worker_error, worker, error_title))
        worker.signals.cancelled.connect(partial(self._handle_worker_cancelled, worker))
        worker.signals.finished.connect(partial(self._handle_worker_finished, worker))
        pool = self.question_pool if is_question else self.thread_pool
        pool.start(worker)

    def _handle_worker_success(self, worker: FunctionWorker, success_handler, result) -> None:
        if worker is not self.foreground_worker:
            return
        logger.info("Desktop worker success signal received.")
        question_running = bool(self.pending_question)
        if not question_running:
            self._finish_foreground("就绪")
        if self.build_progress_worker is worker:
            self._finish_build_progress(True, "处理完成")
        try:
            success_handler(result)
        except Exception:
            if question_running:
                self._restore_pending_question()
                self._finish_foreground("就绪")
            traceback_text = traceback.format_exc()
            self._append_log(traceback_text)
            QMessageBox.critical(
                self,
                "界面更新失败",
                traceback_text.splitlines()[-1] if traceback_text else "未知错误",
            )
        else:
            if question_running:
                self._finish_foreground("就绪")

    def _handle_worker_error(self, worker: FunctionWorker, title: str, traceback_text: str) -> None:
        if worker is not self.foreground_worker:
            return
        logger.error("Desktop worker error signal received.")
        self._restore_pending_question()
        self._finish_foreground("就绪")
        self._append_log(traceback_text)
        if self.build_progress_worker is worker:
            self._finish_build_progress(False, traceback_text.splitlines()[-1] if traceback_text else "处理失败")
        QMessageBox.critical(self, title, traceback_text.splitlines()[-1] if traceback_text else "未知错误")

    def _handle_worker_cancelled(self, worker: FunctionWorker, message: str) -> None:
        if worker is not self.foreground_worker:
            return
        logger.info("Desktop worker cancelled: %s", message)
        self._restore_pending_question()
        self._finish_foreground("已取消")
        self._append_log(message or "后台任务已安全取消。")
        if self.build_progress_worker is worker:
            self._finish_build_progress(False, "任务已取消，旧知识库结果已保留")

    def _finish_foreground(self, text: str) -> None:
        self.foreground_worker = None
        if not self._close_after_workers:
            self._set_busy_state(False, text)

    def _handle_worker_finished(self, worker: FunctionWorker) -> None:
        if worker not in self.active_workers:
            return
        self.active_workers.remove(worker)
        if self.build_progress_worker is worker:
            self.build_progress_worker = None
        self._sync_workspace_actions()
        logger.info(f"Desktop worker finished. active_workers={len(self.active_workers)}")
        if self._close_after_workers and not self.active_workers:
            QTimer.singleShot(0, self.close)

    def _show_build_progress(self, title: str, status: str) -> None:
        if self.build_progress_dialog is None:
            self.build_progress_dialog = BuildProgressDialog(self)
        self.build_progress_dialog.start(title, status)
        self.build_progress_dialog.show()
        self.build_progress_dialog.raise_()
        self.build_progress_dialog.activateWindow()

    def _handle_build_progress(self, percent: int, message: str) -> None:
        if self.build_progress_dialog is not None:
            self.build_progress_dialog.set_progress(percent, message)

    def _finish_build_progress(self, success: bool, message: str) -> None:
        if self.build_progress_dialog is not None:
            self.build_progress_dialog.finish(success=success, message=message)

    def _set_busy_state(self, busy: bool, text: str) -> None:
        self.busy = busy
        self.status_label.setText(text)
        self.send_button.setEnabled(not busy)
        question_running = bool(self.pending_question)
        self.question_input.setReadOnly(question_running)
        self.clear_chat_button.setEnabled(not question_running)
        self.stop_question_button.setVisible(question_running)
        self._sync_workspace_actions()

    def _workspace_busy(self) -> bool:
        return self.busy or any(worker is not self.model_refresh_worker for worker in self.active_workers)

    def _sync_workspace_actions(self) -> None:
        enabled = not self._workspace_busy()
        self.import_button.setEnabled(enabled)
        self.incremental_button.setEnabled(enabled)
        self.export_package_button.setEnabled(enabled)
        self.import_package_button.setEnabled(enabled)
        self.rebuild_button.setEnabled(enabled)
        self.alias_button.setEnabled(enabled)
        self._sync_volume_actions()
        if self.save_settings_button is not None:
            self.save_settings_button.setEnabled(enabled)

    def _sync_debug_tab_visibility(self) -> None:
        if self.right_tabs is None or self.debug_tab is None:
            return
        enabled = str(load_runtime_settings().get(DEBUG_PANEL_SETTING, "0")).strip() == "1"
        current_index = self.right_tabs.indexOf(self.debug_tab)
        if enabled and current_index == -1:
            self.right_tabs.insertTab(min(1, self.right_tabs.count()), self.debug_tab, "调试")
            self.debug_tab_visible = True
        elif not enabled and current_index != -1:
            self.right_tabs.removeTab(current_index)
            self.debug_tab_visible = False

    def _populate_corpus_selector(self, corpora: list[dict]) -> None:
        existing_scope = self._selected_search_scope() if hasattr(self, "corpus_tree") else {}
        existing_volumes = existing_scope.get("volumes", {}) if isinstance(existing_scope, dict) else {}
        existing_corpora = set(existing_scope.get("corpora", []) if isinstance(existing_scope, dict) else [])
        self.corpus_tree.blockSignals(True)
        self.corpus_tree.clear()
        for record in corpora:
            name = str(record.get("corpus_name", "")).strip()
            if not name:
                continue
            root = QTreeWidgetItem([name])
            profiles = [p for p in record.get("preprocessing_profiles") or [] if isinstance(p, dict)]
            if profiles:
                lines = [
                    f"{p.get('pipeline_version') or '未知'} · 分块 {p.get('chunk_size') or '未知'} / 重叠 {p.get('chunk_overlap') if p.get('chunk_overlap') is not None else '未知'} · {p.get('document_count', 0)} 份"
                    for p in profiles
                ]
                root.setToolTip(0, "\n".join((["该库混用了多种预处理配置"] if len(profiles) > 1 else []) + lines))
            root.setFlags(root.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsDropEnabled)
            root.setFlags(root.flags() & ~Qt.ItemIsDragEnabled)
            root.setData(0, Qt.UserRole, {"type": "corpus", "corpus_name": name})
            root.setCheckState(0, Qt.Checked if not existing_corpora or name in existing_corpora else Qt.Unchecked)
            volumes = list((self.scope_catalog.get(name) or {}).get("volumes", []) or [])
            selected_volume_indices = {int(value) for value in existing_volumes.get(name, []) if str(value).isdigit()}
            has_real_volume = False
            for volume in volumes:
                volume_index = volume.get("volume_index")
                if volume_index is None:
                    continue
                has_real_volume = True
                label = f"{volume.get('volume_label') or f'第{volume_index}卷'} ({volume.get('chunk_count', 0)})"
                child = QTreeWidgetItem([label])
                child.setFlags(child.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsDragEnabled)
                child.setData(
                    0,
                    Qt.UserRole,
                    {
                        "type": "volume",
                        "corpus_name": name,
                        "volume_id": str(volume.get("volume_id") or ""),
                        "volume_index": int(volume_index),
                    },
                )
                if selected_volume_indices:
                    child.setCheckState(0, Qt.Checked if int(volume_index) in selected_volume_indices else Qt.Unchecked)
                else:
                    child.setCheckState(0, Qt.Checked)
                root.addChild(child)
            if not has_real_volume:
                child = QTreeWidgetItem(["全部内容（未标卷）"])
                child.setFlags(child.flags() & ~Qt.ItemIsUserCheckable)
                child.setData(0, Qt.UserRole, {"type": "unlabeled", "corpus_name": name})
                root.addChild(child)
            self.corpus_tree.addTopLevelItem(root)
            root.setExpanded(True)
        self.corpus_tree.blockSignals(False)
        self._sync_volume_actions()
        self._update_scope_warning()
        self._update_question_placeholder()

    def _store_query_record(self, record: dict) -> None:
        question = _truncate_ui_text(record["question"].replace("\n", " "), 80)
        chunk_count = len(record["followup_options"])
        row = len(self.query_records)
        with QSignalBlocker(self.query_record_list):
            self.query_record_list.addItem(f"{row + 1}. {question}  ({chunk_count} chunks)")
            self.query_record_list.setCurrentRow(row)
        self.query_records.append(record)

    def restore_query_record(self, row: int) -> None:
        if row < 0 or row >= len(self.query_records):
            return
        self._render_query_record(self.query_records[row])
        self._append_log(f"Restored query record #{row + 1}.")

    def _render_query_record(self, record: dict) -> None:
        self._render_answer_details(
            record["retrieval_result"],
            record["validated"],
            selected_contexts=record["selected_contexts"],
            search_scope=record["search_scope"],
        )
        self._render_debug_table(record["debug_rows"])
        self._populate_followup_options(record["followup_options"])
        self.current_followup_options = list(record["followup_options"])

    def _clear_query_records(self) -> None:
        self.query_records.clear()
        if hasattr(self, "query_record_list"):
            self.query_record_list.blockSignals(True)
            self.query_record_list.clear()
            self.query_record_list.blockSignals(False)

    def _populate_followup_options(self, options: list[dict]) -> None:
        self._clear_followup_cards()
        by_id = {
            str(option.get("option_id", "")): option
            for option in options
            if str(option.get("option_id", "")).strip()
        }
        for option in options:
            self._add_evidence_card(option, by_id=by_id)

    def _clear_followup_cards(self) -> None:
        self.evidence_cards.clear()
        if not hasattr(self, "followup_layout"):
            return
        while self.followup_layout.count() > 1:
            item = self.followup_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _clear_chat_widgets(self) -> None:
        if not hasattr(self, "chat_layout"):
            return
        while self.chat_layout.count() > 1:
            item = self.chat_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _add_context_card(
        self,
        option: dict,
        *,
        by_id: dict[str, dict],
        target_layout: QVBoxLayout,
        registry: list[dict[str, Any]],
        checkbox_tooltip: str,
    ) -> None:
        card = QFrame()
        card.setProperty("evidenceCard", True)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(10, 8, 10, 8)
        card_layout.setSpacing(8)

        header = QHBoxLayout()
        checkbox = QCheckBox()
        checkbox.setToolTip(checkbox_tooltip)
        checkbox.setMinimumSize(28, 28)
        checkbox.setFocusPolicy(Qt.NoFocus)
        header.addWidget(checkbox, 0, Qt.AlignTop)

        title = QLabel(_evidence_source_label(option))
        title.setProperty("evidenceTitle", True)
        title.setWordWrap(True)
        title.setTextInteractionFlags(Qt.TextSelectableByMouse)
        header.addWidget(title, 1)

        toggle_button = QPushButton("展开")
        toggle_button.setProperty("compact", True)
        toggle_button.setProperty("quiet", True)
        toggle_button.setFixedWidth(58)
        header.addWidget(toggle_button, 0, Qt.AlignTop)
        card_layout.addLayout(header)

        detail = QLabel(_evidence_detail_text(option, by_id=by_id))
        detail.setWordWrap(True)
        detail.setTextInteractionFlags(Qt.TextSelectableByMouse)
        detail.setVisible(False)
        detail.setProperty("evidenceDetail", True)
        card_layout.addWidget(detail)

        def toggle_detail() -> None:
            visible = not detail.isVisible()
            detail.setVisible(visible)
            toggle_button.setText("收起" if visible else "展开")

        toggle_button.clicked.connect(toggle_detail)
        target_layout.insertWidget(max(0, target_layout.count() - 1), card)
        registry.append({"checkbox": checkbox, "payload": option, "card": card})

    def _add_evidence_card(self, option: dict, *, by_id: dict[str, dict]) -> None:
        self._add_context_card(
            option,
            by_id=by_id,
            target_layout=self.followup_layout,
            registry=self.evidence_cards,
            checkbox_tooltip="勾选后可固定为追问上下文",
        )

    def _refresh_pinned_list(self) -> None:
        self.pinned_cards.clear()
        if hasattr(self, "pinned_layout"):
            while self.pinned_layout.count() > 1:
                item = self.pinned_layout.takeAt(0)
                widget = item.widget()
                if widget is not None:
                    widget.deleteLater()
            by_id = {
                str(payload.get("option_id", "")): payload
                for payload in self.pinned_contexts
                if str(payload.get("option_id", "")).strip()
            }
            for payload in self.pinned_contexts:
                self._add_context_card(
                    payload,
                    by_id=by_id,
                    target_layout=self.pinned_layout,
                    registry=self.pinned_cards,
                    checkbox_tooltip="勾选后可从固定证据中移除",
                )
        self.pinned_summary_label.setText(f"已固定证据 {len(self.pinned_contexts)} 条")

    def _render_answer_details(
        self, retrieval_result, validated, *, selected_contexts: list[dict], search_scope: dict
    ) -> None:
        selected_context_text = format_selected_contexts(selected_contexts)
        selected_context_text = _truncate_ui_text(selected_context_text, 12000)
        parts = [
            f"<b>Knowledge Related:</b> {html.escape(str(validated.is_related))}",
            f"<b>Blocked:</b> {html.escape(str(validated.is_blocked))}",
            f"<b>Premise Status:</b> {html.escape(validated.premise_status)}",
            f"<b>Answer Mode:</b> {html.escape(validated.answer_mode)}",
            f"<b>Reason:</b> {html.escape(validated.reason)}",
            f"<b>Evidence Quotes:</b> {html.escape(' | '.join(validated.evidence_quotes) if validated.evidence_quotes else '无')}",
            f"<b>Search Scope:</b> {html.escape(_format_search_scope(search_scope))}",
            f"<b>Core Question:</b> {html.escape(retrieval_result.query_plan.core_question)}",
            f"<b>Retrieval Focus:</b> {html.escape(retrieval_result.query_plan.retrieval_focus)}",
            f"<b>Retrieval Query:</b> {html.escape(retrieval_result.retrieval_query)}",
            f"<b>LLM Query Preprocessing:</b> {html.escape('used' if getattr(retrieval_result.query_plan, 'used_llm_enrichment', False) else 'heuristic fallback')}",
            f"<b>Query Modes:</b> {html.escape(', '.join(retrieval_result.query_plan.query_modes))}",
            f"<b>Keywords:</b> {html.escape(', '.join(retrieval_result.keywords))}",
            f"<b>Pinned / Selected Follow-up Evidence:</b><br><pre>{html.escape(selected_context_text or '无')}</pre>",
        ]
        self.details_browser.setHtml("<br>".join(parts))

    def _render_debug_table(self, rows: list[dict]) -> None:
        if not rows:
            self.debug_table.clear()
            self.debug_table.setRowCount(0)
            self.debug_table.setColumnCount(0)
            return
        headers = list(rows[0].keys())
        self.debug_table.setColumnCount(len(headers))
        self.debug_table.setHorizontalHeaderLabels(headers)
        self.debug_table.setRowCount(len(rows))
        for row_index, row in enumerate(rows):
            for col_index, header in enumerate(headers):
                value = _compact_table_value(row.get(header, ""))
                self.debug_table.setItem(row_index, col_index, QTableWidgetItem(str(value)))
        for col_index in range(len(headers)):
            self.debug_table.setColumnWidth(col_index, 140)

    def _append_chat(self, role: str, text: str, *, blocked: bool = False) -> QWidget:
        self.chat_message_index += 1
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(10)

        bubble = QFrame()
        bubble.setProperty("chatBubbleUser" if role == "user" else "chatBubbleAssistant", True)
        if role != "user":
            bubble.setProperty("blocked", blocked)
        bubble_layout = QVBoxLayout(bubble)
        bubble_layout.setContentsMargins(12, 9, 12, 10)
        bubble_layout.setSpacing(6)

        role_label = QLabel("你" if role == "user" else "助手")
        role_label.setProperty("chatRole", True)
        bubble_layout.addWidget(role_label)

        content = QLabel(text)
        content.setWordWrap(True)
        content.setTextInteractionFlags(Qt.TextSelectableByMouse)
        content.setMinimumWidth(180)
        content.setMaximumWidth(self._chat_bubble_max_width())
        bubble_layout.addWidget(content)

        if role == "user":
            row_layout.addStretch(1)
            row_layout.addWidget(bubble, 0, Qt.AlignRight)
        else:
            row_layout.addWidget(bubble, 0, Qt.AlignLeft)
            row_layout.addStretch(1)

        self.chat_layout.insertWidget(max(0, self.chat_layout.count() - 1), row)
        self.chat_scroll.verticalScrollBar().setValue(self.chat_scroll.verticalScrollBar().maximum())
        return row

    def _remove_chat_row(self, row: QWidget) -> None:
        self.chat_layout.removeWidget(row)
        row.hide()
        row.deleteLater()
        self.chat_message_index -= 1

    def _chat_bubble_max_width(self) -> int:
        if not hasattr(self, "chat_scroll"):
            return 660
        return max(360, int(self.chat_scroll.viewport().width() * 0.66))

    def open_log_window(self) -> None:
        if self.log_dialog is None:
            self.log_dialog = LogViewerDialog(self)
            self.log_dialog.clearRequested.connect(self._clear_log_lines)
        self.log_dialog.set_lines(self.log_lines)
        self.log_dialog.show()
        self.log_dialog.raise_()
        self.log_dialog.activateWindow()

    def _record_log_line(self, line: str) -> None:
        self.log_lines.append(line)
        if len(self.log_lines) > MAX_LOG_LINES:
            del self.log_lines[: len(self.log_lines) - MAX_LOG_LINES]
        if self.log_dialog is not None and self.log_dialog.isVisible():
            self.log_dialog.append_line(line)

    def _clear_log_lines(self) -> None:
        self.log_lines.clear()
        if self.log_dialog is not None:
            self.log_dialog.clear()

    def _append_log(self, text: str) -> None:
        logger.info(str(text))

    def _selected_corpus_names(self) -> list[str]:
        return list(self._selected_search_scope().get("corpora", []))

    def _selected_search_scope(self) -> dict[str, Any]:
        selected: list[str] = []
        volumes: dict[str, list[int]] = {}
        if not hasattr(self, "corpus_tree"):
            return {"corpora": selected, "volumes": volumes}
        for row in range(self.corpus_tree.topLevelItemCount()):
            root = self.corpus_tree.topLevelItem(row)
            data = root.data(0, Qt.UserRole) or {}
            corpus_name = str(data.get("corpus_name") or root.text(0)).strip()
            if not corpus_name or root.checkState(0) == Qt.Unchecked:
                continue
            selected.append(corpus_name)
            child_indices: list[int] = []
            checked_children = 0
            checkable_children = 0
            for index in range(root.childCount()):
                child = root.child(index)
                child_data = child.data(0, Qt.UserRole) or {}
                if child_data.get("type") != "volume":
                    continue
                checkable_children += 1
                if child.checkState(0) == Qt.Checked:
                    checked_children += 1
                    try:
                        child_indices.append(int(child_data.get("volume_index")))
                    except (TypeError, ValueError):
                        logger.debug("分卷索引无法解析为整数,已跳过:%r", child_data.get("volume_index"))
            if checkable_children and checked_children and checked_children < checkable_children:
                volumes[corpus_name] = sorted(set(child_indices))
        return {"corpora": selected, "volumes": volumes}

    def _populate_model_combo(
        self,
        combo: DropdownSelect,
        *,
        options: list[dict[str, str]] | None = None,
        preferred_value: str | None = None,
    ) -> None:
        active_options = options or self.model_options
        if not active_options:
            payload = load_chat_model_options(fetch_from_api=False)
            active_options = list(payload.get("options", []) or [])
            self.model_options = active_options

        current_value = (preferred_value or self._combo_model_value(combo)).strip()
        combo.clear()
        values: list[str] = []
        selected_index = 0
        for option in active_options:
            value = str(option.get("value") or option.get("label") or "").strip()
            if not value:
                continue
            label = str(option.get("label") or value).strip()
            combo.addItem(label, value)
            values.append(value)
            if current_value and value == current_value:
                selected_index = len(values) - 1
        if current_value and current_value not in values:
            combo.addItem(current_value, current_value)
            selected_index = len(values)
        if values or current_value:
            combo.setCurrentIndex(selected_index)

    def _selected_ask_model(self) -> str:
        return self._combo_model_value(self.ask_model_combo) or "deepseek-v4-pro"

    def _selected_build_model(self) -> str:
        return self._combo_model_value(self.build_model_combo) or "deepseek-v4-pro"

    @staticmethod
    def _combo_model_value(combo: DropdownSelect) -> str:
        return str(combo.currentData() or combo.currentText() or "").strip()

    @staticmethod
    def _preserved_model_value(current: str, options: list[dict[str, str]], *, source: str) -> str:
        current = str(current or "").strip()
        if not current:
            return ""
        values = {str(option.get("value") or option.get("label") or "").strip() for option in options}
        if current in values or source != "api":
            return current
        legacy_defaults = {
            "dsv4pro",
            "ds-v4-pro",
            "deepseek-v4pro",
            "deepseek-v4-pro",
            "dsv4flash",
            "ds-v4-flash",
            "deepseek-v4flash",
            "deepseek-v4-flash",
        }
        if current.lower() in legacy_defaults:
            return ""
        return current

    def _selected_context_payloads(self) -> list[dict]:
        selected = list(self.pinned_contexts)
        known_ids = {str(item.get("option_id", "")) for item in selected}
        for card in self.evidence_cards:
            checkbox = card.get("checkbox")
            if checkbox is None or not checkbox.isChecked():
                continue
            payload = card.get("payload") or {}
            option_id = str(payload.get("option_id", ""))
            if option_id and option_id in known_ids:
                continue
            selected.append(payload)
            if option_id:
                known_ids.add(option_id)
        return selected

    def _set_all_corpora_checked(self, checked: bool) -> None:
        state = Qt.Checked if checked else Qt.Unchecked
        self.corpus_tree.blockSignals(True)
        for row in range(self.corpus_tree.topLevelItemCount()):
            root = self.corpus_tree.topLevelItem(row)
            root.setCheckState(0, state)
            for index in range(root.childCount()):
                child = root.child(index)
                data = child.data(0, Qt.UserRole) or {}
                if data.get("type") == "volume":
                    child.setCheckState(0, state)
        self.corpus_tree.blockSignals(False)
        self._update_scope_warning()

    def _handle_scope_item_changed(self, item: QTreeWidgetItem, column: int) -> None:
        data = item.data(0, Qt.UserRole) or {}
        self.corpus_tree.blockSignals(True)
        if data.get("type") == "corpus":
            state = item.checkState(0)
            for index in range(item.childCount()):
                child = item.child(index)
                child_data = child.data(0, Qt.UserRole) or {}
                if child_data.get("type") == "volume":
                    child.setCheckState(0, state)
        elif data.get("type") == "volume":
            parent = item.parent()
            if parent is not None:
                any_checked = any(
                    parent.child(index).checkState(0) == Qt.Checked
                    for index in range(parent.childCount())
                    if (parent.child(index).data(0, Qt.UserRole) or {}).get("type") == "volume"
                )
                parent.setCheckState(0, Qt.Checked if any_checked else Qt.Unchecked)
        self.corpus_tree.blockSignals(False)
        self._sync_volume_actions()
        self._update_scope_warning()

    def _selected_volume_items(self) -> list[QTreeWidgetItem]:
        return [
            item
            for item in self.corpus_tree.selectedItems()
            if (item.data(0, Qt.UserRole) or {}).get("type") == "volume"
        ]

    def _sync_volume_actions(self) -> None:
        if hasattr(self, "delete_volumes_button"):
            self.delete_volumes_button.setEnabled(bool(self._selected_volume_items()) and not self._workspace_busy())

    def _handle_volume_rows_moved(self, parent, _start: int, _end: int, _destination, _row: int) -> None:
        if parent != _destination:
            QTimer.singleShot(0, self.refresh_workspace)
            return
        item = self.corpus_tree.itemFromIndex(parent)
        if item is None:
            return
        root_data = item.data(0, Qt.UserRole) or {}
        if root_data.get("type") != "corpus":
            return
        corpus_name = str(root_data.get("corpus_name") or "").strip()
        volume_ids = []
        for index in range(item.childCount()):
            child_data = item.child(index).data(0, Qt.UserRole) or {}
            if child_data.get("type") == "volume" and child_data.get("volume_id"):
                volume_ids.append(str(child_data["volume_id"]))
        if volume_ids:
            self._run_async(
                reorder_file_volumes,
                corpus_name,
                volume_ids,
                busy_text="正在保存卷顺序",
                success_handler=lambda _result: self._handle_volume_order_saved(corpus_name),
                error_title="保存卷顺序失败",
            )

    def _handle_volume_order_saved(self, corpus_name: str) -> None:
        self.refresh_workspace()
        self._append_log(f"知识库“{corpus_name}”的文件卷顺序已保存。")

    def delete_selected_volumes(self) -> None:
        selected = self._selected_volume_items()
        if not selected:
            return
        groups: dict[str, list[dict]] = {}
        for item in selected:
            data = item.data(0, Qt.UserRole) or {}
            corpus_name = str(data.get("corpus_name") or "").strip()
            volume_id = str(data.get("volume_id") or "").strip()
            if corpus_name and volume_id:
                groups.setdefault(corpus_name, []).append({"volume_id": volume_id, "label": item.text(0).rsplit(" (", 1)[0]})
        if len(groups) != 1:
            QMessageBox.warning(self, "不能跨知识库删除", "一次只能删除同一知识库中的文件卷。")
            return
        corpus_name, volumes = next(iter(groups.items()))
        dialog = DeleteVolumesDialog([str(volume["label"]) for volume in volumes], self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self._run_async(
            delete_file_volumes,
            corpus_name,
            [str(volume["volume_id"]) for volume in volumes],
            busy_text="正在删除文件卷",
            success_handler=partial(self._handle_volumes_deleted, corpus_name),
            error_title="删除文件卷失败",
        )

    def _handle_volumes_deleted(self, corpus_name: str, result: dict) -> None:
        self.refresh_workspace()
        self._append_log(f"知识库“{corpus_name}”已删除 {result.get('deleted_count', 0)} 个文件卷。")

    def _update_scope_warning(self) -> None:
        scope = self._selected_search_scope()
        has_volume_filter = any(values for values in scope.get("volumes", {}).values())
        if has_volume_filter:
            self.scope_warning_label.setText("已选择具体卷：未标卷旧内容不会参与搜索；如需纳入请重建知识库。")
        else:
            self.scope_warning_label.setText("")
        self.scope_warning_label.setVisible(has_volume_filter)
        self._update_question_placeholder()

    def _update_question_placeholder(self) -> None:
        if not hasattr(self, "question_input"):
            return
        scope = self._selected_search_scope() if hasattr(self, "corpus_tree") else {"corpora": []}
        corpora = list(scope.get("corpora", []) or [])
        if not self.has_corpora:
            self.question_input.setPlaceholderText("需要先建库，点击这里选择 TXT 并建库")
            return
        if not corpora:
            self.question_input.setPlaceholderText("请先在左侧选择要搜索的知识库")
            return
        names = corpora[:2]
        joined = " 和 ".join(names)
        if len(corpora) > 2:
            joined += f" 等 {len(corpora)} 个知识库"
        self.question_input.setPlaceholderText(f"围绕 {joined} 提问")

    def clear_pinned_button_proxy(self) -> QPushButton:
        button = QPushButton("清空全部")
        button.setProperty("compact", True)
        button.setProperty("danger", True)
        button.clicked.connect(self.clear_pinned_contexts)
        return button

    @staticmethod
    def _card() -> QFrame:
        frame = QFrame()
        frame.setProperty("card", True)
        return frame

    @staticmethod
    def _section_label(text: str) -> QLabel:
        label = QLabel(text)
        label.setProperty("sectionTitle", True)
        return label


def _truncate_ui_text(text: str, limit: int) -> str:
    text = str(text or "")
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + f"\n\n[UI truncated: showing first {limit} characters]"


def _compact_table_value(value: Any, limit: int = 180) -> str:
    text = " ".join(str(value).split())
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def _format_search_scope(scope: dict[str, Any]) -> str:
    corpora = list(scope.get("corpora", []) or [])
    volumes = scope.get("volumes", {}) if isinstance(scope.get("volumes", {}), dict) else {}
    if not corpora:
        return "未选择知识库"
    parts = []
    for corpus in corpora:
        selected_volumes = volumes.get(corpus) or []
        if selected_volumes:
            rendered = "、".join(f"第{int(index)}卷" for index in selected_volumes)
            parts.append(f"{corpus}（{rendered}）")
        else:
            parts.append(f"{corpus}（全部）")
    return "；".join(parts)


def _evidence_source_label(option: dict[str, Any]) -> str:
    role = str(option.get("context_role_label") or option.get("context_role") or "Evidence")
    source = str(option.get("source") or "").strip()
    chapter = str(option.get("chapter") or "").strip()
    chunk_index = str(option.get("chunk_index") or "?").strip()
    score = option.get("score")
    score_text = f"{float(score):.3f}" if isinstance(score, (int, float)) else "?"
    source_labels = {
        "dense": "向量",
        "keyword": "关键词",
        "keyword_combo": "组合关键词",
        "volume": "分卷",
    }
    raw_sources = {str(value).strip() for value in option.get("retrieval_sources", []) or [] if str(value).strip()}
    retrieval_sources = [value for value in source_labels if value in raw_sources]
    retrieval_text = " + ".join(source_labels[value] for value in retrieval_sources)
    source_tag = f" / 召回方式：{retrieval_text}" if retrieval_text else ""
    if option.get("context_merge_reason") == "continuous_retrieval_chunks":
        prefix = "[Merged]"
    else:
        prefix = "[Expanded]" if option.get("has_expanded_context") else ("[Neighbor]" if option.get("is_context_expansion") else "[Primary]")
    return f"{prefix} {source} / {chapter} / chunk {chunk_index} / score {score_text} / {role}{source_tag}"


def _evidence_detail_text(option: dict[str, Any], *, by_id: dict[str, dict] | None = None) -> str:
    parts = []
    persons = ", ".join(str(value) for value in option.get("persons", [])[:8] if value)
    events = ", ".join(str(value) for value in option.get("events", [])[:6] if value)
    reason = str(option.get("expansion_reason") or "").strip()
    if persons:
        parts.append(f"Persons: {persons}")
    if events:
        parts.append(f"Events: {events}")
    if reason:
        parts.append(f"Expansion reason: {reason}")
    context_parts = _ordered_evidence_context(option, by_id or {})
    if context_parts:
        parts.append("\n\n".join(context_parts))
    return "\n\n".join(parts) if parts else "(No preview text)"


def _ordered_evidence_context(option: dict[str, Any], by_id: dict[str, dict]) -> list[str]:
    current_text = str(option.get("page_content") or option.get("preview") or "").strip()
    if not current_text:
        return []

    if option.get("has_expanded_context"):
        return [f"【合并上下文】\n{current_text}"]

    if option.get("is_context_expansion"):
        return [f"【相邻上下文】\n{current_text}"]

    chunks: list[str] = []
    prev_id = str(option.get("prev_chunk_id") or "").strip()
    next_id = str(option.get("next_chunk_id") or "").strip()
    prev = by_id.get(prev_id)
    next_item = by_id.get(next_id)

    if prev:
        prev_text = str(prev.get("page_content") or "").strip()
        if prev_text:
            chunks.append(f"【前一条】\n{prev_text}")
    elif prev_id:
        chunks.append("【前一条】\n未进入本轮召回结果。")

    chunks.append(f"【本条】\n{current_text}")

    if next_item:
        next_text = str(next_item.get("page_content") or "").strip()
        if next_text:
            chunks.append(f"【后一条】\n{next_text}")
    elif next_id:
        chunks.append("【后一条】\n未进入本轮召回结果。")

    return chunks
