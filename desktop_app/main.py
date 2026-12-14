from __future__ import annotations

import sys
import traceback

from PySide6.QtWidgets import QApplication, QMessageBox

from core.config import CHROMA_DB_DIR, PROCESSED_DIR
from knowledge_base.transactions import application_lock

from .theme import apply_theme
from .window import StoryRagWindow


def _install_excepthook() -> None:
    def handle_exception(exc_type, exc_value, exc_tb):
        traceback.print_exception(exc_type, exc_value, exc_tb)

    sys.excepthook = handle_exception


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    _install_excepthook()

    app = QApplication(argv)
    app.setApplicationName("StoryRAG Desktop")
    apply_theme(app)

    is_smoke_test = "--smoke-test" in argv
    try:
        with application_lock(PROCESSED_DIR, CHROMA_DB_DIR):
            window = StoryRagWindow(auto_refresh_models=not is_smoke_test)
            if is_smoke_test:
                print("SMOKE_OK")
                return 0
            window.show()
            return app.exec()
    except RuntimeError as exc:
        if is_smoke_test:
            raise
        QMessageBox.warning(None, "无法打开书库", str(exc))
        return 1
