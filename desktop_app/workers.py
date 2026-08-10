from __future__ import annotations

import traceback
from threading import Event

from PySide6.QtCore import QObject, QRunnable, Signal, Slot

from core import OperationCancelled


class WorkerSignals(QObject):
    result = Signal(object)
    error = Signal(str)
    cancelled = Signal(str)
    progress = Signal(int, str)
    finished = Signal()


class FunctionWorker(QRunnable):
    def __init__(self, fn, *args, cancellable: bool = False, **kwargs) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self.fn = fn
        self.args = args
        self.kwargs = kwargs
        self.signals = WorkerSignals()
        self.cancel_event = Event() if cancellable else None
        if self.cancel_event is not None:
            self.kwargs.setdefault("cancel_event", self.cancel_event)

    @property
    def is_cancellable(self) -> bool:
        return self.cancel_event is not None

    def cancel(self) -> bool:
        if self.cancel_event is None:
            return False
        self.cancel_event.set()
        return True

    @Slot()
    def run(self) -> None:
        try:
            result = self.fn(*self.args, **self.kwargs)
        except OperationCancelled as exc:
            self._emit("cancelled", str(exc))
        except Exception:
            self._emit("error", traceback.format_exc())
        else:
            self._emit("result", result)
        finally:
            self._emit("finished")

    def _emit(self, signal_name: str, *args) -> None:
        try:
            getattr(self.signals, signal_name).emit(*args)
        except RuntimeError:
            # The Qt application may already be shutting down. Avoid masking the
            # original worker error with "Signal source has been deleted".
            return
