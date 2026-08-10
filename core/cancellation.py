from __future__ import annotations

from threading import Event


class OperationCancelled(RuntimeError):
    """Raised when a long-running desktop operation is cancelled by the user."""


def raise_if_cancelled(cancel_event: Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise OperationCancelled("操作已取消，现有知识库结果保持不变。")
