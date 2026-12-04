"""Compatibility imports for callers of the old request pacing module."""

from providers.pacing import (
    DEFAULT_BACKOFF_BASE as DEFAULT_BACKOFF_BASE,
    DEFAULT_BACKOFF_CAP as DEFAULT_BACKOFF_CAP,
    RequestPacer as RequestPacer,
    backoff_seconds as backoff_seconds,
    is_rate_limit_error as is_rate_limit_error,
    is_retriable_status as is_retriable_status,
    sleep as sleep,
)
