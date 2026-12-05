from __future__ import annotations

import threading
import time


class RequestLimiter:
    """Synchronous minimum-interval limiter shared by provider adapters."""

    def __init__(self, min_interval_seconds: float = 2.0) -> None:
        if min_interval_seconds < 0:
            raise ValueError("min_interval_seconds must be non-negative.")
        self._min_interval_seconds = min_interval_seconds
        self._last_request_at: float | None = None
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            if self._last_request_at is not None:
                remaining = (
                    self._min_interval_seconds
                    - (time.monotonic() - self._last_request_at)
                )
                if remaining > 0:
                    time.sleep(remaining)
            self._last_request_at = time.monotonic()

