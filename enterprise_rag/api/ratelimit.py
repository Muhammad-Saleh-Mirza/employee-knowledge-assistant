"""Per-identity sliding-window rate limiter.

Protects the expensive path (retrieval + rerank + LLM generation) from a
single runaway client. It is **in-process**: with several API replicas each
one enforces its own window, so the effective limit is `replicas x limit`.
For a strict global limit put it at the gateway or back it with Redis;
the `allow()` interface here is what that swap would implement.
"""
from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from typing import Callable


class SlidingWindowRateLimiter:
    def __init__(self, limit: int, window_seconds: float = 60.0, clock: Callable[[], float] = time.monotonic):
        self.limit = limit
        self.window = window_seconds
        self._clock = clock
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> tuple[bool, float]:
        """Return (allowed, retry_after_seconds). limit <= 0 disables limiting."""
        if self.limit <= 0:
            return True, 0.0
        now = self._clock()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] >= self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return False, max(0.0, self.window - (now - hits[0]))
            hits.append(now)
            return True, 0.0
