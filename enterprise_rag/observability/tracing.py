"""Trace-level instrumentation.

Modeled directly on the article's `splunk_ao` example: a `@trace(span_type=...)`
decorator that tags each function call with the stage it represents
(`retriever`, `llm`, `workflow`, `guardrail`, `rewriter`, `reranker`), so
downstream evaluators know which metrics apply to which span — "the
span type is what tells the platform which evaluators apply to which
stage." This project has no Splunk Agent Observability backend to ship
spans to, so `trace()` writes structured JSON lines to a local trace
log instead; the span shape (name, type, duration, input/output sizes,
metadata) is what you'd forward to a real backend, so wiring this up to
OpenTelemetry/OpenInference later is a change to `_emit`, not to every
call site.
"""
from __future__ import annotations

import functools
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

_LOCAL = threading.local()


@dataclass
class Span:
    name: str
    span_type: str
    trace_id: str
    started_at: float
    ended_at: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    @property
    def duration_ms(self) -> float:
        end = self.ended_at or time.perf_counter()
        return (end - self.started_at) * 1000

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "span": self.name,
            "span_type": self.span_type,
            "duration_ms": round(self.duration_ms, 2),
            "metadata": self.metadata,
            "error": self.error,
        }


class Tracer:
    """Collects spans per trace_id and can flush them to a JSONL file."""

    def __init__(self, log_path: Path | None = None):
        self.log_path = log_path
        self._spans: dict[str, list[Span]] = {}
        self._lock = threading.Lock()

    def start_span(self, trace_id: str, name: str, span_type: str, metadata: dict[str, Any] | None = None) -> Span:
        span = Span(name=name, span_type=span_type, trace_id=trace_id, started_at=time.perf_counter(), metadata=metadata or {})
        with self._lock:
            self._spans.setdefault(trace_id, []).append(span)
        return span

    def end_span(self, span: Span, error: str | None = None) -> None:
        span.ended_at = time.perf_counter()
        span.error = error
        self._emit(span)

    def _emit(self, span: Span) -> None:
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(span.to_dict()) + "\n")

    def spans_for_trace(self, trace_id: str) -> list[Span]:
        return self._spans.get(trace_id, [])


TRACER = Tracer()


def trace(span_type: str, name: str | None = None) -> Callable:
    """Decorator mirroring the article's `@log(span_type=...)` usage.

    Reads `trace_id` from the wrapped function's kwargs (or the first
    positional arg with a `.trace_id` attribute) so spans group under
    the right request without every call site plumbing a tracer object
    through by hand.
    """

    def decorator(func: Callable) -> Callable:
        span_name = name or func.__name__

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            trace_id = kwargs.get("trace_id") or getattr(args[0], "trace_id", "unknown") if args else "unknown"
            span = TRACER.start_span(trace_id, span_name, span_type)
            try:
                result = func(*args, **kwargs)
                return result
            except Exception as exc:  # noqa: BLE001 - we re-raise after recording
                TRACER.end_span(span, error=str(exc))
                raise
            else:
                TRACER.end_span(span)

        return wrapper

    return decorator
