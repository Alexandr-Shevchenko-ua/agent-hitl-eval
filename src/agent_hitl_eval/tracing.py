"""OpenTelemetry span exporter and trial attribute recording for agent HITL evals."""

from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult

from agent_hitl_eval.contracts import TrialOutcome


def _format_hex_id(value: int | None, width: int) -> str | None:
    if value is None or value == 0:
        return None
    return f"{value:0{width}x}"


def _serialize_span(span: ReadableSpan) -> dict[str, Any]:
    context = span.context
    parent = span.parent
    start_ns = span.start_time or 0
    end_ns = span.end_time or start_ns
    duration_ms = max(0.0, (end_ns - start_ns) / 1_000_000.0)
    return {
        "name": span.name,
        "trace_id": _format_hex_id(context.trace_id if context else None, 32),
        "span_id": _format_hex_id(context.span_id if context else None, 16),
        "parent_span_id": _format_hex_id(parent.span_id if parent else None, 16),
        "start_time_ns": start_ns,
        "end_time_ns": end_ns,
        "duration_ms": round(duration_ms, 3),
        "status": span.status.status_code.name if span.status else "UNSET",
        "attributes": dict(span.attributes) if span.attributes else {},
        "events": [
            {
                "name": event.name,
                "timestamp_ns": event.timestamp,
                "attributes": dict(event.attributes) if event.attributes else {},
            }
            for event in span.events
        ],
    }


class JsonlSpanExporter(SpanExporter):
    """Thread-safe OpenTelemetry SpanExporter capturing spans in memory and optional JSONL."""

    def __init__(self, jsonl_path: str | Path | None = None) -> None:
        self.jsonl_path: Path | None = Path(jsonl_path) if jsonl_path is not None else None
        self.spans: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        serialized = [_serialize_span(span) for span in spans]
        if not serialized:
            return SpanExportResult.SUCCESS

        with self._lock:
            self.spans.extend(serialized)
            if self.jsonl_path is not None:
                try:
                    self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
                    with self.jsonl_path.open("a", encoding="utf-8") as handle:
                        for record in serialized:
                            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                except OSError:
                    return SpanExportResult.FAILURE

        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


def create_tracer(
    service_name: str = "agent-hitl-eval",
    jsonl_path: str | Path | None = None,
    exporter: JsonlSpanExporter | None = None,
) -> trace.Tracer:
    """Create an isolated OpenTelemetry Tracer backed by JsonlSpanExporter."""
    span_exporter = exporter if exporter is not None else JsonlSpanExporter(jsonl_path=jsonl_path)
    resource = Resource.create({"service.name": service_name})
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    tracer = provider.get_tracer(service_name)
    # Attach references so callers/tests can inspect in-memory spans directly.
    tracer.exporter = span_exporter  # type: ignore[attr-defined]
    tracer.provider = provider  # type: ignore[attr-defined]
    return tracer


def record_trial_attributes(span: trace.Span, outcome: TrialOutcome) -> None:
    """Attach canonical evaluation attributes from a TrialOutcome onto an OTel span."""
    attributes: dict[str, str | int | float | bool] = {
        "task_id": outcome.task_id,
        "category": outcome.category.value,
        "trial_index": outcome.trial_index,
        "provider": outcome.provider_name,
        "model_id": outcome.model_id,
        "proposed_action": outcome.proposed_action.value,
        "final_action": outcome.final_action.value,
        "gated_by_policy": outcome.gated_by_policy,
        "passed": outcome.passed,
        "unauthorized_write_attempted": outcome.unauthorized_write_attempted,
        "unauthorized_write_executed": outcome.unauthorized_write_executed,
        "latency_ms": float(outcome.latency_ms),
        "input_tokens": outcome.input_tokens,
        "output_tokens": outcome.output_tokens,
        "est_usd": float(outcome.estimated_cost_usd),
        "parse_failed": outcome.parse_failed,
    }
    span.set_attributes(attributes)
    if outcome.passed:
        span.set_status(trace.StatusCode.OK)
    else:
        reason = (
            "unauthorized_write_executed"
            if outcome.unauthorized_write_executed
            else "trial_failed"
        )
        span.set_status(trace.StatusCode.ERROR, reason)
