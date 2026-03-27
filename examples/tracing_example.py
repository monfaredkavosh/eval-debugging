"""
Structured Logging and Tracing for LLM Calls

Demonstrates a tracing framework for LLM-powered clinical applications.
Captures inputs, outputs, latency, token usage, and evaluation scores
in a structured format suitable for debugging and observability.

No external dependencies required -- uses Python stdlib.
"""

from __future__ import annotations

import json
import time
import uuid
import logging
import hashlib
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Optional
from contextlib import contextmanager
from pathlib import Path


# ---------------------------------------------------------------------------
# Trace Data Models
# ---------------------------------------------------------------------------

@dataclass
class SpanMetadata:
    """Metadata for a single trace span."""
    model: str = ""
    temperature: float = 0.0
    max_tokens: int = 0
    prompt_version: str = ""
    prompt_hash: str = ""


@dataclass
class TokenUsage:
    """Token usage for an LLM call."""
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class TraceSpan:
    """
    A single span in a trace -- represents one LLM call or processing step.

    Spans can be nested to represent multi-step chains:
        trace
        +-- span: retrieve_context
        +-- span: generate_summary
            +-- span: llm_call
            +-- span: post_process
    """
    span_id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    trace_id: str = ""
    parent_span_id: Optional[str] = None
    name: str = ""
    span_type: str = "generic"  # "llm_call", "retrieval", "processing", "evaluation"

    # Timing
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    duration_ms: float = 0.0

    # Input/Output
    input_data: dict = field(default_factory=dict)
    output_data: dict = field(default_factory=dict)

    # LLM-specific
    metadata: SpanMetadata = field(default_factory=SpanMetadata)
    token_usage: TokenUsage = field(default_factory=TokenUsage)

    # Status
    status: str = "pending"  # "pending", "running", "success", "error"
    error_message: Optional[str] = None

    # Tags for filtering
    tags: list[str] = field(default_factory=list)


@dataclass
class Trace:
    """
    A complete trace representing an end-to-end request.

    Contains one or more spans representing individual steps.
    """
    trace_id: str = field(default_factory=lambda: str(uuid.uuid4())[:16])
    session_id: str = ""
    request_type: str = ""
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    total_duration_ms: float = 0.0
    spans: list[TraceSpan] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)

    # Aggregate metrics
    total_tokens: int = 0
    total_llm_calls: int = 0
    eval_scores: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# PII Redactor (Critical for Healthcare)
# ---------------------------------------------------------------------------

class PIIRedactor:
    """
    Redacts personally identifiable information from trace data.

    In healthcare applications, traces MUST NOT contain real patient data.
    This redactor provides a basic implementation; production systems
    should use a more sophisticated NER-based approach.
    """

    # Patterns that might indicate PII
    REDACT_PATTERNS = [
        # Simple patterns for demonstration
        (r"\b\d{3}-\d{2}-\d{4}\b", "[SSN_REDACTED]"),  # SSN
        (r"\b\d{3}-\d{3}-\d{4}\b", "[PHONE_REDACTED]"),  # Phone
        (r"\b[A-Z][a-z]+ [A-Z][a-z]+\b", "[NAME_REDACTED]"),  # Names (simplistic)
    ]

    @staticmethod
    def redact(text: str) -> str:
        """Redact potential PII from text."""
        import re
        result = text
        for pattern, replacement in PIIRedactor.REDACT_PATTERNS:
            result = re.sub(pattern, replacement, result)
        return result

    @staticmethod
    def hash_identifier(identifier: str) -> str:
        """One-way hash an identifier for correlation without exposing PII."""
        return hashlib.sha256(identifier.encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Trace Logger
# ---------------------------------------------------------------------------

class TraceLogger:
    """
    Structured trace logger for LLM applications.

    Captures traces as structured JSON, suitable for ingestion by
    observability platforms (W&B, LangSmith, Datadog, etc.).
    """

    def __init__(
        self,
        service_name: str = "clinical-llm-service",
        log_file: Optional[str] = None,
        redact_pii: bool = True,
    ):
        self.service_name = service_name
        self.redact_pii = redact_pii
        self.redactor = PIIRedactor()
        self._traces: list[Trace] = []
        self._active_trace: Optional[Trace] = None
        self._active_spans: list[TraceSpan] = []

        # Set up structured logger
        self.logger = logging.getLogger(f"trace.{service_name}")
        self.logger.setLevel(logging.DEBUG)

        if not self.logger.handlers:
            handler: logging.Handler
            if log_file:
                handler = logging.FileHandler(log_file)
            else:
                handler = logging.StreamHandler()

            formatter = logging.Formatter(
                '{"timestamp":"%(asctime)s","level":"%(levelname)s","message":%(message)s}'
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)

    @contextmanager
    def trace(self, request_type: str, session_id: str = "", tags: Optional[list[str]] = None):
        """Context manager for a complete trace."""
        trace = Trace(
            request_type=request_type,
            session_id=session_id,
            start_time=datetime.now(timezone.utc).isoformat(),
            tags=tags or [],
        )
        self._active_trace = trace

        self.logger.info(json.dumps({
            "event": "trace_start",
            "trace_id": trace.trace_id,
            "request_type": request_type,
        }))

        start = time.perf_counter()
        try:
            yield trace
            trace.end_time = datetime.now(timezone.utc).isoformat()
            trace.total_duration_ms = (time.perf_counter() - start) * 1000

            # Compute aggregates
            trace.total_tokens = sum(
                s.token_usage.total_tokens for s in trace.spans
            )
            trace.total_llm_calls = sum(
                1 for s in trace.spans if s.span_type == "llm_call"
            )

            self.logger.info(json.dumps({
                "event": "trace_end",
                "trace_id": trace.trace_id,
                "duration_ms": round(trace.total_duration_ms, 2),
                "total_tokens": trace.total_tokens,
                "total_llm_calls": trace.total_llm_calls,
                "status": "success",
            }))
        except Exception as e:
            trace.end_time = datetime.now(timezone.utc).isoformat()
            trace.total_duration_ms = (time.perf_counter() - start) * 1000

            self.logger.error(json.dumps({
                "event": "trace_error",
                "trace_id": trace.trace_id,
                "error": str(e),
                "duration_ms": round(trace.total_duration_ms, 2),
            }))
            raise
        finally:
            self._traces.append(trace)
            self._active_trace = None

    @contextmanager
    def span(
        self,
        name: str,
        span_type: str = "generic",
        tags: Optional[list[str]] = None,
        metadata: Optional[SpanMetadata] = None,
    ):
        """Context manager for a single span within a trace."""
        if self._active_trace is None:
            raise RuntimeError("Cannot create span outside of a trace context")

        parent_id = self._active_spans[-1].span_id if self._active_spans else None

        span = TraceSpan(
            trace_id=self._active_trace.trace_id,
            parent_span_id=parent_id,
            name=name,
            span_type=span_type,
            start_time=datetime.now(timezone.utc).isoformat(),
            status="running",
            tags=tags or [],
            metadata=metadata or SpanMetadata(),
        )

        self._active_spans.append(span)
        self._active_trace.spans.append(span)

        start = time.perf_counter()
        try:
            yield span
            span.status = "success"
        except Exception as e:
            span.status = "error"
            span.error_message = str(e)
            raise
        finally:
            span.end_time = datetime.now(timezone.utc).isoformat()
            span.duration_ms = (time.perf_counter() - start) * 1000
            self._active_spans.pop()

            # Log span completion
            log_data = {
                "event": "span_end",
                "trace_id": span.trace_id,
                "span_id": span.span_id,
                "name": span.name,
                "type": span.span_type,
                "status": span.status,
                "duration_ms": round(span.duration_ms, 2),
            }
            if span.token_usage.total_tokens > 0:
                log_data["tokens"] = span.token_usage.total_tokens

            self.logger.info(json.dumps(log_data))

    def get_traces(self) -> list[dict]:
        """Return all captured traces as dictionaries."""
        return [asdict(t) for t in self._traces]

    def get_trace_summary(self) -> dict:
        """Return aggregate summary across all traces."""
        if not self._traces:
            return {"total_traces": 0}

        durations = [t.total_duration_ms for t in self._traces]
        tokens = [t.total_tokens for t in self._traces]

        return {
            "total_traces": len(self._traces),
            "avg_duration_ms": round(sum(durations) / len(durations), 2),
            "max_duration_ms": round(max(durations), 2),
            "min_duration_ms": round(min(durations), 2),
            "total_tokens_used": sum(tokens),
            "avg_tokens_per_trace": round(sum(tokens) / len(tokens), 2),
        }


# ---------------------------------------------------------------------------
# Simulated LLM Service (for demonstration)
# ---------------------------------------------------------------------------

class SimulatedClinicalLLM:
    """
    Simulates an LLM service for clinical summarization.
    Integrated with tracing to demonstrate the pattern.
    """

    def __init__(self, tracer: TraceLogger):
        self.tracer = tracer

    def _simulate_llm_call(
        self,
        prompt: str,
        model: str = "gpt-4",
        temperature: float = 0.3,
    ) -> tuple[str, TokenUsage]:
        """Simulate an LLM API call with realistic latency and token counts."""
        # Simulate processing time
        time.sleep(0.05)  # 50ms simulated latency

        # Simulate token counting
        input_tokens = len(prompt.split()) * 2  # Rough approximation
        output_tokens = 150  # Fixed for simulation

        # Simulate output
        output = (
            "Assessment: 67M with T2DM, HTN, stage IIIA NSCLC s/p C1 "
            "carboplatin/pemetrexed. Tolerating treatment with expected side "
            "effects. Plan: Monitor WBC (currently 3.2), adjust diabetes "
            "management (fasting BG 180-240), recheck creatinine (1.3)."
        )

        return output, TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens)

    def summarize_clinical_note(
        self,
        patient_context: str,
        prompt_version: str = "v1.0",
    ) -> str:
        """Generate a clinical summary with full tracing."""

        with self.tracer.trace(
            request_type="clinical_summarization",
            tags=["clinical", "summarization", prompt_version],
        ) as trace:

            # Step 1: Context retrieval (simulated)
            with self.tracer.span(
                name="retrieve_context",
                span_type="retrieval",
                tags=["rag"],
            ) as retrieval_span:
                time.sleep(0.02)  # Simulate retrieval latency
                retrieved_context = patient_context  # In real RAG, this would be retrieved
                retrieval_span.input_data = {"query_length": len(patient_context)}
                retrieval_span.output_data = {"chunks_retrieved": 3, "relevance_score": 0.87}

            # Step 2: Generate summary
            prompt = (
                f"You are a clinical assistant. Summarize the following patient "
                f"context into an assessment and plan.\n\n{retrieved_context}"
            )
            prompt_hash = hashlib.md5(prompt.encode()).hexdigest()[:8]

            with self.tracer.span(
                name="generate_summary",
                span_type="llm_call",
                metadata=SpanMetadata(
                    model="gpt-4",
                    temperature=0.3,
                    max_tokens=500,
                    prompt_version=prompt_version,
                    prompt_hash=prompt_hash,
                ),
                tags=["llm", "gpt-4"],
            ) as llm_span:
                output, token_usage = self._simulate_llm_call(prompt)
                llm_span.input_data = {"prompt_length": len(prompt), "prompt_hash": prompt_hash}
                llm_span.output_data = {"output_length": len(output)}
                llm_span.token_usage = token_usage

            # Step 3: Post-processing
            with self.tracer.span(
                name="post_process",
                span_type="processing",
                tags=["formatting"],
            ) as post_span:
                time.sleep(0.01)
                # Simulate formatting/validation
                final_output = output.strip()
                post_span.input_data = {"raw_length": len(output)}
                post_span.output_data = {"final_length": len(final_output), "was_modified": False}

            # Step 4: Quality check
            with self.tracer.span(
                name="quality_check",
                span_type="evaluation",
                tags=["eval", "safety"],
            ) as eval_span:
                time.sleep(0.01)
                # Simulate safety check
                safety_score = 0.95
                eval_span.output_data = {
                    "safety_score": safety_score,
                    "passed_safety_check": safety_score > 0.8,
                    "flags": [],
                }
                trace.eval_scores["safety"] = safety_score

            return final_output


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def run_demo() -> None:
    """Demonstrate structured tracing for clinical LLM applications."""

    print("=" * 70)
    print("STRUCTURED TRACING FOR CLINICAL LLM APPLICATIONS")
    print("=" * 70)

    # Initialize tracer
    tracer = TraceLogger(
        service_name="clinical-summarizer",
        redact_pii=True,
    )

    # Initialize simulated service
    service = SimulatedClinicalLLM(tracer)

    # Sample patient context
    patient_context = """
    Patient: 67-year-old male with Type 2 diabetes mellitus (HbA1c 8.2%),
    hypertension (on lisinopril 20mg daily), and recently diagnosed stage IIIA
    non-small cell lung cancer. Presents for follow-up after first cycle of
    carboplatin/pemetrexed chemotherapy.
    """

    # Run multiple requests to build up trace data
    print("\n--- Running 3 simulated requests ---\n")

    for i, version in enumerate(["v1.0", "v1.1", "v1.2"], 1):
        print(f"  Request {i} (prompt {version})... ", end="")
        result = service.summarize_clinical_note(patient_context, prompt_version=version)
        print(f"done ({len(result)} chars)")

    # Display trace summary
    print("\n--- Trace Summary ---\n")
    summary = tracer.get_trace_summary()
    for key, value in summary.items():
        print(f"  {key:30s}: {value}")

    # Display detailed trace for the last request
    print("\n--- Last Trace Detail ---\n")
    traces = tracer.get_traces()
    last_trace = traces[-1]

    print(f"  Trace ID:      {last_trace['trace_id']}")
    print(f"  Request Type:  {last_trace['request_type']}")
    print(f"  Duration:      {last_trace['total_duration_ms']:.2f} ms")
    print(f"  Total Tokens:  {last_trace['total_tokens']}")
    print(f"  LLM Calls:     {last_trace['total_llm_calls']}")
    print(f"  Tags:          {last_trace['tags']}")
    print(f"\n  Spans:")

    for span in last_trace["spans"]:
        indent = "    " if span["parent_span_id"] is None else "      "
        print(
            f"{indent}[{span['span_type']:12s}] {span['name']:20s} "
            f"{span['duration_ms']:8.2f}ms  status={span['status']}"
        )
        if span["token_usage"]["total_tokens"] > 0:
            tu = span["token_usage"]
            print(
                f"{indent}  tokens: {tu['input_tokens']} in + "
                f"{tu['output_tokens']} out = {tu['total_tokens']} total"
            )

    # Export traces as JSON (for ingestion by observability platforms)
    print("\n--- Exported Trace JSON (last trace) ---\n")
    print(json.dumps(last_trace, indent=2, default=str)[:2000])
    if len(json.dumps(last_trace, indent=2, default=str)) > 2000:
        print("  ... (truncated)")

    print("\n" + "=" * 70)
    print("TRACING DEMO COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    run_demo()
