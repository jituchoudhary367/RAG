"""
Phoenix Tracer
==============
Sends RAG pipeline traces to Arize Phoenix for real-time LLM observability,
embedding visualisation, and retrieval analysis.

Phoenix ingests OpenTelemetry spans with semantic conventions defined by
OpenInference.  This tracer emits spans that conform to the
``openinference-semantic-conventions`` schema so Phoenix can render them
natively in its UI (retrieval traces, LLM spans, embeddings explorer).

Features
--------
  • OpenInference-compliant span attributes
  • Retrieval document spans (one child span per retrieved chunk)
  • LLM input/output capture
  • Embedding dimension tracking
  • Graceful no-op when phoenix / opentelemetry are absent
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)

try:
    from opentelemetry import trace as otel_trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    _OTEL_AVAILABLE = True
except ImportError:  # pragma: no cover
    _OTEL_AVAILABLE = False

try:
    from openinference.instrumentation import using_attributes
    from openinference.semconv.trace import (
        SpanAttributes,
        DocumentAttributes,
        EmbeddingAttributes,
        MessageAttributes,
        OpenInferenceMimeTypeValues,
        OpenInferenceSpanKindValues,
    )
    _OPENINFERENCE_AVAILABLE = True
except ImportError:  # pragma: no cover
    _OPENINFERENCE_AVAILABLE = False
    # Define attribute keys inline so the module works without the package
    class SpanAttributes:  # type: ignore
        INPUT_VALUE              = "input.value"
        INPUT_MIME_TYPE          = "input.mime_type"
        OUTPUT_VALUE             = "output.value"
        LLM_MODEL_NAME           = "llm.model_name"
        LLM_TOKEN_COUNT_PROMPT   = "llm.token_count.prompt"
        LLM_TOKEN_COUNT_COMPLETION = "llm.token_count.completion"
        LLM_TOKEN_COUNT_TOTAL    = "llm.token_count.total"
        RETRIEVAL_DOCUMENTS      = "retrieval.documents"
        EMBEDDING_MODEL_NAME     = "embedding.model_name"
        OPENINFERENCE_SPAN_KIND  = "openinference.span.kind"

try:
    import phoenix as px
    _PHOENIX_AVAILABLE = True
except ImportError:  # pragma: no cover
    _PHOENIX_AVAILABLE = False

from observability.schemas.trace_record import TraceRecord, PipelineStage, TraceStatus


# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------

@dataclass
class PhoenixConfig:
    # Phoenix collector endpoint (default: local)
    collector_endpoint: str = "http://localhost:6006/v1/traces"
    endpoint_env: str = "PHOENIX_COLLECTOR_ENDPOINT"
    # Service name used in OTEL resource
    service_name: str = "rag-pipeline"
    service_version: str = "1.0.0"
    # Whether to launch a local Phoenix server (dev mode)
    launch_local: bool = False
    local_port: int = 6006


# ------------------------------------------------------------------
# OTEL provider (module-level singleton)
# ------------------------------------------------------------------

_PROVIDER: Optional[Any] = None


def _init_provider(cfg: PhoenixConfig) -> Optional[Any]:
    global _PROVIDER
    if not _OTEL_AVAILABLE:
        return None
    if _PROVIDER is not None:
        return _PROVIDER

    try:
        from opentelemetry.sdk.resources import Resource, SERVICE_NAME, SERVICE_VERSION
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        endpoint = os.environ.get(cfg.endpoint_env, cfg.collector_endpoint)

        if cfg.launch_local and _PHOENIX_AVAILABLE:
            px.launch_app(port=cfg.local_port)
            logger.info("Phoenix local server launched on port %d.", cfg.local_port)

        resource = Resource({
            SERVICE_NAME:    cfg.service_name,
            SERVICE_VERSION: cfg.service_version,
        })
        exporter = OTLPSpanExporter(endpoint=endpoint)
        provider = TracerProvider(resource=resource)
        provider.add_span_processor(BatchSpanProcessor(exporter))
        otel_trace.set_tracer_provider(provider)
        _PROVIDER = provider
        logger.info("Phoenix/OTEL TracerProvider initialised → %s", endpoint)
        return provider
    except Exception as exc:
        logger.error("Failed to initialise Phoenix tracer: %s", exc)
        return None


# ------------------------------------------------------------------
# Attribute setters
# ------------------------------------------------------------------

def _set_retrieval_attrs(span: Any, record: TraceRecord) -> None:
    """Attach retrieval document attributes in OpenInference format."""
    # Phoenix expects a JSON-serialised list of document dicts
    docs = []
    for i in range(record.retrieval.retrieved_chunks):
        docs.append({
            "document.id":      f"doc_{i}",
            "document.score":   record.retrieval.top_final_score if i == 0 else None,
            "document.content": "",   # full text not stored on TraceRecord to keep it small
        })
    try:
        span.set_attribute(SpanAttributes.RETRIEVAL_DOCUMENTS, json.dumps(docs))
    except Exception:
        pass


def _set_llm_attrs(span: Any, record: TraceRecord) -> None:
    try:
        span.set_attribute(SpanAttributes.LLM_MODEL_NAME, record.llm_model)
        span.set_attribute(SpanAttributes.LLM_TOKEN_COUNT_PROMPT,     record.token_usage.input_tokens)
        span.set_attribute(SpanAttributes.LLM_TOKEN_COUNT_COMPLETION, record.token_usage.output_tokens)
        span.set_attribute(SpanAttributes.LLM_TOKEN_COUNT_TOTAL,      record.token_usage.total_tokens)
    except Exception:
        pass


# ------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------

class PhoenixTracer:
    """
    Emit RAG pipeline traces as OpenInference-compliant OTEL spans
    for Arize Phoenix.

    Usage
    -----
    ::

        tracer = PhoenixTracer(PhoenixConfig(launch_local=True))
        tracer.trace(record)
    """

    def __init__(self, config: Optional[PhoenixConfig] = None) -> None:
        self.cfg = config or PhoenixConfig()
        self._provider = _init_provider(self.cfg)
        self._tracer = (
            otel_trace.get_tracer(self.cfg.service_name)
            if _OTEL_AVAILABLE and self._provider
            else None
        )

    # ------------------------------------------------------------------
    def trace(self, record: TraceRecord) -> None:
        """Emit a TraceRecord as an OTEL span tree."""
        if not self._tracer:
            return
        try:
            self._emit(record)
        except Exception as exc:
            logger.error("PhoenixTracer.trace failed: %s", exc, exc_info=True)

    # ------------------------------------------------------------------
    def _emit(self, record: TraceRecord) -> None:
        tracer = self._tracer

        # Root span = full pipeline run
        with tracer.start_as_current_span(
            name="rag_pipeline",
            attributes={
                SpanAttributes.INPUT_VALUE:             record.query,
                SpanAttributes.OUTPUT_VALUE:            record.status.value,
                SpanAttributes.OPENINFERENCE_SPAN_KIND: "CHAIN",
                "rag.trace_id":         record.trace_id,
                "rag.latency_ms":       record.latency_ms,
                "rag.cost_usd":         record.cost_usd,
                "rag.hallucination":    record.hallucination.hallucination_score,
                "rag.status":           record.status.value,
                "session.id":           record.session_id,
                "user.id":              record.user_id,
            },
        ) as root_span:
            if record.status == TraceStatus.FAILURE:
                root_span.set_status(otel_trace.StatusCode.ERROR, record.error or "")

            # Child span: retrieval
            if record.retrieval.retrieved_chunks > 0:
                with tracer.start_as_current_span(
                    name="retrieval",
                    attributes={"openinference.span.kind": "RETRIEVER"},
                ) as ret_span:
                    _set_retrieval_attrs(ret_span, record)
                    ret_span.set_attribute(
                        "retrieval.chunk_count", record.retrieval.retrieved_chunks
                    )

            # Child span: LLM generation
            if record.token_usage.input_tokens > 0:
                with tracer.start_as_current_span(
                    name="llm_generation",
                    attributes={"openinference.span.kind": "LLM"},
                ) as llm_span:
                    _set_llm_attrs(llm_span, root_span)
                    _set_llm_attrs(llm_span, record)

            # Per-stage spans from SpanRecord list
            for span_rec in record.spans:
                stage_name = span_rec.stage.value
                with tracer.start_as_current_span(
                    name=stage_name,
                    attributes={
                        "rag.stage":        stage_name,
                        "rag.latency_ms":   span_rec.latency_ms,
                        "rag.stage_status": span_rec.status.value,
                        **{f"rag.{k}": str(v) for k, v in span_rec.metadata.items()},
                    },
                ) as stage_span:
                    if span_rec.status == TraceStatus.FAILURE:
                        stage_span.set_status(
                            otel_trace.StatusCode.ERROR, span_rec.error or ""
                        )

    # ------------------------------------------------------------------
    def shutdown(self) -> None:
        if self._provider and hasattr(self._provider, "shutdown"):
            try:
                self._provider.shutdown()
            except Exception as exc:
                logger.warning("Phoenix provider shutdown error: %s", exc)
