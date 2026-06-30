"""
OpenTelemetry Setup
===================
Configures the global OTEL TracerProvider and MeterProvider for the
RAG pipeline service.

Exporters supported (auto-detected from environment)
-----------------------------------------------------
  • OTLP/gRPC   → Jaeger, Grafana Tempo, Phoenix, any OTLP-compatible backend
  • OTLP/HTTP   → same, over HTTP/protobuf
  • Console     → stdout (development / debugging)
  • Prometheus  → metrics scraping (requires prometheus-client)

Usage
-----
::

    setup = OTelSetup.from_env()
    setup.configure()

    tracer = setup.get_tracer("rag.retrieval")
    meter  = setup.get_meter("rag.metrics")

    with tracer.start_as_current_span("retrieval") as span:
        span.set_attribute("chunks.retrieved", 10)
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# Core OTEL SDK
try:
    from opentelemetry import trace, metrics
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import (
        BatchSpanProcessor,
        ConsoleSpanExporter,
        SimpleSpanProcessor,
    )
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import (
        ConsoleMetricExporter,
        PeriodicExportingMetricReader,
    )
    from opentelemetry.sdk.resources import Resource, SERVICE_NAME, SERVICE_VERSION
    _OTEL_AVAILABLE = True
except ImportError:  # pragma: no cover
    _OTEL_AVAILABLE = False
    logger.warning("opentelemetry-sdk not installed – telemetry disabled.")

# OTLP exporters (optional)
try:
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter as OTLPGrpcTraceExporter
    from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter as OTLPGrpcMetricExporter
    _OTLP_GRPC_AVAILABLE = True
except ImportError:  # pragma: no cover
    _OTLP_GRPC_AVAILABLE = False

try:
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter as OTLPHttpTraceExporter
    _OTLP_HTTP_AVAILABLE = True
except ImportError:  # pragma: no cover
    _OTLP_HTTP_AVAILABLE = False

# Prometheus (optional)
try:
    from opentelemetry.exporter.prometheus import PrometheusMetricReader
    _PROMETHEUS_AVAILABLE = True
except ImportError:  # pragma: no cover
    _PROMETHEUS_AVAILABLE = False


# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------

@dataclass
class OTelConfig:
    service_name: str = "rag-pipeline"
    service_version: str = "1.0.0"
    environment: str = "production"

    # Trace export
    trace_exporter: str = "otlp_grpc"   # "otlp_grpc" | "otlp_http" | "console" | "none"
    trace_endpoint: str = "http://localhost:4317"

    # Metric export
    metric_exporter: str = "prometheus"  # "prometheus" | "otlp_grpc" | "console" | "none"
    metric_endpoint: str = "http://localhost:4317"
    metric_export_interval_ms: int = 30_000

    # Prometheus
    prometheus_port: int = 9090
    prometheus_start_server: bool = True

    # Sampling
    sample_rate: float = 1.0   # 1.0 = 100%, 0.1 = 10%

    # Extra resource attributes
    extra_attributes: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> "OTelConfig":
        return cls(
            service_name=os.environ.get("OTEL_SERVICE_NAME", "rag-pipeline"),
            service_version=os.environ.get("OTEL_SERVICE_VERSION", "1.0.0"),
            environment=os.environ.get("OTEL_ENVIRONMENT", "production"),
            trace_exporter=os.environ.get("OTEL_TRACE_EXPORTER", "otlp_grpc"),
            trace_endpoint=os.environ.get(
                "OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4317"
            ),
            metric_exporter=os.environ.get("OTEL_METRIC_EXPORTER", "prometheus"),
            prometheus_port=int(os.environ.get("PROMETHEUS_PORT", "9090")),
        )


# ------------------------------------------------------------------
# Public interface
# ------------------------------------------------------------------

class OTelSetup:
    """
    Configure the global OpenTelemetry TracerProvider and MeterProvider.

    Call :meth:`configure` once at application startup.  Subsequent calls
    to :meth:`get_tracer` and :meth:`get_meter` return instrumented objects.
    """

    def __init__(self, config: Optional[OTelConfig] = None) -> None:
        self.cfg = config or OTelConfig()
        self._tracer_provider: Optional[Any] = None
        self._meter_provider: Optional[Any] = None
        self._configured = False

    @classmethod
    def from_env(cls) -> "OTelSetup":
        return cls(OTelConfig.from_env())

    # ------------------------------------------------------------------
    def configure(self) -> None:
        """
        Set up the global OTEL providers.  Idempotent – safe to call multiple times.
        """
        if not _OTEL_AVAILABLE:
            logger.warning("OpenTelemetry SDK not available – skipping setup.")
            return
        if self._configured:
            return

        cfg = self.cfg
        resource = self._build_resource(cfg)

        self._tracer_provider = self._build_tracer_provider(cfg, resource)
        self._meter_provider  = self._build_meter_provider(cfg, resource)

        trace.set_tracer_provider(self._tracer_provider)
        metrics.set_meter_provider(self._meter_provider)

        self._configured = True
        logger.info(
            "OpenTelemetry configured (service=%s trace=%s metrics=%s).",
            cfg.service_name, cfg.trace_exporter, cfg.metric_exporter,
        )

    # ------------------------------------------------------------------
    def get_tracer(self, name: str) -> Any:
        if not _OTEL_AVAILABLE:
            return _NoopTracer()
        return trace.get_tracer(name)

    def get_meter(self, name: str) -> Any:
        if not _OTEL_AVAILABLE:
            return _NoopMeter()
        return metrics.get_meter(name)

    # ------------------------------------------------------------------
    def shutdown(self) -> None:
        for provider in (self._tracer_provider, self._meter_provider):
            if provider and hasattr(provider, "shutdown"):
                try:
                    provider.shutdown()
                except Exception as exc:
                    logger.warning("OTEL provider shutdown error: %s", exc)

    # ------------------------------------------------------------------
    # Builder helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_resource(cfg: OTelConfig) -> Any:
        attrs = {
            SERVICE_NAME:    cfg.service_name,
            SERVICE_VERSION: cfg.service_version,
            "deployment.environment": cfg.environment,
            **cfg.extra_attributes,
        }
        return Resource(attrs)

    def _build_tracer_provider(self, cfg: OTelConfig, resource: Any) -> Any:
        from opentelemetry.sdk.trace.sampling import TraceIdRatioBased, ALWAYS_ON
        sampler = ALWAYS_ON if cfg.sample_rate >= 1.0 else TraceIdRatioBased(cfg.sample_rate)
        provider = TracerProvider(resource=resource, sampler=sampler)

        exporter = self._build_span_exporter(cfg)
        if exporter:
            provider.add_span_processor(BatchSpanProcessor(exporter))
        return provider

    @staticmethod
    def _build_span_exporter(cfg: OTelConfig) -> Optional[Any]:
        name = cfg.trace_exporter.lower()
        if name == "none":
            return None
        if name == "console":
            return ConsoleSpanExporter()
        if name == "otlp_grpc" and _OTLP_GRPC_AVAILABLE:
            return OTLPGrpcTraceExporter(endpoint=cfg.trace_endpoint)
        if name == "otlp_http" and _OTLP_HTTP_AVAILABLE:
            return OTLPHttpTraceExporter(endpoint=cfg.trace_endpoint)
        logger.warning("Span exporter '%s' unavailable – falling back to console.", name)
        return ConsoleSpanExporter()

    def _build_meter_provider(self, cfg: OTelConfig, resource: Any) -> Any:
        readers = []
        name = cfg.metric_exporter.lower()

        if name == "prometheus" and _PROMETHEUS_AVAILABLE:
            if cfg.prometheus_start_server:
                try:
                    from prometheus_client import start_http_server
                    start_http_server(cfg.prometheus_port)
                    logger.info("Prometheus metrics server on port %d.", cfg.prometheus_port)
                except Exception as exc:
                    logger.warning("Could not start Prometheus server: %s", exc)
            readers.append(PrometheusMetricReader())

        elif name == "otlp_grpc" and _OTLP_GRPC_AVAILABLE:
            exporter = OTLPGrpcMetricExporter(endpoint=cfg.metric_endpoint)
            readers.append(
                PeriodicExportingMetricReader(
                    exporter, export_interval_millis=cfg.metric_export_interval_ms
                )
            )

        elif name == "console":
            readers.append(
                PeriodicExportingMetricReader(
                    ConsoleMetricExporter(),
                    export_interval_millis=cfg.metric_export_interval_ms,
                )
            )

        return MeterProvider(resource=resource, metric_readers=readers)


# ------------------------------------------------------------------
# No-op stubs (when OTEL not installed)
# ------------------------------------------------------------------

class _NoopSpan:
    def set_attribute(self, *a, **k): pass
    def set_status(self, *a, **k): pass
    def __enter__(self): return self
    def __exit__(self, *a): pass


class _NoopTracer:
    def start_as_current_span(self, *a, **k):
        return _NoopSpan()
    def start_span(self, *a, **k):
        return _NoopSpan()


class _NoopMeter:
    def create_counter(self, *a, **k): return _NoopInstrument()
    def create_histogram(self, *a, **k): return _NoopInstrument()
    def create_gauge(self, *a, **k): return _NoopInstrument()
    def create_up_down_counter(self, *a, **k): return _NoopInstrument()


class _NoopInstrument:
    def add(self, *a, **k): pass
    def record(self, *a, **k): pass
    def set(self, *a, **k): pass
