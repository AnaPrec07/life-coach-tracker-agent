"""OpenTelemetry configuration for APEX.

Sets up:
  - TracerProvider → Google Cloud Trace exporter
  - MeterProvider  → Google Cloud Monitoring exporter
  - Structured logging via structlog → Cloud Logging

Call `configure_otel()` once at application startup.
"""

from __future__ import annotations

import logging
import os
import sys

import structlog
from opentelemetry import trace, metrics
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource, SERVICE_NAME, SERVICE_VERSION

from opentelemetry.exporter.cloud_trace import CloudTraceSpanExporter
from opentelemetry.exporter.cloud_monitoring import CloudMonitoringMetricsExporter
from opentelemetry.instrumentation.google_genai import GoogleGenAiSdkInstrumentor

_configured = False


def configure_otel() -> None:
    """Idempotent OTel setup — safe to call multiple times."""
    global _configured
    if _configured:
        return
    _configured = True

    # Lazy import to avoid circular dependency (agents.config → agents.__init__ → coordinator)
    from agents.config import settings  # noqa: PLC0415

    resource = Resource.create(
        {
            SERVICE_NAME: settings.otel_service_name,
            SERVICE_VERSION: settings.otel_service_version,
            "deployment.environment": os.getenv("DEPLOYMENT_ENV", settings.run_environment),
            "gcp.project_id": settings.gcp_project_id,
        }
    )

    # --- Traces ---
    tracer_provider = TracerProvider(resource=resource)
    cloud_trace_exporter = CloudTraceSpanExporter(project_id=settings.gcp_project_id)
    tracer_provider.add_span_processor(BatchSpanProcessor(cloud_trace_exporter))
    trace.set_tracer_provider(tracer_provider)

    # --- Metrics ---
    metric_reader = PeriodicExportingMetricReader(
        CloudMonitoringMetricsExporter(project_id=settings.gcp_project_id),
        export_interval_millis=60_000,  # push every 60 s
    )
    meter_provider = MeterProvider(resource=resource, metric_readers=[metric_reader])
    metrics.set_meter_provider(meter_provider)

    # --- Auto-instrument all google-genai SDK calls (captures prompts + responses) ---
    GoogleGenAiSdkInstrumentor().instrument(tracer_provider=tracer_provider)

    # --- Structured logging ---
    _configure_structlog(settings.log_level)


def _configure_structlog(log_level_str: str = "INFO") -> None:
    log_level = getattr(logging, log_level_str.upper(), logging.INFO)

    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    if sys.stdout.isatty():
        renderer: structlog.types.Processor = structlog.dev.ConsoleRenderer(colors=True)
    else:
        # Cloud Logging expects JSON
        renderer = structlog.processors.JSONRenderer()

    structlog.configure(
        processors=shared_processors + [renderer],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )


# ------------------------------------------------------------------
# Convenience tracer / meter accessors
# ------------------------------------------------------------------

def get_tracer(name: str = "apex") -> trace.Tracer:
    return trace.get_tracer(name)


def get_meter(name: str = "apex") -> metrics.Meter:
    return metrics.get_meter(name)
