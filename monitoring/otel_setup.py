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
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader, AggregationTemporality
from opentelemetry.sdk.resources import Resource, SERVICE_NAME, SERVICE_VERSION

from opentelemetry.exporter.cloud_trace import CloudTraceSpanExporter
from opentelemetry.exporter.cloud_monitoring import CloudMonitoringMetricsExporter


from agents.config import settings

_configured = False


def configure_otel() -> None:
    global _configured
    if _configured:
        return
    _configured = True

    resource = Resource.create(
        {
            SERVICE_NAME: settings.otel_service_name,
            SERVICE_VERSION: settings.otel_service_version,
            "deployment.environment": os.getenv("DEPLOYMENT_ENV", settings.run_environment),
            "gcp.project_id": settings.gcp_project_id,
            # Unique per deploy — gives each instance a fresh time series
            "generic_node/node_id": os.getenv("K_REVISION", f"local-{os.getpid()}"),
        }
    )

    # --- Traces (unchanged) ---
    tracer_provider = TracerProvider(resource=resource)
    cloud_trace_exporter = CloudTraceSpanExporter(project_id=settings.gcp_project_id)
    tracer_provider.add_span_processor(BatchSpanProcessor(cloud_trace_exporter))
    trace.set_tracer_provider(tracer_provider)

    # --- Metrics ---
    # metric_reader = PeriodicExportingMetricReader(
    #     CloudMonitoringMetricsExporter(
    #         project_id=settings.gcp_project_id,
    #     ),
    #     export_interval_millis=60_000,
    #     preferred_temporality={
    #     metrics.Counter: AggregationTemporality.DELTA,
    #     metrics.Histogram: AggregationTemporality.DELTA,
    # },
    # )
    # meter_provider = MeterProvider(resource=resource, metric_readers=[metric_reader])
    # metrics.set_meter_provider(meter_provider)

    _configure_structlog()


def _configure_structlog() -> None:
    log_level = getattr(logging, settings.log_level.upper(), logging.INFO)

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


# def get_meter(name: str = "apex") -> metrics.Meter:
#     return metrics.get_meter(name)


# Pre-defined APEX metrics
# class ApexMetrics:
#     """Singleton meter with APEX-specific instruments."""
# 
#     _instance: "ApexMetrics | None" = None
# 
#     def __init__(self) -> None:
#         meter = get_meter("apex")
#         self.agent_invocations = meter.create_counter(
#             "apex.agent.invocations",
#             description="Total agent invocations",
#             unit="1",
#         )
#         self.agent_latency = meter.create_histogram(
#             "apex.agent.latency_ms",
#             description="Agent turn latency in milliseconds",
#             unit="ms",
#         )
#         self.tokens_used = meter.create_counter(
#             "apex.tokens.used",
#             description="LLM tokens consumed",
#             unit="1",
#         )
#         self.guardrail_blocks = meter.create_counter(
#             "apex.guardrail.blocks",
#             description="Guardrail-blocked requests",
#             unit="1",
#         )
#         self.memory_writes = meter.create_counter(
#             "apex.memory.writes",
#             description="Memory write operations",
#             unit="1",
#         )
#         self.eval_score = meter.create_histogram(
#             "apex.eval.score",
#             description="Evaluation scores per agent",
#             unit="1",
#         )
# 
#     @classmethod
#     def get(cls) -> "ApexMetrics":
#         if cls._instance is None:
#             cls._instance = cls()
#         return cls._instance
# 