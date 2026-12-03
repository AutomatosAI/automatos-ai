"""
Automatos Prometheus Metrics — FastAPI Integration

Exposes a /metrics endpoint with standard HTTP metrics plus custom
Automatos application metrics for Prometheus scraping. It answers a scraper
that reaches the service directly; a request through a proxy gets 404.

Usage:
    from automatos_metrics import setup_metrics
    setup_metrics(app)  # FastAPI app

    # Then use custom metrics anywhere:
    from automatos_metrics import AGENT_HEARTBEATS, REQUEST_DURATION
    AGENT_HEARTBEATS.labels(agent_id="cto", status="success").inc()
"""

import time
from typing import Optional

from config import config
from core.monitoring.path_digests import redact_path

try:
    from prometheus_client import (
        Counter,
        Gauge,
        Histogram,
        Info,
        generate_latest,
        CONTENT_TYPE_LATEST,
        CollectorRegistry,
        REGISTRY,
    )
    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False

# PRD-142 W3-S5 / G7 — env reads routed through config.
SERVICE_NAME = config.METRICS_SERVICE_NAME
METRICS_PATH = "/metrics"

# ─────────────────────────────────────────────
# Standard HTTP Metrics
# ─────────────────────────────────────────────
if PROMETHEUS_AVAILABLE:
    REQUEST_COUNT = Counter(
        "automatos_http_requests_total",
        "Total HTTP requests",
        ["method", "endpoint", "status_code"],
    )

    REQUEST_DURATION = Histogram(
        "automatos_http_request_duration_seconds",
        "HTTP request latency in seconds",
        ["method", "endpoint"],
        buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
    )

    REQUESTS_IN_PROGRESS = Gauge(
        "automatos_http_requests_in_progress",
        "Number of HTTP requests currently being processed",
        ["method"],
    )

    # ─────────────────────────────────────────────
    # Agent Metrics
    # ─────────────────────────────────────────────
    AGENT_HEARTBEATS = Counter(
        "automatos_agent_heartbeat_total",
        "Total agent heartbeat checks",
        ["agent_id", "status"],
    )

    AGENT_HEARTBEAT_DURATION = Histogram(
        "automatos_agent_heartbeat_duration_seconds",
        "Agent heartbeat check latency",
        ["agent_id"],
    )

    ACTIVE_AGENTS = Gauge(
        "automatos_active_agents",
        "Number of currently active agents",
    )

    # ─────────────────────────────────────────────
    # Worker Metrics
    # ─────────────────────────────────────────────
    WORKER_ACTIVE_TASKS = Gauge(
        "automatos_worker_active_tasks",
        "Number of tasks currently being processed",
    )

    WORKER_TASK_DURATION = Histogram(
        "automatos_worker_task_duration_seconds",
        "Task execution duration",
        ["task_type"],
        buckets=[0.1, 0.5, 1.0, 5.0, 10.0, 30.0, 60.0, 120.0],
    )

    WORKER_QUEUE_DEPTH = Gauge(
        "automatos_worker_queue_depth",
        "Number of tasks waiting in queue",
    )

    WORKER_TASK_TOTAL = Counter(
        "automatos_worker_task_total",
        "Total tasks processed",
        ["task_type", "status"],
    )

    WORKER_ERRORS = Counter(
        "automatos_worker_errors_total",
        "Total worker errors",
        ["error_type"],
    )

    # ─────────────────────────────────────────────
    # Dependency Metrics (PRD-282 US-203)
    # ─────────────────────────────────────────────
    DEPENDENCY_UP = Gauge(
        "automatos_dependency_up",
        "Whether a dependency answered its last background health check (1 up, 0 down)",
        ["dependency"],
    )

    # LLM calls: the OpenTelemetry GenAI metrics over OTLP (PRD-256 O5,
    # core/observability/metrics.py), which replaced three Prometheus series here
    # that nothing ever recorded.

    # ─────────────────────────────────────────────
    # Service Info
    # ─────────────────────────────────────────────
    SERVICE_INFO = Info(
        "automatos_service",
        "Service build information",
    )


def set_dependency_up(dependency: str, up: Optional[bool]) -> None:
    """PRD-282 US-203: one series per dependency, 1 up and 0 down, from its last background
    check (core/health_dependencies.py). ``None`` (not configured, or not known yet) removes
    the series, so an alarm sees no value rather than a false 0."""
    if not PROMETHEUS_AVAILABLE:
        return
    if up is not None:
        DEPENDENCY_UP.labels(dependency=dependency).set(1 if up else 0)
        return
    try:
        DEPENDENCY_UP.remove(dependency)
    except KeyError:
        pass  # it had no series: nothing to remove


def _metrics_answer(request):
    """The Prometheus registry, for a request that reached the service directly.

    A request that came through a reverse proxy carries one of the proxy's headers
    (``core.security.client_ip.came_through_a_proxy``) and is answered 404, as a path
    the service does not serve.
    """
    from fastapi import HTTPException
    from starlette.responses import Response
    from starlette.status import HTTP_404_NOT_FOUND

    from core.security.client_ip import came_through_a_proxy

    if came_through_a_proxy(request.headers.items()):
        raise HTTPException(status_code=HTTP_404_NOT_FOUND)
    return Response(content=generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)


def setup_metrics(app, service_name: Optional[str] = None):
    """Add Prometheus /metrics endpoint and request instrumentation to FastAPI.

    Args:
        app: FastAPI application instance
        service_name: Override SERVICE_NAME env var
    """
    if not PROMETHEUS_AVAILABLE:
        import logging
        logging.getLogger(__name__).warning(
            "prometheus_client not installed — /metrics endpoint disabled. "
            "Install with: pip install prometheus-client"
        )
        return

    from starlette.requests import Request
    from starlette.middleware.base import BaseHTTPMiddleware

    svc = service_name or SERVICE_NAME

    # Set service info
    SERVICE_INFO.info({
        "service": svc,
        "environment": config.METRICS_ENVIRONMENT,
    })

    # Metrics endpoint: served to a scraper that reaches the service directly (_metrics_answer).
    @app.get(METRICS_PATH, include_in_schema=False)
    async def metrics_endpoint(request: Request):
        return _metrics_answer(request)

    # Request instrumentation middleware
    class PrometheusMiddleware(BaseHTTPMiddleware):
        async def dispatch(self, request: Request, call_next):
            method = request.method
            # Normalize path to avoid cardinality explosion
            path = _normalize_path(request.url.path)

            REQUESTS_IN_PROGRESS.labels(method=method).inc()
            start = time.perf_counter()

            try:
                response = await call_next(request)
                duration = time.perf_counter() - start

                REQUEST_COUNT.labels(
                    method=method,
                    endpoint=path,
                    status_code=response.status_code,
                ).inc()
                REQUEST_DURATION.labels(
                    method=method,
                    endpoint=path,
                ).observe(duration)

                return response
            except Exception:
                REQUEST_COUNT.labels(
                    method=method,
                    endpoint=path,
                    status_code=500,
                ).inc()
                raise
            finally:
                REQUESTS_IN_PROGRESS.labels(method=method).dec()

    app.add_middleware(PrometheusMiddleware)


def _normalize_path(path: str) -> str:
    """Replace dynamic path segments with placeholders to keep cardinality low.

    A SHA-256 segment goes first (PRD-264 FR-17): each file hash checked at the public
    provenance route would otherwise be its own label on the unauthenticated /metrics.
    So does a workspace webhook's key (#1642), the credential in its path.
    """
    import re
    path = redact_path(path)
    # Replace UUIDs
    path = re.sub(
        r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
        "{id}",
        path,
    )
    # Replace numeric IDs
    path = re.sub(r"/\d+(?=/|$)", "/{id}", path)
    return path
