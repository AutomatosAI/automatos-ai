"""#847 / PRD-256 O1 — OpenTelemetry traces over OTLP, default off.

Distributed traces next to what PRD-73 already gives (Prometheus metrics, logs
with correlation IDs, the Loki pipeline) and the PRD-185 tracer seam, not
instead of them. This first phase is the foundation:

* a tracer provider per process, started by the app's lifespan
  (:func:`with_tracing`) and flushed when it ends;
* a server span for every HTTP request (FastAPI instrumentation), except the
  health probes and the metrics scrape;
* the request's own IDs on that span (:func:`annotate_request`):
  ``X-Request-ID`` and the workspace stay what they are, and become searchable
  next to the trace;
* export over OTLP/HTTP to whatever collector the operator runs; the collector
  chooses the backend (Tempo, Jaeger, a vendor). No backend SDK lives here;
* a parent-based ratio sampler (``OTEL_TRACES_SAMPLER_RATIO``).

O2a adds the server span's children (:func:`instrument_libraries`): a client span
for every SQL statement, Redis command, outbound HTTP call and AWS call. The HTTP
client spans carry ``traceparent`` to whoever is called, the workspace worker
first (whose own server span is O2b).

The rules, from the issue:

* **Off by default.** With ``OTEL_ENABLED=false`` nothing from ``opentelemetry``
  is imported, and ``get_tracer()`` is the no-op seam.
* **Never fail the caller.** A tracing fault is logged; the request, or the
  boot, goes on without spans.
* **Private by default.** Spans carry IDs and HTTP metadata, never a request or
  response body, and never a query-string value (:func:`_scrub_url_attributes`):
  an OAuth ``code`` or a ``token`` in a URL must not reach the collector. An error
  leaves as its type only, never its message or stack trace (:func:`error_type_only`).
"""
from __future__ import annotations

import functools
import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Callable, Dict, FrozenSet, Optional, Tuple

from config import config
from core import editions
from core.monitoring.path_digests import redact_path

logger = logging.getLogger(__name__)

# Never traced: probes and the metrics scrape would drown every real request.
EXCLUDED_URLS = r"/health(/[a-z]+)?$,/metrics$"
# The ASGI layer's span per ``http.receive``/``http.send`` message: three or more per
# request that say nothing the server span doesn't.
EXCLUDED_ASGI_SPANS = ["receive", "send"]
# The OTLP/HTTP path for traces, appended to the collector's base address.
OTLP_TRACES_PATH = "/v1/traces"
# The IDs PRD-73 Phase 2 already carries, as span attributes.
ATTR_REQUEST_ID = "automatos.request_id"
ATTR_WORKSPACE_ID = "automatos.workspace_id"
# The server span's URL attributes, under the old and the stable HTTP conventions.
URL_ATTRIBUTES = ("http.url", "http.target", "url.full", "url.path", "url.query")
# W3C trace propagation headers sent ONLY to internal / explicitly allowlisted hosts (#1113).
TRACE_PROPAGATION_HEADERS = ("traceparent", "tracestate")
# Config attributes pointing at Automatos's own internal services (allowed to receive traceparent).
INTERNAL_SERVICE_URL_ATTRS = (
    "WORKER_INTERNAL_URL",
    "SANDBOX_LOCAL_RUNNER_URL",
    "SANDBOX_K8S_RUNNER_URL",
    "SOCIALS_RENDER_URL",
    "VOICE_TTS_URL",
    "TELEMETRY_PROXY_URL",
    "GIT_PROXY_BASE_URL",
    "DASHBOARD_TELEMETRY_AST_SIDECAR_URL",
)
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_GUARD_ATTR = "_automatos_trace_header_guard"
# What a query value becomes on a span: the key stays, the value never leaves.
REDACTED = "REDACTED"
# When OTEL_TRACES_SAMPLER_RATIO is not a number: keep every trace, and say so.
DEFAULT_SAMPLER_RATIO = 1.0
# All an exception event keeps on a span (#1107): its type, never its text, nor any
# attribute a caller passed to record_exception.
EXCEPTION_KEPT = ("exception.type", "exception.escaped")
# FastAPI 0.142+ traces requests itself, on by default whenever a global tracer provider
# exists (which start_tracing sets up): a server span with ``url.query`` in clear, a span
# each for dependencies, endpoint and serialization, and exception messages for a logger
# provider. Built with this, the app leaves all of it to instrument_app, whose spans
# redact query values (Principle 5) and keep only an error's type (#1107) (#1306).
FASTAPI_TELEMETRY = {"tracing": False, "metrics": False, "logs": False, "operation_spans": False,
                     "auto_configure": False}


class _State:
    """This process's provider, once :func:`start_tracing` has made one."""

    provider: Any = None


def tracing_enabled() -> bool:
    """True when the operator turned OpenTelemetry on (``OTEL_ENABLED``)."""
    return bool(getattr(config, "OTEL_ENABLED", False))


def otlp_headers(raw: Optional[str]) -> Dict[str, str]:
    """``OTEL_EXPORTER_OTLP_HEADERS`` (``key=value,key2=value2``, values URL-encoded,
    as the OpenTelemetry spec writes it) as a dict. A malformed pair is skipped."""
    from urllib.parse import unquote

    headers: Dict[str, str] = {}
    for pair in (raw or "").split(","):
        key, sep, value = pair.partition("=")
        if sep and key.strip() and value.strip():
            headers = {**headers, key.strip(): unquote(value.strip())}
    return headers


def sampler_ratio(raw: Any) -> float:
    """``OTEL_TRACES_SAMPLER_RATIO`` as a ratio in [0, 1]; a value that isn't a number
    is logged and keeps every trace, so a typo can never stop tracing or a boot."""
    try:
        ratio = float(str(raw).strip())
    except (TypeError, ValueError):
        logger.warning("[otel] OTEL_TRACES_SAMPLER_RATIO=%r is not a number; keeping every trace", raw)
        return DEFAULT_SAMPLER_RATIO
    return min(max(ratio, 0.0), 1.0)


def redact_query(url: str) -> str:
    """``url`` with every query value replaced by ``REDACTED``; keys, path and fragment kept."""
    head, sep, query = url.partition("?")
    if not sep:
        return url
    query, hash_sep, fragment = query.partition("#")
    pairs = [part.partition("=") for part in query.split("&") if part]
    scrubbed = "&".join(f"{key}={REDACTED}" if eq else key for key, eq, _ in pairs)
    return f"{head}?{scrubbed}{hash_sep}{fragment}"


def _scrubbed_url_value(name: str, value: str) -> str:
    """One URL attribute's value with no query value and no file hash in its path."""
    if name == "url.query":
        return redact_query("?" + value)[1:] if value else value
    return redact_path(redact_query(value))


def _scrub_url_attributes(span: Any, scope: Any = None) -> None:
    """The request hook of the server span and of every HTTP client span: no query value
    leaves on a URL attribute. The ASGI layer redacts only a few signature keys, not
    ``code`` or ``token``; the HTTP client redacts none (a ``?key=`` API key would go).
    Nor does a SHA-256 path segment: the public provenance route's path is the hash of a
    visitor's file (PRD-264 FR-17); the span name is the route template already."""
    attributes = getattr(span, "attributes", None) or {}
    for name in URL_ATTRIBUTES:
        value = attributes.get(name)
        if not isinstance(value, str):
            continue
        scrubbed = _scrubbed_url_value(name, value)
        if scrubbed != value:
            span.set_attribute(name, scrubbed)


async def _scrub_url_attributes_async(span: Any, request: Any = None) -> None:
    """The async HTTP client's request hook: the same scrub."""
    _scrub_url_attributes(span, request)


def _instrument_sqlalchemy(engine: Any) -> None:
    """A span per statement on this process's engine; the SQL text, never its bound values."""
    from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor

    if engine is None:
        from core.database.database import engine
    SQLAlchemyInstrumentor().instrument(engine=engine)


def _format_host_port(hostname: str, port: int) -> str:
    return f"[{hostname}]:{port}" if ":" in hostname else f"{hostname}:{port}"


def _parse_url_parts(raw: str) -> Optional[Tuple[str, Optional[int], bool]]:
    """Return ``(hostname, effective_port, has_explicit_port)`` or ``None`` if invalid."""
    from urllib.parse import urlsplit

    if any(ch in raw for ch in ("\\", "\r", "\n")):
        return None
    text = raw.strip()
    if not text or text.startswith("/"):
        return None
    if "://" not in text:
        if text.count(":") >= 2 and not text.startswith("["):
            text = f"http://[{text}]"
        else:
            text = f"http://{text}"
    try:
        parsed = urlsplit(text)
        hostname = (parsed.hostname or "").rstrip(".").lower()
        explicit_port = parsed.port
    except ValueError:
        return None
    if not hostname:
        return None
    default_port = {"http": 80, "https": 443}.get(parsed.scheme.lower())
    return hostname, explicit_port if explicit_port is not None else default_port, explicit_port is not None


def _normalize_host_entry(raw: str, keep_port_for_loopback_only: bool = False) -> Optional[str]:
    """Normalize an allowlist entry or service URL to ``hostname`` or ``host:port``."""
    parts = _parse_url_parts(raw)
    if parts is None:
        return None
    hostname, port, has_explicit_port = parts
    is_loopback = hostname in _LOOPBACK_HOSTS
    keep_port = port is not None and (
        (not keep_port_for_loopback_only or is_loopback) if has_explicit_port
        else (keep_port_for_loopback_only and is_loopback)
    )
    return _format_host_port(hostname, port) if keep_port else hostname


def propagated_hosts(extra_raw: str = "") -> FrozenSet[str]:
    """Normalized lowercase hostnames (and explicit ``host:port`` entries for loopback
    service URLs and ``OTEL_PROPAGATE_TO_HOSTS``) allowed to receive W3C
    ``traceparent``/``tracestate`` headers (#1113)."""
    hosts = set()
    for attr in INTERNAL_SERVICE_URL_ATTRS:
        entry = _normalize_host_entry(str(getattr(config, attr, "") or ""), keep_port_for_loopback_only=True)
        if entry:
            hosts.add(entry)
    for raw in (getattr(config, "OTEL_PROPAGATE_TO_HOSTS", ""), extra_raw):
        for part in str(raw or "").split(","):
            entry = _normalize_host_entry(part)
            if entry:
                hosts.add(entry)
    return frozenset(hosts)


def should_propagate_traceparent(url_or_host: str, allowed_hosts: FrozenSet[str]) -> bool:
    """True when ``url_or_host`` matches an entry in ``allowed_hosts`` by exact lowercase
    hostname or exact ``host:port`` (IPv6 bracket-safe, never prefix/suffix matching)."""
    if not allowed_hosts:
        return False
    parts = _parse_url_parts(str(url_or_host or ""))
    if parts is None:
        return False
    hostname, port, _ = parts
    if hostname in allowed_hosts:
        return True
    return port is not None and _format_host_port(hostname, port) in allowed_hosts


def _strip_trace_headers_if_untrusted(request: Any) -> None:
    """Strip ``traceparent`` and ``tracestate`` from an outbound request whose target
    host is not in :func:`propagated_hosts` (#1113)."""
    if not tracing_enabled():
        return
    url = getattr(request, "url", None)
    headers = getattr(request, "headers", None)
    if url is None or headers is None:
        return
    if should_propagate_traceparent(str(url), propagated_hosts()):
        return
    for name in TRACE_PROPAGATION_HEADERS:
        headers.pop(name, None)


def _install_trace_header_guard(module: Any) -> None:
    """Wrap ``HTTPTransport.handle_request`` and ``AsyncHTTPTransport.handle_async_request``
    *before* the OTel instrumentor wraps them, so it runs after ``_inject_propagation_headers``
    and strips trace headers for non-allowlisted hosts while keeping the CLIENT span (#1113)."""
    sync_orig = module.HTTPTransport.handle_request
    if not getattr(sync_orig, _GUARD_ATTR, False):
        @functools.wraps(sync_orig)
        def guarded_sync(self: Any, request: Any) -> Any:
            _strip_trace_headers_if_untrusted(request)
            return sync_orig(self, request)

        setattr(guarded_sync, _GUARD_ATTR, True)
        module.HTTPTransport.handle_request = guarded_sync

    async_orig = module.AsyncHTTPTransport.handle_async_request
    if not getattr(async_orig, _GUARD_ATTR, False):
        @functools.wraps(async_orig)
        async def guarded_async(self: Any, request: Any) -> Any:
            _strip_trace_headers_if_untrusted(request)
            return await async_orig(self, request)

        setattr(guarded_async, _GUARD_ATTR, True)
        module.AsyncHTTPTransport.handle_async_request = guarded_async


def _instrument_httpx(_: Any = None) -> None:
    """A span per outbound request, ``traceparent`` sent only to internal/allowlisted hosts,
    no query value on its URL (an API key in a query string must not reach the collector)."""
    import httpx
    from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor

    _install_trace_header_guard(httpx)
    HTTPXClientInstrumentor().instrument(request_hook=_scrub_url_attributes,
                                         async_request_hook=_scrub_url_attributes_async)


def _instrument_httpx2(_: Any = None) -> None:
    """The same for httpx's fork, httpx2: openai 3.x sends through it, so every
    OpenAI-compatible model call (OpenAI, OpenRouter, NVIDIA, DeepSeek, Grok) gets its
    HTTP span under the GenAI one, scrubbed the same way (#1112), without sending
    ``traceparent`` to external providers (#1113)."""
    import httpx2
    from opentelemetry.instrumentation.httpx import HTTPX2ClientInstrumentor

    _install_trace_header_guard(httpx2)
    HTTPX2ClientInstrumentor().instrument(request_hook=_scrub_url_attributes,
                                          async_request_hook=_scrub_url_attributes_async)


def _instrument_redis(_: Any = None) -> None:
    """A span per command, recorded as ``SET ? ?``: never a key or a value."""
    from opentelemetry.instrumentation.redis import RedisInstrumentor

    RedisInstrumentor().instrument()


def _instrument_botocore(_: Any = None) -> None:
    """A span per AWS call (S3, S3 Vectors, Bedrock): service and operation, no payload."""
    from opentelemetry.instrumentation.botocore import BotocoreInstrumentor

    BotocoreInstrumentor().instrument()


def _instrument_work_items(_: Any = None) -> None:
    """New tickets and Missions stamped with the request that asked for them (O4)."""
    from core.observability.work_links import register_work_links

    register_work_links()


_LIBRARIES = (("sqlalchemy", _instrument_sqlalchemy), ("httpx", _instrument_httpx), ("httpx2", _instrument_httpx2),
              ("redis", _instrument_redis), ("botocore", _instrument_botocore),
              ("work items", _instrument_work_items))


def instrument_libraries(engine: Any = None) -> None:
    """Client spans under each request: SQL, Redis, outbound HTTP, AWS. Once per process,
    at import; ``engine`` defaults to the app's own. One library failing never stops
    the others, or the app."""
    if not tracing_enabled():
        return
    for name, instrument in _LIBRARIES:
        try:
            instrument(engine)
        except Exception:
            logger.exception("[otel] %s not instrumented; its calls carry no spans", name)


def _otlp_exporter() -> Any:
    """The OTLP/HTTP span exporter pointed at the configured collector."""
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    base = str(config.OTEL_EXPORTER_OTLP_ENDPOINT).rstrip("/")
    return OTLPSpanExporter(endpoint=base + OTLP_TRACES_PATH,
                            headers=otlp_headers(config.OTEL_EXPORTER_OTLP_HEADERS))


def request_rooted_sampler(ratio: Any) -> Any:
    """The sampler for a new trace: kept by ratio, unless it would start at a library
    call. A SQL statement, Redis command, HTTP or AWS call with no parent is a
    background loop's (schedulers, the dispatcher, heartbeats poll all the time), and
    as a trace of its own it is noise: one root trace per query, tens of thousands
    an hour. Those are dropped; inside a request they are kept, as the request's
    children (parent-based). Background work gets its own spans in O4."""
    from opentelemetry.sdk.trace.sampling import Decision, ParentBased, Sampler, SamplingResult, TraceIdRatioBased
    from opentelemetry.trace import SpanKind

    class RequestRooted(Sampler):
        def __init__(self, keep: float) -> None:
            self._ratio = TraceIdRatioBased(keep)

        def should_sample(self, parent_context, trace_id, name, kind=None, attributes=None, links=None,
                          trace_state=None):
            if kind == SpanKind.CLIENT:
                return SamplingResult(Decision.DROP)
            return self._ratio.should_sample(parent_context, trace_id, name, kind, attributes, links, trace_state)

        def get_description(self) -> str:
            return f"RequestRooted({self._ratio.get_description()})"

    return ParentBased(RequestRooted(sampler_ratio(ratio)))


def resource() -> Any:
    """This service's resource, on its traces and its metrics (O5)."""
    from opentelemetry.sdk.resources import Resource

    return Resource.create({
        "service.name": config.OTEL_SERVICE_NAME,
        "deployment.environment.name": str(getattr(config, "ENVIRONMENT", "") or "unknown"),
        "automatos.edition": editions.current_name(),
    })


def _failed_type(events: Any, attributes: Any, description: str) -> str:
    """What an ERROR status may say: the recorded exception's type, or the description
    when it is the span's own ``error.type`` (as our GenAI spans set "agent_error");
    else nothing. A word that merely looks like a type ("report_q3.xlsx") is not one."""
    for event in events:
        if event.name == "exception" and (event.attributes or {}).get("exception.type"):
            return str(event.attributes["exception.type"])
    error_type = (attributes or {}).get("error.type")
    return description if error_type and description == str(error_type) else ""


@functools.cache
def _rewritten_span_type() -> Any:
    """A ``ReadableSpan`` that still reports what the SDK dropped from the original (its
    span limits): a span built from plain values would claim nothing was dropped."""
    from opentelemetry.sdk.trace import ReadableSpan

    class RewrittenSpan(ReadableSpan):
        def __init__(self, original: Any, **fields: Any) -> None:
            super().__init__(**fields)
            self._original = original

        @property
        def dropped_attributes(self) -> int:
            return self._original.dropped_attributes

        @property
        def dropped_events(self) -> int:
            return self._original.dropped_events

        @property
        def dropped_links(self) -> int:
            return self._original.dropped_links

    return RewrittenSpan


def _type_only_event(event: Any) -> Any:
    """An ``exception`` event with only its type (``EXCEPTION_KEPT``); any other event as is."""
    from opentelemetry.sdk.trace import Event

    if event.name != "exception":
        return event
    kept = {key: value for key, value in (event.attributes or {}).items() if key in EXCEPTION_KEPT}
    return Event(event.name, kept, event.timestamp)


def _template_url_full(url_full: str, route: str) -> str:
    """Replace path, query, and any userinfo in ``url_full`` with ``route``."""
    from urllib.parse import urlsplit

    try:
        parsed = urlsplit(url_full)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        return route
    if parsed.scheme and hostname:
        authority = _format_host_port(hostname, port) if port is not None else (
            f"[{hostname}]" if ":" in hostname else hostname
        )
        return f"{parsed.scheme}://{authority}{route}"
    return route


def _templated_server_attributes(span: Any) -> Any:
    """For matched ``SERVER`` spans, rewrite ``http.target``, ``url.path``, ``http.url``,
    and ``url.full`` to ``http.route`` so customer filenames never leave the process (#1167).
    Unmatched spans stay protected by :func:`redact_path` in the request hook."""
    from opentelemetry.trace import SpanKind

    attributes = span.attributes
    if span.kind != SpanKind.SERVER or not attributes:
        return attributes
    route = attributes.get("http.route")
    if not isinstance(route, str) or not route:
        return attributes
    updates: Dict[str, Any] = {}
    for key in ("http.target", "url.path"):
        if isinstance(attributes.get(key), str) and attributes[key] != route:
            updates[key] = route
    for key in ("http.url", "url.full"):
        value = attributes.get(key)
        if isinstance(value, str):
            templated = _template_url_full(value, route)
            if templated != value:
                updates[key] = templated
    return {**attributes, **updates} if updates else attributes


def error_type_only(span: Any) -> Any:
    """``span`` as exported: an error keeps its type, never its text (#1107), and matched
    ``SERVER`` spans replace raw paths with ``http.route`` (#1167).

    The FastAPI and httpx instrumentations record an unhandled exception's message and
    stack trace on the span and put the message in its status; SQLAlchemy puts the
    driver's error in the status (Postgres's ``DETAIL`` carries row values), botocore
    the AWS error (bucket and key names). Any of that can be a URL with a token, a
    customer's data or a file name, so no span carries it (Principle 5): exception
    events keep ``exception.type``, and an ERROR status names only the type. The whole
    exception is in the logs, which carry the same ``trace_id`` (O5)."""
    from opentelemetry.trace import Status

    events = tuple(_type_only_event(event) for event in span.events)
    attributes = _templated_server_attributes(span)
    status = span.status
    if status.description:
        status = Status(status.status_code, _failed_type(events, attributes, status.description) or None)
    return _rewritten_span_type()(span, name=span.name, context=span.context, parent=span.parent, resource=span.resource,
                                  attributes=attributes, events=events, links=span.links, kind=span.kind,
                                  status=status, start_time=span.start_time, end_time=span.end_time,
                                  instrumentation_scope=span.instrumentation_scope)


def type_only_exporter(exporter: Any) -> Any:
    """``exporter`` behind :func:`error_type_only`. A span it can't rewrite is dropped,
    never sent as it was: this fails closed."""
    from opentelemetry.sdk.trace.export import SpanExporter

    def rewritten(spans: Any) -> list:
        kept = []
        for span in spans:
            try:
                kept.append(error_type_only(span))
            except Exception:  # noqa: BLE001 — logged; the span is dropped, never exported unredacted
                logger.warning("[otel] a span could not be rewritten and was dropped", exc_info=True)
        return kept

    class TypeOnly(SpanExporter):
        def export(self, spans: Any) -> Any:
            return exporter.export(rewritten(spans))

        def shutdown(self) -> None:
            exporter.shutdown()

        def force_flush(self, timeout_millis: int = 30000) -> bool:
            return exporter.force_flush(timeout_millis)

    return TypeOnly()


def build_provider(exporter: Any, ratio: float) -> Any:
    """A tracer provider: this service's resource, the request-rooted ratio sampler,
    and batched export through ``exporter``, which never sees an error's text
    (:func:`type_only_exporter`). Nothing global is touched."""
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=resource(), sampler=request_rooted_sampler(ratio))
    provider.add_span_processor(BatchSpanProcessor(type_only_exporter(exporter)))
    return provider


def start_tracing(exporter: Any = None) -> bool:
    """Install this process's provider as the global one, once; True when it is in place.
    A later lifespan in the same process reuses it: the SDK refuses a second global
    provider, so replacing it would leave the app bound to a stopped one.
    ``exporter`` replaces the OTLP exporter (tests pass an in-memory one)."""
    if not tracing_enabled() or _State.provider is not None:
        return _State.provider is not None
    try:
        from opentelemetry import trace

        provider = build_provider(exporter or _otlp_exporter(), config.OTEL_TRACES_SAMPLER_RATIO)
        trace.set_tracer_provider(provider)
        if trace.get_tracer_provider() is not provider:
            logger.error("[otel] another tracer provider is already installed; serving without these traces")
            provider.shutdown()
            return False
    except Exception:
        logger.exception("[otel] tracing not started; serving without traces")
        return False
    _State.provider = provider
    logger.info("[otel] tracing to %s (service %s, sampler ratio %s)", config.OTEL_EXPORTER_OTLP_ENDPOINT,
                config.OTEL_SERVICE_NAME, config.OTEL_TRACES_SAMPLER_RATIO)
    return True


def flush_tracing() -> None:
    """Send what is batched when the lifespan ends. The provider stays installed for a
    later lifespan in this process; the SDK shuts it down itself when the process exits."""
    if _State.provider is None:
        return
    try:
        _State.provider.force_flush()
    except Exception:
        logger.exception("[otel] batched spans not flushed")


def with_tracing(lifespan: Callable[[Any], Any]) -> Callable[[Any], Any]:
    """The app's lifespan with this process's tracer and meter providers (O5) started
    around it. Unchanged when tracing is off, so nothing is imported then."""
    if not tracing_enabled():
        return lifespan
    from core.observability.metrics import flush_metrics, start_metrics

    @asynccontextmanager
    async def traced(app: Any) -> AsyncIterator[None]:
        start_tracing()
        start_metrics()
        try:
            async with lifespan(app):
                yield
        finally:
            flush_tracing()
            flush_metrics()

    return traced


def instrument_app(app: Any, tracer_provider: Any = None) -> None:
    """Server spans for every request but the probes. Call once, right after the
    app is created: the instrumentation wraps the middleware stack Starlette
    builds on the first call, which is the lifespan's."""
    if not tracing_enabled():
        return
    try:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        FastAPIInstrumentor.instrument_app(app, tracer_provider=tracer_provider, excluded_urls=EXCLUDED_URLS,
                                           exclude_spans=EXCLUDED_ASGI_SPANS,
                                           server_request_hook=_scrub_url_attributes)
    except Exception:
        logger.exception("[otel] FastAPI instrumentation failed; serving without server spans")


def annotate_request(request_id: str, workspace_id: str = "") -> None:
    """Put the request's own IDs on its server span, so a trace and the
    ``X-Request-ID`` in the logs and Loki find each other."""
    if not tracing_enabled():
        return
    try:
        from opentelemetry import trace

        span = trace.get_current_span()
        if not span.is_recording():
            return
        if request_id:
            span.set_attribute(ATTR_REQUEST_ID, request_id)
        if workspace_id:
            span.set_attribute(ATTR_WORKSPACE_ID, workspace_id)
    except Exception:
        logger.exception("[otel] request IDs not set on the span")


__all__ = [
    "ATTR_REQUEST_ID", "ATTR_WORKSPACE_ID", "EXCLUDED_URLS", "FASTAPI_TELEMETRY", "INTERNAL_SERVICE_URL_ATTRS",
    "REDACTED", "TRACE_PROPAGATION_HEADERS",
    "annotate_request", "build_provider",
    "error_type_only", "flush_tracing", "instrument_app", "instrument_libraries", "otlp_headers", "propagated_hosts",
    "redact_query", "request_rooted_sampler", "sampler_ratio", "should_propagate_traceparent", "start_tracing",
    "tracing_enabled", "type_only_exporter", "with_tracing",
]


def current_trace_ids() -> Tuple[str, str]:
    """The current span's trace and span IDs as hex, for the log lines (O5), so a log
    line and its trace find each other. Empty when tracing is off, no span is current,
    or the trace isn't sampled (it would never reach the collector)."""
    if not tracing_enabled():
        return "", ""
    from opentelemetry import trace

    context = trace.get_current_span().get_span_context()
    if not (context.is_valid and context.trace_flags.sampled):
        return "", ""
    return format(context.trace_id, "032x"), format(context.span_id, "016x")
