"""PRD-256 O1 (#847): OpenTelemetry traces over OTLP, default off.

Off: our code imports nothing from ``opentelemetry`` (FastAPI 0.142+ imports the
API itself), and the app's lifespan is the one it was. On: a server span per request (not the probes) carrying the
request's own IDs, sampled by ratio, exported in batches, and a tracing fault
never fails a request or the boot. Spans go to an in-memory exporter here.
"""
from __future__ import annotations

import ast
import os
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

_ORCH = Path(__file__).resolve().parents[1]
if str(_ORCH) not in sys.path:
    sys.path.insert(0, str(_ORCH))

from core.observability import otel  # noqa: E402
from tests.helpers_otel import fresh_global_providers  # noqa: E402

WS = "00000000-0000-0000-0000-0000000000c1"


# ── off ──────────────────────────────────────────────────────────────────────

# FastAPI 0.142+ requires opentelemetry-api and imports its API modules itself, at
# ``import fastapi`` (fastapi/applications.py, routing.py and background.py import
# fastapi.telemetry._api / ._asgi, which import opentelemetry.context, .trace, .metrics,
# ._logs and .propagate). That chain is third-party, so it is the measured baseline,
# not a hard-coded list: it must be the API alone (no SDK, exporter or instrumentation).
# Our off path must then load no further opentelemetry module, and no import statement
# outside FastAPI and opentelemetry itself may name one, even one already loaded.
_OFF_PATH_SCRIPT = """
import builtins, sys
import fastapi
from fastapi import FastAPI

def otel_modules():
    return {m for m in sys.modules if m.split('.')[0] == 'opentelemetry'}

baseline = otel_modules()
heavy = sorted(m for m in baseline if m.startswith(
    ('opentelemetry.sdk', 'opentelemetry.exporter', 'opentelemetry.instrumentation')))
assert not heavy, ('import fastapi loaded more than the OpenTelemetry API', heavy)

asked = []
real_import = builtins.__import__

def watch(name, globals=None, locals=None, fromlist=(), level=0):
    caller = (globals or {}).get('__name__') or ''
    if name.split('.')[0] == 'opentelemetry' and caller.split('.')[0] not in ('fastapi', 'opentelemetry'):
        asked.append((caller, name))
    return real_import(name, globals, locals, fromlist, level)

builtins.__import__ = watch
# The control: an import of a module FastAPI already loaded, from code that is not
# FastAPI's, is caught. Without it a broken watcher would pass every run.
exec('import opentelemetry.trace', {'__name__': 'control'})
assert asked == [('control', 'opentelemetry.trace')], asked
asked.clear()
from core.observability import otel
app = FastAPI(lifespan=otel.with_tracing(None))
otel.instrument_app(app)
assert otel.start_tracing() is False
otel.annotate_request('req-1', 'ws-1')
otel.flush_tracing()
builtins.__import__ = real_import

assert not asked, ('our off path imported OpenTelemetry', asked)
added = sorted(otel_modules() - baseline)
assert not added, ('the off path loaded OpenTelemetry modules', added)
"""


def test_off_imports_nothing_from_opentelemetry():
    """The whole off path, in a fresh interpreter: our code imports nothing from
    ``opentelemetry``, and nothing beyond the API that FastAPI itself imports loads."""
    env = {k: v for k, v in os.environ.items() if k != "OTEL_ENABLED"}
    done = subprocess.run([sys.executable, "-c", _OFF_PATH_SCRIPT], cwd=_ORCH, env=env, capture_output=True,
                          text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]


def test_off_with_redis_loaded_starts_no_tracing_at_all():
    """redis-py 8 imports OpenTelemetry's *metrics* SDK on its own when the package is
    installed (``redis/observability/providers.py``, an optional import). It sets no
    provider and starts nothing. Off must still mean: no trace SDK, no exporter, no
    instrumentation, no provider, no export thread."""
    script = (
        "import sys, threading\n"
        "import redis\n"
        "from fastapi import FastAPI\n"
        "from core.observability import otel\n"
        "app = FastAPI(lifespan=otel.with_tracing(None))\n"
        "otel.instrument_app(app)\n"
        "otel.start_tracing()\n"
        "otel.annotate_request('req-1', 'ws-1')\n"
        "bad = [m for m in sys.modules if m.startswith(('opentelemetry.sdk.trace', 'opentelemetry.exporter',\n"
        "       'opentelemetry.instrumentation'))]\n"
        "assert not bad, bad\n"
        "from opentelemetry import trace\n"
        "assert type(trace.get_tracer_provider()).__name__ == 'ProxyTracerProvider'\n"
        "assert [t.name for t in threading.enumerate()] == ['MainThread']\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "OTEL_ENABLED"}
    done = subprocess.run([sys.executable, "-c", script], cwd=_ORCH, env=env, capture_output=True, text=True,
                          timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]


def test_off_leaves_the_lifespan_as_it_was(monkeypatch):
    monkeypatch.setattr(otel.config, "OTEL_ENABLED", False, raising=False)

    async def lifespan(app):
        yield

    assert otel.with_tracing(lifespan) is lifespan


def _called_names(tree: ast.AST) -> set:
    return {node.func.id for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}


def _parsed(relative: str) -> ast.Module:
    return ast.parse((_ORCH / relative).read_text(encoding="utf-8"))


def test_main_wires_the_lifespan_and_the_instrumentation():
    """main.py: the provider around the lifespan, the server spans on the app, the IDs per request.

    PRD-282 US-301 moved the IDs per request into ``RequestContextMiddleware``, which main.py
    registers: the span's ``annotate_request`` call is in that middleware's ``__call__``."""
    main = _parsed("main.py")
    assert {"with_tracing", "instrument_app"} <= _called_names(main)
    registered = [node for node in ast.walk(main) if isinstance(node, ast.Call)
                  and isinstance(node.func, ast.Attribute) and node.func.attr == "add_middleware"
                  and [getattr(arg, "id", None) for arg in node.args] == ["RequestContextMiddleware"]]
    assert len(registered) == 1, "main.py registers RequestContextMiddleware once"
    (middleware,) = [node for node in _parsed("core/monitoring/request_context.py").body
                     if isinstance(node, ast.ClassDef) and node.name == "RequestContextMiddleware"]
    (call,) = [node for node in middleware.body if isinstance(node, ast.AsyncFunctionDef) and node.name == "__call__"]
    assert "annotate_request" in _called_names(call)


# ── settings ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("raw,expected", [
    ("0.25", 0.25), (" 1 ", 1.0), ("0", 0.0), ("5", 1.0), ("-1", 0.0), ("abc", 1.0), ("", 1.0), (None, 1.0),
])
def test_the_sampler_ratio_is_parsed_when_tracing_starts_and_never_raises(raw, expected):
    assert otel.sampler_ratio(raw) == expected


def test_a_bad_sampler_ratio_never_stops_the_config_import():
    env = {**{k: v for k, v in os.environ.items() if k != "OTEL_ENABLED"}, "OTEL_TRACES_SAMPLER_RATIO": "ten percent"}
    done = subprocess.run([sys.executable, "-c", "from config import config; print(config.OTEL_TRACES_SAMPLER_RATIO)"],
                          cwd=_ORCH, env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0 and done.stdout.strip().endswith("ten percent"), done.stderr[-2000:]


@pytest.mark.parametrize("url,expected", [
    ("http://h/x?code=abc&token=t%20u&page=2", "http://h/x?code=REDACTED&token=REDACTED&page=REDACTED"),
    ("/x?flag&code=abc#frag", "/x?flag&code=REDACTED#frag"),
    ("/x", "/x"),
    ("/x?", "/x?"),
])
def test_query_values_never_leave_on_a_url(url, expected):
    assert otel.redact_query(url) == expected


def test_otlp_headers_follow_the_spec_format():
    assert otel.otlp_headers("Authorization=Basic%20abc%3D,x-tenant = acme") == {
        "Authorization": "Basic abc=", "x-tenant": "acme"}
    assert otel.otlp_headers("") == {} and otel.otlp_headers(None) == {}
    assert otel.otlp_headers("novalue,=x,k=") == {}


# ── on ───────────────────────────────────────────────────────────────────────

@pytest.fixture
def traced(monkeypatch):
    """Tracing on, an in-memory exporter, and an app shaped like main.py's request-ID middleware."""
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    monkeypatch.setattr(otel.config, "OTEL_ENABLED", True, raising=False)
    monkeypatch.setattr(otel.config, "OTEL_SERVICE_NAME", "automatos-api-test", raising=False)

    def make(ratio=1.0, exporter=None):
        exporter = exporter or InMemorySpanExporter()
        provider = otel.build_provider(exporter, ratio)
        app = FastAPI()

        @app.middleware("http")
        async def ids(request: Request, call_next):
            otel.annotate_request(request.headers.get("X-Request-ID", ""), request.headers.get("X-Workspace-ID", ""))
            return await call_next(request)

        @app.get("/api/things/{thing_id}")
        def thing(thing_id: int):
            return {"id": thing_id}

        @app.get("/health")
        def health():
            return {"status": "healthy"}

        @app.get("/health/ready")
        def ready():
            return {"status": "ready"}

        otel.instrument_app(app, tracer_provider=provider)
        return TestClient(app), provider, exporter

    return make


def _server_spans(provider, exporter):
    from opentelemetry.trace import SpanKind

    provider.force_flush()
    return [s for s in exporter.get_finished_spans() if s.kind == SpanKind.SERVER]


def test_a_request_is_a_server_span_carrying_its_ids(traced):
    client, provider, exporter = traced()
    r = client.get("/api/things/7", headers={"X-Request-ID": "req-abc", "X-Workspace-ID": WS})
    assert r.status_code == 200
    spans = _server_spans(provider, exporter)
    assert [s.name for s in spans] == ["GET /api/things/{thing_id}"]
    assert len(exporter.get_finished_spans()) == 1   # no span per ASGI send/receive message
    attrs = spans[0].attributes
    assert attrs[otel.ATTR_REQUEST_ID] == "req-abc" and attrs[otel.ATTR_WORKSPACE_ID] == WS
    assert attrs["http.route"] == "/api/things/{thing_id}"
    assert spans[0].resource.attributes["service.name"] == "automatos-api-test"


def test_a_query_value_never_reaches_the_collector(traced):
    """An OAuth ``code`` or a ``token`` in a URL stays out of every exported attribute (review on #1040).
    #1167: matched server spans template ``http.url`` to ``http.route`` (no raw ID or query)."""
    client, provider, exporter = traced()
    assert client.get("/api/things/7?code=SECRET1&token=SECRET2&page=2").status_code == 200
    spans = _server_spans(provider, exporter)
    values = [str(v) for s in spans for v in s.attributes.values()]
    assert spans and not [v for v in values if "SECRET" in v]
    assert spans[0].attributes["http.url"].endswith("/api/things/{thing_id}")


def test_a_file_hash_in_the_path_never_reaches_the_collector(traced):
    """PRD-264 FR-17: the public provenance route's path is the SHA-256 of a visitor's
    file. A 64-hex path segment leaves on no span attribute and in no span name.
    #1167: a 422 on a matched route templates ``http.url`` to ``http.route``."""
    client, provider, exporter = traced()
    digest = "ab" * 32
    client.get(f"/api/things/{digest}?code=SECRET1")   # 422 (not an int), still a matched server span
    spans = _server_spans(provider, exporter)
    values = [str(v) for s in spans for v in s.attributes.values()] + [s.name for s in spans]
    assert spans and not [v for v in values if digest in v or "SECRET" in v]
    assert spans[0].attributes["http.url"].endswith("/api/things/{thing_id}")


def test_an_unmatched_route_still_redacts_hash_and_query(traced):
    """Unmatched (404) server spans have no ``http.route``, so ``redact_path`` and
    ``redact_query`` remain the line of defense on ``http.url``."""
    client, provider, exporter = traced()
    digest = "cd" * 32
    assert client.get(f"/api/does-not-exist/{digest}?code=SECRET1").status_code == 404
    spans = _server_spans(provider, exporter)
    values = [str(v) for s in spans for v in s.attributes.values()] + [s.name for s in spans]
    assert spans and not [v for v in values if digest in v or "SECRET" in v]
    assert spans[0].attributes["http.url"].endswith("/api/does-not-exist/{sha256}?code=REDACTED")


def test_the_probes_are_never_traced(traced):
    client, provider, exporter = traced()
    assert client.get("/health").status_code == 200 and client.get("/health/ready").status_code == 200
    assert _server_spans(provider, exporter) == []


def test_a_zero_ratio_keeps_no_new_trace(traced):
    client, provider, exporter = traced(ratio=0.0)
    assert client.get("/api/things/1").status_code == 200
    assert _server_spans(provider, exporter) == []


def test_a_sampled_caller_is_followed_whatever_the_ratio(traced):
    client, provider, exporter = traced(ratio=0.0)
    parent = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
    assert client.get("/api/things/1", headers={"traceparent": parent}).status_code == 200
    spans = _server_spans(provider, exporter)
    assert len(spans) == 1 and format(spans[0].context.trace_id, "032x") == "0af7651916cd43dd8448eb211c80319c"


def test_an_exporter_that_fails_never_fails_the_request(traced):
    from opentelemetry.sdk.trace.export import SpanExporter

    class Broken(SpanExporter):
        def export(self, spans):
            raise ConnectionError("collector down")

        def shutdown(self):
            return None

    client, provider, _ = traced(exporter=Broken())
    assert client.get("/api/things/3").status_code == 200
    provider.force_flush()   # the batch processor logs the failure; nothing reaches the caller


# ── the process's provider ───────────────────────────────────────────────────

@pytest.fixture
def fresh_global_provider():
    """The SDK allows one global tracer and meter provider per process (the lifespan
    installs both, O5); give each test its own."""
    from core.observability import metrics

    with fresh_global_providers():
        otel._State.provider = metrics._State.provider = None
        yield
        for provider in (otel._State.provider, metrics._State.provider):
            if provider is not None:
                provider.shutdown()
        otel._State.provider = metrics._State.provider = None


def _lifespan_app(monkeypatch, exporter, seen):
    monkeypatch.setattr(otel.config, "OTEL_ENABLED", True, raising=False)
    monkeypatch.setattr(otel, "_otlp_exporter", lambda: exporter)
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader

    from core.observability import metrics

    monkeypatch.setattr(metrics, "_otlp_reader", InMemoryMetricReader)

    @asynccontextmanager
    async def lifespan(app):
        seen.append(otel._State.provider)
        yield

    return FastAPI(lifespan=otel.with_tracing(lifespan))


def test_the_lifespan_starts_the_provider_and_flushes_it_at_the_end(monkeypatch, fresh_global_provider):
    from opentelemetry import trace
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter, seen = InMemorySpanExporter(), []
    with TestClient(_lifespan_app(monkeypatch, exporter, seen)):
        assert seen[0] is not None and trace.get_tracer_provider() is seen[0]
        with trace.get_tracer("t").start_as_current_span("work"):
            pass
    assert [s.name for s in exporter.get_finished_spans()] == ["work"]   # flushed when the lifespan ended


def test_a_second_lifespan_in_the_process_keeps_tracing(monkeypatch, fresh_global_provider):
    """The SDK refuses a second global provider: a later lifespan reuses the first,
    never a stopped one (review on #1040)."""
    from opentelemetry import trace
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter, seen = InMemorySpanExporter(), []
    app = _lifespan_app(monkeypatch, exporter, seen)
    for name in ("first", "second"):
        with TestClient(app):
            with trace.get_tracer("t").start_as_current_span(name):
                pass
    assert seen[0] is seen[1] and trace.get_tracer_provider() is seen[0]
    assert [s.name for s in exporter.get_finished_spans()] == ["first", "second"]


def test_a_provider_installed_by_someone_else_is_reported_not_assumed(monkeypatch, fresh_global_provider):
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    monkeypatch.setattr(otel.config, "OTEL_ENABLED", True, raising=False)
    theirs = TracerProvider()
    trace.set_tracer_provider(theirs)
    assert otel.start_tracing(exporter=InMemorySpanExporter()) is False
    assert otel._State.provider is None and trace.get_tracer_provider() is theirs


def test_a_provider_that_cannot_start_never_stops_the_boot(monkeypatch, fresh_global_provider):
    monkeypatch.setattr(otel.config, "OTEL_ENABLED", True, raising=False)

    def broken():
        raise ValueError("bad endpoint")

    monkeypatch.setattr(otel, "_otlp_exporter", broken)
    assert otel.start_tracing() is False and otel._State.provider is None


def test_the_otlp_exporter_targets_the_collectors_traces_path(monkeypatch):
    from opentelemetry.exporter.otlp.proto.http import trace_exporter

    seen = {}
    monkeypatch.setattr(trace_exporter, "OTLPSpanExporter", lambda **kwargs: seen.update(kwargs) or "exporter")
    monkeypatch.setattr(otel.config, "OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector:4318/", raising=False)
    monkeypatch.setattr(otel.config, "OTEL_EXPORTER_OTLP_HEADERS", "Authorization=Bearer%20t", raising=False)
    assert otel._otlp_exporter() == "exporter"
    assert seen == {"endpoint": "http://collector:4318/v1/traces", "headers": {"Authorization": "Bearer t"}}
