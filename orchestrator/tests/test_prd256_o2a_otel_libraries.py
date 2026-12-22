"""PRD-256 O2a (#847): the server span's children — SQL, Redis, outbound HTTP, AWS.

On: one client span per SQL statement, Redis command, HTTP request and AWS call,
under the request that made it; ``traceparent`` goes out only to allowlisted
internal hosts (#1113; the workspace worker continues the trace in O2b); no query
value, Redis argument or SQL bound value reaches the collector. Off: nothing is
instrumented. Spans go to an in-memory exporter; each test undoes the instrumentation.
"""
from __future__ import annotations

import ast
import asyncio
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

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

SECRET = "SECRET-VALUE-7"


# ── off ──────────────────────────────────────────────────────────────────────

def test_off_instruments_no_library_and_imports_no_instrumentation():
    script = (
        "import sys\n"
        "from core.observability import otel\n"
        "otel.instrument_libraries(engine=object())\n"
        "bad = [m for m in sys.modules if m.startswith(('opentelemetry.instrumentation', 'opentelemetry.sdk.trace'))]\n"
        "assert not bad, bad\n"
        "import httpx, httpx2\n"
        "assert not hasattr(httpx.HTTPTransport.handle_request, '__wrapped__')\n"
        "assert not hasattr(httpx2.HTTPTransport.handle_request, '__wrapped__')\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "OTEL_ENABLED"}
    done = subprocess.run([sys.executable, "-c", script], cwd=_ORCH, env=env, capture_output=True, text=True,
                          timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]


def test_main_instruments_the_libraries_and_lets_a_browser_send_traceparent():
    tree = ast.parse((_ORCH / "main.py").read_text(encoding="utf-8"))
    calls = {node.func.id for node in ast.walk(tree)
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
    assert "instrument_libraries" in calls
    source = (_ORCH / "main.py").read_text(encoding="utf-8")
    assert '"traceparent", "tracestate"' in source


# ── on ───────────────────────────────────────────────────────────────────────

@pytest.fixture
def spans(monkeypatch):
    """Tracing on with a fresh global provider and an in-memory exporter; the libraries
    instrumented against a throwaway SQLite engine, and uninstrumented afterwards."""
    import sqlalchemy
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    monkeypatch.setattr(otel.config, "OTEL_ENABLED", True, raising=False)
    with fresh_global_providers():
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        trace.set_tracer_provider(provider)
        engine = sqlalchemy.create_engine("sqlite://")
        otel.instrument_libraries(engine=engine)
        yield exporter, engine
        _uninstrument_all()
        provider.shutdown()


def _uninstrument_all():
    from opentelemetry.instrumentation.botocore import BotocoreInstrumentor
    from opentelemetry.instrumentation.httpx import HTTPX2ClientInstrumentor, HTTPXClientInstrumentor
    from opentelemetry.instrumentation.redis import RedisInstrumentor
    from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor

    for instrumentor in (SQLAlchemyInstrumentor(), HTTPXClientInstrumentor(), HTTPX2ClientInstrumentor(),
                         RedisInstrumentor(), BotocoreInstrumentor()):
        instrumentor.uninstrument()


@pytest.fixture
def http_server():
    """A real local HTTP server (the instrumentation wraps the real transport) that
    records the ``traceparent`` it was sent."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            seen.append(self.headers.get("traceparent"))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def do_POST(self):   # a chat completion, as an OpenAI-compatible provider answers
            self.rfile.read(int(self.headers.get("content-length", 0)))
            seen.append(self.headers.get("traceparent"))
            body = json.dumps({"id": "c", "object": "chat.completion", "created": 0, "model": "m", "choices": [
                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", seen
    server.shutdown()
    server.server_close()


def _leaks(finished):
    return [(s.name, k) for s in finished for k, v in s.attributes.items() if SECRET in str(v)]


def test_an_outbound_request_is_a_child_span_that_carries_traceparent(spans, http_server, monkeypatch):
    import httpx
    from opentelemetry import trace
    from opentelemetry.trace import SpanKind

    exporter, _ = spans
    base, seen = http_server
    monkeypatch.setattr(otel.config, "WORKER_INTERNAL_URL", base, raising=False)
    with trace.get_tracer("t").start_as_current_span("GET /api/agents/") as parent:
        assert httpx.get(f"{base}/v1/models?key={SECRET}&page=2").status_code == 200

        async def call():
            async with httpx.AsyncClient() as client:
                return await client.get(f"{base}/v1/models?key={SECRET}")

        assert asyncio.run(call()).status_code == 200
    clients = [s for s in exporter.get_finished_spans() if s.kind == SpanKind.CLIENT]
    trace_id = format(parent.get_span_context().trace_id, "032x")
    assert len(clients) == 2 and all(s.parent.span_id == parent.get_span_context().span_id for s in clients)
    assert len(seen) == 2 and all(tp and tp.split("-")[1] == trace_id for tp in seen)   # the callee continues it
    assert clients[0].attributes["http.url"].endswith("/v1/models?key=REDACTED&page=REDACTED")
    assert _leaks(exporter.get_finished_spans()) == []


def test_a_model_call_through_the_openai_sdk_is_a_client_span_too(spans, http_server):
    """#1112: openai 3.x sends through httpx2, which the httpx instrumentation doesn't patch.
    #1113: external model providers never receive traceparent/tracestate."""
    import openai
    from opentelemetry import trace
    from opentelemetry.trace import SpanKind

    exporter, _ = spans
    base, seen = http_server
    client = openai.OpenAI(api_key="test-key", base_url=f"{base}/v1", default_query={"key": SECRET}, max_retries=0)
    with trace.get_tracer("t").start_as_current_span("chat m") as parent:
        reply = client.chat.completions.create(model="m", messages=[{"role": "user", "content": "hi"}])
    assert reply.choices[0].message.content == "ok"
    [call] = [s for s in exporter.get_finished_spans() if s.kind == SpanKind.CLIENT]
    assert call.parent.span_id == parent.get_span_context().span_id
    assert seen == [None]
    assert call.attributes["http.url"].endswith("/v1/chat/completions?key=REDACTED")
    assert _leaks(exporter.get_finished_spans()) == []


def test_an_async_model_call_through_the_openai_sdk_is_a_client_span_too(spans, http_server):
    """The embedding clients (and any async caller) use AsyncOpenAI: httpx2's async transport.
    #1113: external model providers never receive traceparent/tracestate."""
    import openai
    from opentelemetry import trace
    from opentelemetry.trace import SpanKind

    exporter, _ = spans
    base, seen = http_server

    async def call():
        client = openai.AsyncOpenAI(api_key="test-key", base_url=f"{base}/v1", default_query={"key": SECRET},
                                    max_retries=0)
        with trace.get_tracer("t").start_as_current_span("chat m") as parent:
            await client.chat.completions.create(model="m", messages=[{"role": "user", "content": "hi"}])
        return parent

    parent = asyncio.run(call())
    [span] = [s for s in exporter.get_finished_spans() if s.kind == SpanKind.CLIENT]
    assert span.parent.span_id == parent.get_span_context().span_id
    assert seen == [None]
    assert span.attributes["http.url"].endswith("?key=REDACTED") and _leaks(exporter.get_finished_spans()) == []


def test_a_redirect_from_internal_to_external_strips_traceparent(spans, http_server, monkeypatch):
    """#1113: a 302 from an allowlisted internal host to an external host sends traceparent
    only on the internal hop, never on the redirected external hop."""
    import httpx
    from opentelemetry import trace

    exporter, _ = spans
    external_base, external_seen = http_server

    class RedirectHandler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            internal_seen.append(self.headers.get("traceparent"))
            self.send_response(302)
            self.send_header("Location", f"{external_base}/target")
            self.end_headers()

    internal_seen = []
    internal_server = ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
    threading.Thread(target=internal_server.serve_forever, daemon=True).start()
    try:
        internal_base = f"http://127.0.0.1:{internal_server.server_port}"
        monkeypatch.setattr(otel.config, "WORKER_INTERNAL_URL", internal_base, raising=False)
        with trace.get_tracer("t").start_as_current_span("GET /redirect") as parent:
            with httpx.Client(follow_redirects=True) as client:
                assert client.get(f"{internal_base}/start").status_code == 200
        trace_id = format(parent.get_span_context().trace_id, "032x")
        assert len(internal_seen) == 1 and internal_seen[0] and internal_seen[0].split("-")[1] == trace_id
        assert external_seen == [None]
        assert exporter.get_finished_spans()
    finally:
        internal_server.shutdown()
        internal_server.server_close()


def test_duplicate_and_mixed_case_trace_headers_are_stripped_for_external_hosts(spans, http_server):
    """#1113: pre-existing mixed-case/duplicate Traceparent/TRACEPARENT/tracestate headers
    never leave for a non-allowlisted host."""
    import httpx
    from opentelemetry import trace

    base, seen = http_server
    with trace.get_tracer("t").start_as_current_span("GET /external"):
        response = httpx.get(
            f"{base}/ext",
            headers=[
                ("Traceparent", "00-11111111111111111111111111111111-1111111111111111-01"),
                ("TRACEPARENT", "00-22222222222222222222222222222222-2222222222222222-01"),
                ("TraceState", "vendor=secret"),
            ],
        )
    assert response.status_code == 200
    assert seen == [None]


def test_a_sql_statement_is_a_span_without_its_bound_values(spans):
    import sqlalchemy

    exporter, engine = spans
    with engine.connect() as conn:
        assert conn.execute(sqlalchemy.text("select :value"), {"value": SECRET}).scalar() == SECRET
    names = [s.name for s in exporter.get_finished_spans()]
    assert "select" in names
    assert _leaks(exporter.get_finished_spans()) == []


def test_a_redis_command_is_a_span_with_no_key_or_value(spans):
    import redis
    from redis.backoff import NoBackoff
    from redis.retry import Retry

    exporter, _ = spans
    with pytest.raises(redis.exceptions.ConnectionError):
        # No retries: the closed port fails at once (redis-py 8 retries with backoff by default).
        redis.Redis(port=1, socket_connect_timeout=0.2, retry=Retry(NoBackoff(), 0)).set(f"session:{SECRET}", SECRET)
    command = [s for s in exporter.get_finished_spans() if s.name == "SET"]
    assert command and command[0].attributes["db.statement"] == "SET ? ?"
    assert _leaks(exporter.get_finished_spans()) == []


def test_an_aws_call_is_a_span_with_no_payload(spans):
    import boto3
    from botocore.stub import Stubber

    exporter, _ = spans
    s3 = boto3.client("s3", region_name="us-east-1", aws_access_key_id="test", aws_secret_access_key="test")
    with Stubber(s3) as stub:
        stub.add_response("put_object", {}, {"Bucket": "b", "Key": f"k/{SECRET}", "Body": SECRET.encode()})
        s3.put_object(Bucket="b", Key=f"k/{SECRET}", Body=SECRET.encode())
    call = [s for s in exporter.get_finished_spans() if s.name == "S3.PutObject"]
    assert call and call[0].attributes["rpc.method"] == "PutObject"
    assert _leaks(exporter.get_finished_spans()) == []


def test_one_library_failing_never_stops_the_others(monkeypatch, spans):
    exporter, _ = spans
    _uninstrument_all()
    calls = []

    def broken(_):
        raise ImportError("not installed")

    monkeypatch.setattr(otel, "_LIBRARIES", (("sqlalchemy", broken), ("redis", lambda _: calls.append("redis"))))
    otel.instrument_libraries(engine=object())
    assert calls == ["redis"]


def test_a_background_query_starts_no_trace_but_a_requests_query_is_its_child(monkeypatch):
    """The provider's sampler (``request_rooted_sampler``): background loops poll SQL and
    Redis all the time, and each statement used to be a root trace of its own (tens of
    thousands an hour, seen live). A library call with no parent starts nothing; inside a
    request it is the request's child; any other new trace is kept by ratio."""
    import sqlalchemy
    from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from opentelemetry.trace import SpanKind

    exporter = InMemorySpanExporter()
    provider = otel.build_provider(exporter, 1.0)
    engine = sqlalchemy.create_engine("sqlite://")
    SQLAlchemyInstrumentor().instrument(engine=engine, tracer_provider=provider)
    try:
        with engine.connect() as conn:
            conn.execute(sqlalchemy.text("select 1"))              # a background loop's query
        provider.force_flush()
        assert exporter.get_finished_spans() == ()

        tracer = provider.get_tracer("t")
        with tracer.start_as_current_span("GET /api/agents/", kind=SpanKind.SERVER) as request:
            with engine.connect() as conn:
                conn.execute(sqlalchemy.text("select 2"))
        with tracer.start_as_current_span("mission.run"):             # a root of its own kind (O4)
            pass
        provider.force_flush()
        spans = exporter.get_finished_spans()
        children = [s for s in spans if s.parent and s.parent.span_id == request.get_span_context().span_id]
        assert {s.name for s in spans} >= {"GET /api/agents/", "mission.run"} and children
        assert all(s.kind == SpanKind.CLIENT for s in children)
    finally:
        SQLAlchemyInstrumentor().uninstrument()
        provider.shutdown()
