"""Issues #1113 and #1167 — OTel traceparent scoping, server path templating, and AST guard.

* #1113: W3C ``traceparent`` / ``tracestate`` leave ONLY for Automatos's own internal
  service hosts and explicit ``OTEL_PROPAGATE_TO_HOSTS`` entries; external hosts
  (``api.anthropic.com``, ``api.openai.com``, lookalikes) are refused while our own
  ``CLIENT`` spans are still created and exported.
* #1167: matched ``SERVER`` spans rewrite ``http.target``, ``url.path``, ``http.url``,
  and ``url.full`` to ``http.route`` (stripping userinfo) so customer filenames never
  leave the process; unmatched spans stay protected by ``redact_path``. An AST guard
  verifies no span mutation call passes exception text, stacks, or aliases of them.
"""
from __future__ import annotations

import ast
import asyncio
import os
import re
import sys
from pathlib import Path

import httpx
import pytest

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

_ORCH = Path(__file__).resolve().parents[1]
_REPO = _ORCH.parent
if str(_ORCH) not in sys.path:
    sys.path.insert(0, str(_ORCH))

from core.observability import otel  # noqa: E402


# ── #1113: host allowlist & matching ─────────────────────────────────────────

def _clear_service_urls(monkeypatch):
    for attr in otel.INTERNAL_SERVICE_URL_ATTRS:
        monkeypatch.setattr(otel.config, attr, "", raising=False)
    monkeypatch.setattr(otel.config, "OTEL_PROPAGATE_TO_HOSTS", "", raising=False)


def test_propagated_hosts_collects_internal_services_and_extra_hosts(monkeypatch):
    _clear_service_urls(monkeypatch)
    monkeypatch.setattr(otel.config, "WORKER_INTERNAL_URL", "http://Worker.Internal.:8081", raising=False)
    monkeypatch.setattr(otel.config, "SANDBOX_LOCAL_RUNNER_URL", "http://127.0.0.1:9001", raising=False)
    monkeypatch.setattr(otel.config, "SANDBOX_K8S_RUNNER_URL", "https://sandbox-k8s.prod.svc", raising=False)
    monkeypatch.setattr(otel.config, "SOCIALS_RENDER_URL", "http://media-render:8090", raising=False)
    monkeypatch.setattr(otel.config, "VOICE_TTS_URL", "http://voice-tts:8091", raising=False)
    monkeypatch.setattr(otel.config, "TELEMETRY_PROXY_URL", "https://telemetry-proxy.svc:8443", raising=False)
    monkeypatch.setattr(otel.config, "GIT_PROXY_BASE_URL", "https://git-proxy.svc", raising=False)
    monkeypatch.setattr(otel.config, "DASHBOARD_TELEMETRY_AST_SIDECAR_URL", "http://ast-sidecar:7070", raising=False)
    monkeypatch.setattr(otel.config, "OTEL_PROPAGATE_TO_HOSTS", "Partner.Internal:9443, [::1]:8082", raising=False)

    hosts = otel.propagated_hosts("collector.internal")
    assert hosts == frozenset({
        "worker.internal",
        "127.0.0.1:9001",
        "sandbox-k8s.prod.svc",
        "media-render",
        "voice-tts",
        "telemetry-proxy.svc",
        "git-proxy.svc",
        "ast-sidecar",
        "partner.internal:9443",
        "[::1]:8082",
        "collector.internal",
    })


def test_loopback_service_urls_without_explicit_port_keep_default_port(monkeypatch):
    _clear_service_urls(monkeypatch)
    monkeypatch.setattr(otel.config, "WORKER_INTERNAL_URL", "http://127.0.0.1", raising=False)
    monkeypatch.setattr(otel.config, "VOICE_TTS_URL", "https://localhost", raising=False)
    monkeypatch.setattr(otel.config, "SANDBOX_LOCAL_RUNNER_URL", "http://[::1]", raising=False)

    hosts = otel.propagated_hosts()
    assert hosts == frozenset({"127.0.0.1:80", "localhost:443", "[::1]:80"})
    assert otel.should_propagate_traceparent("http://127.0.0.1/x", hosts) is True
    assert otel.should_propagate_traceparent("http://127.0.0.1:11434/x", hosts) is False
    assert otel.should_propagate_traceparent("https://localhost/x", hosts) is True
    assert otel.should_propagate_traceparent("http://localhost:8080/x", hosts) is False
    assert otel.should_propagate_traceparent("http://[::1]:80/x", hosts) is True
    assert otel.should_propagate_traceparent("http://[::1]:9999/x", hosts) is False


@pytest.mark.parametrize("target,expected", [
    ("http://worker.internal:8081/workspaces/1", True),
    ("http://WORKER.INTERNAL./workspaces/1", True),
    ("https://sandbox-k8s.prod.svc/run", True),
    ("http://127.0.0.1:9001/exec", True),
    ("http://127.0.0.1:11434/api/generate", False),
    ("https://partner.internal:9443/hook", True),
    ("https://partner.internal:443/hook", False),
    ("http://[::1]:8082/ping", True),
    ("http://[::1]:9999/ping", False),
    ("[::1]:8082", True),
    ("http://[::1]/ping", False),
    ("https://api.anthropic.com/v1/messages", False),
    ("https://api.openai.com/v1/chat/completions", False),
    ("http://evil-worker.internal/workspaces/1", False),
    ("http://worker.internal.evil.com/workspaces/1", False),
    ("https://worker.internal.evil.com:8081/x", False),
    ("http://evil.com\\@worker.internal/", False),
    ("http://worker.internal\r\nX-Inject: 1", False),
    ("http://worker.internal\n", False),
    ("/api", False),
    ("http:///api", False),
    ("worker.internal.evil.com", False),
    ("", False),
    ("http://[::1:bad", False),
])
def test_should_propagate_traceparent_exact_matching(target, expected):
    allowed = frozenset({
        "worker.internal",
        "sandbox-k8s.prod.svc",
        "127.0.0.1:9001",
        "partner.internal:9443",
        "[::1]:8082",
    })
    if target == "http://[::1]/ping":
        assert otel.should_propagate_traceparent(target, allowed) is expected
        assert otel.should_propagate_traceparent(target, frozenset({"::1"})) is True
        return
    assert otel.should_propagate_traceparent(target, allowed) is expected


def test_empty_allowlist_and_relative_entries_block_all_hosts(monkeypatch):
    _clear_service_urls(monkeypatch)
    monkeypatch.setattr(otel.config, "OTEL_PROPAGATE_TO_HOSTS", "/api, http:///bad, http://evil.com\\@ok", raising=False)
    hosts = otel.propagated_hosts()
    assert hosts == frozenset()
    assert otel.should_propagate_traceparent("http://worker.internal:8081/x", hosts) is False


# ── #1113: transport guard strips trace headers AFTER inject, keeps CLIENT span ─

def test_trace_header_guard_strips_after_injection_and_keeps_client_span(monkeypatch):
    """Simulates OTel's httpx instrumentor running ``request_hook`` BEFORE ``inject``:
    our inner guard on ``handle_request`` / ``handle_async_request`` still strips
    mixed-case/duplicate ``traceparent``/``tracestate`` for external hosts while keeping
    the CLIENT span."""
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from opentelemetry.trace import SpanKind

    _clear_service_urls(monkeypatch)
    monkeypatch.setattr(otel.config, "OTEL_ENABLED", True, raising=False)
    monkeypatch.setattr(otel.config, "WORKER_INTERNAL_URL", "http://worker.internal:8081", raising=False)

    captured = []

    class FakeSyncTransport:
        def handle_request(self, request):
            captured.append((str(request.url), request.headers.get_list("traceparent"), request.headers.get_list("tracestate")))
            return httpx.Response(200, request=request)

    class FakeAsyncTransport:
        async def handle_async_request(self, request):
            captured.append((str(request.url), request.headers.get_list("traceparent"), request.headers.get_list("tracestate")))
            return httpx.Response(200, request=request)

    class FakeHttpxModule:
        HTTPTransport = FakeSyncTransport
        AsyncHTTPTransport = FakeAsyncTransport

    otel._install_trace_header_guard(FakeHttpxModule)
    first_sync = FakeHttpxModule.HTTPTransport.handle_request
    otel._install_trace_header_guard(FakeHttpxModule)
    assert FakeHttpxModule.HTTPTransport.handle_request is first_sync

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("t")

    def simulated_instrumented_send(url: str, is_async: bool = False):
        request = httpx.Request(
            "GET",
            url,
            headers=[("Traceparent", "00-11111111111111111111111111111111-1111111111111111-01"), ("TraceState", "a=1")],
        )
        with tracer.start_as_current_span("GET", kind=SpanKind.CLIENT) as span:
            otel._scrub_url_attributes(span, request)
            tp = f"00-{format(span.get_span_context().trace_id, '032x')}-{format(span.get_span_context().span_id, '016x')}-01"
            request.headers["TRACEPARENT"] = tp
            request.headers["tracestate"] = "vendor=internal"
            if is_async:
                return asyncio.run(FakeAsyncTransport().handle_async_request(request))
            return FakeSyncTransport().handle_request(request)

    simulated_instrumented_send("http://worker.internal:8081/workspaces/1")
    simulated_instrumented_send("https://api.anthropic.com/v1/messages")
    simulated_instrumented_send("https://api.openai.com/v1/chat/completions", is_async=True)
    provider.force_flush()

    assert captured[0][1] and captured[0][2] == ["vendor=internal"]
    assert captured[1] == ("https://api.anthropic.com/v1/messages", [], [])
    assert captured[2] == ("https://api.openai.com/v1/chat/completions", [], [])
    assert [s.kind for s in exporter.get_finished_spans()] == [SpanKind.CLIENT] * 3
    provider.shutdown()


# ── #1167: template API server span paths (incl. http.url) and strip userinfo ─

def test_error_type_only_templates_matched_server_span_paths_and_strips_userinfo():
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from opentelemetry.trace import SpanKind

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("t")

    raw_path = "/api/workspaces/ws-123/files/Q3-salaries.xlsx"
    route = "/api/workspaces/{workspace_id}/files/{filename}"
    with tracer.start_as_current_span(
        f"GET {route}",
        kind=SpanKind.SERVER,
        attributes={
            "http.route": route,
            "http.target": f"{raw_path}?download=1&token=SECRET",
            "url.path": raw_path,
            "http.url": f"https://user:pass@api.automatos.app:8443{raw_path}?token=SECRET",
            "url.full": f"https://user:pass@[::1]:8443{raw_path}?token=SECRET",
        },
    ):
        pass
    provider.force_flush()
    [span] = exporter.get_finished_spans()
    rewritten = otel.error_type_only(span)

    assert rewritten.attributes["http.target"] == route
    assert rewritten.attributes["url.path"] == route
    assert rewritten.attributes["http.url"] == f"https://api.automatos.app:8443{route}"
    assert rewritten.attributes["url.full"] == f"https://[::1]:8443{route}"
    serialized = str(dict(rewritten.attributes))
    for secret in ("Q3-salaries.xlsx", "SECRET", "user:pass", "pass@"):
        assert secret not in serialized
    provider.shutdown()


def test_error_type_only_leaves_unmatched_and_client_spans_unchanged():
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from opentelemetry.trace import SpanKind

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("t")

    with tracer.start_as_current_span(
        "GET /unknown",
        kind=SpanKind.SERVER,
        attributes={"http.target": "/unknown/path", "url.path": "/unknown/path", "http.url": "http://h/unknown/path"},
    ):
        pass
    with tracer.start_as_current_span(
        "GET",
        kind=SpanKind.CLIENT,
        attributes={
            "http.route": "/should/not/apply",
            "url.path": "/api/items/42",
            "url.full": "https://worker.internal/api/items/42",
            "http.url": "https://worker.internal/api/items/42",
        },
    ):
        pass
    provider.force_flush()
    unmatched, client = exporter.get_finished_spans()
    assert otel.error_type_only(unmatched).attributes["http.url"] == "http://h/unknown/path"
    assert otel.error_type_only(client).attributes["url.full"] == "https://worker.internal/api/items/42"
    provider.shutdown()


def test_type_only_exporter_applies_path_templating():
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from opentelemetry.trace import SpanKind

    memory = InMemorySpanExporter()
    provider = otel.build_provider(memory, 1.0)
    route = "/api/workspaces/{workspace_id}/files/{filename}"
    with provider.get_tracer("t").start_as_current_span(
        f"GET {route}",
        kind=SpanKind.SERVER,
        attributes={
            "http.route": route,
            "http.url": "https://api.automatos.app/api/workspaces/w1/files/Q3-salaries.xlsx?sig=SECRET",
            "url.path": "/api/workspaces/w1/files/Q3-salaries.xlsx",
            "url.full": "https://api.automatos.app/api/workspaces/w1/files/Q3-salaries.xlsx?sig=SECRET",
        },
    ):
        pass
    provider.force_flush()
    [span] = memory.get_finished_spans()
    assert span.attributes["http.url"] == f"https://api.automatos.app{route}"
    assert span.attributes["url.path"] == route
    assert span.attributes["url.full"] == f"https://api.automatos.app{route}"
    provider.shutdown()


# ── #1167: strengthened AST guard (Python & TypeScript) ──────────────────────

_PY_SPAN_METHODS = frozenset({"set_attribute", "set_attributes", "add_event", "set_status", "record_exception"})
_PY_FORBIDDEN_ATTRS = frozenset({"args", "message", "stack"})
_PY_FORBIDDEN_METHODS = frozenset({"__str__", "__repr__"})
_PY_TRACEBACK_CALLS = frozenset({"format_exc", "format_exception", "exc_info"})


def _py_call_reason(sub: ast.Call, tracked: frozenset[str]) -> str | None:
    if isinstance(sub.func, ast.Name):
        if sub.func.id in _PY_TRACEBACK_CALLS:
            return f"{sub.func.id}()"
        if sub.func.id in ("str", "repr") and sub.args and isinstance(sub.args[0], ast.Name):
            if sub.args[0].id in tracked:
                return f"{sub.func.id}({sub.args[0].id})"
    if isinstance(sub.func, ast.Attribute):
        if sub.func.attr in _PY_TRACEBACK_CALLS:
            return f".{sub.func.attr}()"
        if sub.func.attr in _PY_FORBIDDEN_METHODS and isinstance(sub.func.value, ast.Name):
            if sub.func.value.id in tracked:
                return f"{sub.func.value.id}.{sub.func.attr}()"
    return None


def _py_expr_reasons(node: ast.AST, exc_names: frozenset[str], aliases: frozenset[str]) -> list[str]:
    tracked = exc_names | aliases
    reasons: list[str] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and (reason := _py_call_reason(sub, tracked)):
            reasons.append(reason)
        elif isinstance(sub, ast.Attribute) and sub.attr in _PY_FORBIDDEN_ATTRS:
            if isinstance(sub.value, ast.Name) and sub.value.id in tracked:
                reasons.append(f"{sub.value.id}.{sub.attr}")
        elif isinstance(sub, ast.FormattedValue):
            if isinstance(sub.value, ast.Name) and sub.value.id in tracked:
                reasons.append(f"f-string {{{sub.value.id}}}")
        elif isinstance(sub, ast.Name) and sub.id in aliases:
            reasons.append(f"alias '{sub.id}'")
    return reasons


def _py_record_alias(node: ast.stmt, exc_names: frozenset[str], aliases: frozenset[str]) -> frozenset[str]:
    if not isinstance(node, (ast.Assign, ast.AnnAssign)) or node.value is None:
        return aliases
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    if not _py_expr_reasons(node.value, exc_names, aliases):
        return aliases
    new_names = {t.id for t in targets if isinstance(t, ast.Name)}
    return aliases | new_names


def _py_check_span_call(node: ast.Call, exc_names: frozenset[str], aliases: frozenset[str], filename: str) -> list[str]:
    if not (isinstance(node.func, ast.Attribute) and node.func.attr in _PY_SPAN_METHODS):
        return []
    if node.func.attr == "record_exception":
        return [f"{filename}:{node.lineno}: record_exception() in span call"]
    args = list(node.args) + [kw.value for kw in node.keywords]
    return [
        f"{filename}:{node.lineno}: {reason} in {node.func.attr}()"
        for arg in args
        for reason in _py_expr_reasons(arg, exc_names, aliases)
    ]


def _python_span_privacy_violations(source: str, filename: str) -> list[str]:
    tree = ast.parse(source, filename=filename)
    violations: list[str] = []

    def visit(node: ast.AST, exc_names: frozenset[str], aliases: frozenset[str]) -> frozenset[str]:
        if isinstance(node, ast.ExceptHandler):
            inner_exc = exc_names | ({node.name} if node.name else set())
            inner_aliases = aliases
            for child in node.body:
                inner_aliases = visit(child, inner_exc, inner_aliases)
            return aliases
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            for child in ast.iter_child_nodes(node):
                visit(child, frozenset(), frozenset())
            return aliases
        if isinstance(node, ast.stmt):
            aliases = _py_record_alias(node, exc_names, aliases)
        if isinstance(node, ast.Call):
            violations.extend(_py_check_span_call(node, exc_names, aliases, filename))
        for child in ast.iter_child_nodes(node):
            aliases = visit(child, exc_names, aliases)
        return aliases

    visit(tree, frozenset(), frozenset())
    return violations


_TS_CALL_HEAD_RE = re.compile(r"\.(setAttribute|setAttributes|addEvent|setStatus|recordException)\s*\(")
_TS_CATCH_RE = re.compile(r"\bcatch\s*\(\s*([A-Za-z_$][\w$]*)\s*(?::[^)]*)?\)\s*\{")
_TS_ALIAS_RE = re.compile(r"\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*([^;\n]+)")


def _strip_ts_comments(source: str) -> str:
    """Replace line/block comments with whitespace while preserving strings and newlines."""
    out: list[str] = []
    idx, length = 0, len(source)
    while idx < length:
        ch = source[idx]
        if ch in ("'", '"', "`"):
            end = _scan_string_end(source, idx)
            out.append(source[idx:end])
            idx = end
        elif ch == "/" and idx + 1 < length and source[idx + 1] == "/":
            end = source.find("\n", idx)
            idx = length if end == -1 else end
        elif ch == "/" and idx + 1 < length and source[idx + 1] == "*":
            end = source.find("*/", idx + 2)
            chunk = source[idx:] if end == -1 else source[idx : end + 2]
            out.append("\n" * chunk.count("\n"))
            idx = length if end == -1 else end + 2
        else:
            out.append(ch)
            idx += 1
    return "".join(out)


def _scan_string_end(source: str, start: int) -> int:
    quote = source[start]
    idx = start + 1
    while idx < len(source):
        if source[idx] == "\\":
            idx += 2
            continue
        if source[idx] == quote:
            return idx + 1
        idx += 1
    return len(source)


def _matching_close(source: str, open_end: int, open_ch: str, close_ch: str) -> int:
    depth, idx = 1, open_end
    while idx < len(source) and depth > 0:
        ch = source[idx]
        if ch in ("'", '"', "`"):
            idx = _scan_string_end(source, idx)
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
        idx += 1
    return idx - 1


def _ts_tainted_expr(expr: str, vars_set: set[str]) -> bool:
    for var in vars_set:
        ev = re.escape(var)
        pat = rf"(?:String\s*\(\s*{ev}\s*\)|\b{ev}\.(?:message|stack)\b|\$\{{[^}}]*\b{ev}\b[^}}]*\}})"
        if re.search(pat, expr):
            return True
    return False


def _ts_block_violations(block: str, var: str, filename: str, base_line: int) -> list[str]:
    tainted = {var}
    for m in _TS_ALIAS_RE.finditer(block):
        if _ts_tainted_expr(m.group(2), tainted):
            tainted.add(m.group(1))
    violations: list[str] = []
    for match in _TS_CALL_HEAD_RE.finditer(block):
        method = match.group(1)
        end = _matching_close(block, match.end(), "(", ")")
        args = block[match.end() : end]
        line = base_line + block.count("\n", 0, match.start())
        if method == "recordException":
            violations.append(f"{filename}:{line}: recordException() in catch block")
        elif _ts_tainted_expr(args, tainted) or any(re.search(rf"\b{re.escape(a)}\b", args) for a in tainted - {var}):
            violations.append(f"{filename}:{line}: exception text/stack from '{var}' in {method}()")
    return violations


def _ts_span_privacy_violations(source: str, filename: str) -> list[str]:
    cleaned = _strip_ts_comments(source)
    violations: list[str] = []
    for match in _TS_CATCH_RE.finditer(cleaned):
        end = _matching_close(cleaned, match.end(), "{", "}")
        base_line = cleaned.count("\n", 0, match.end()) + 1
        violations.extend(_ts_block_violations(cleaned[match.end() : end], match.group(1), filename, base_line))
    return violations


def test_ast_guard_catches_synthetic_violations():
    bad_py = (
        "import sys, traceback\n"
        "try:\n    pass\nexcept Exception as exc:\n"
        "    span.set_attribute('err', str(exc))\n"
        "    span.set_attributes({'repr': repr(exc)})\n"
        "    span.set_attribute('dunder', exc.__str__())\n"
        "    span.set_attribute('f', f'boom {exc}')\n"
        "    msg = str(exc)\n"
        "    span.set_status(msg)\n"
        "    span.add_event('fail', {'args': exc.args, 'tb': traceback.format_exc(), 'ei': sys.exc_info()})\n"
        "    span.record_exception(exc)\n"
    )
    found_py = _python_span_privacy_violations(bad_py, "bad.py")
    assert len(found_py) >= 8, found_py

    good_py = (
        "try:\n    pass\nexcept Exception as exc:\n"
        "    span.set_attribute('error.type', type(exc).__qualname__)\n"
        "    span.set_status(Status(StatusCode.ERROR, type(exc).__qualname__))\n"
    )
    assert _python_span_privacy_violations(good_py, "good.py") == []

    bad_ts = (
        "// ignored catch (err) { span.setAttribute('x', err.message) }\n"
        "try { f() } catch (err) {\n"
        "  span.setAttribute('err', err.message)\n"
        "  span.setAttributes({ s: `fail: ${err}` })\n"
        "  span.setStatus({ message: String(err) })\n"
        "  const aliased = err.stack\n"
        "  span.addEvent('fail', { detail: aliased, label: 'a)b' })\n"
        "  span.recordException(err)\n"
        "}\n"
        "function unrelated(err: string) { el.setAttribute('data-err', err) }\n"
    )
    found_ts = _ts_span_privacy_violations(bad_ts, "bad.ts")
    assert len(found_ts) == 5, found_ts


def test_no_span_call_in_repo_passes_exception_text_or_stack():
    violations: list[str] = []
    for path in sorted(_ORCH.rglob("*.py")):
        parts = path.relative_to(_ORCH).parts
        if "tests" in parts or "__pycache__" in parts:
            continue
        violations.extend(_python_span_privacy_violations(path.read_text(encoding="utf-8"), str(path.relative_to(_REPO))))

    frontend_lib = _REPO / "frontend" / "lib"
    for path in sorted(frontend_lib.rglob("*.ts*")):
        parts = path.relative_to(frontend_lib).parts
        if "__tests__" in parts or "node_modules" in parts:
            continue
        violations.extend(_ts_span_privacy_violations(path.read_text(encoding="utf-8"), str(path.relative_to(_REPO))))

    assert violations == [], "Found exception text/stack in span attributes or events:\n" + "\n".join(violations)
