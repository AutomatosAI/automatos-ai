"""#1178: the request-log guard holds at the handlers, whatever an SDK sets.

#1051 held httpx and its relatives at WARNING by logger level. A level doesn't hold:
importing the Anthropic SDK with ANTHROPIC_LOG=debug (or composio_client with
COMPOSIO_LOG) sets the SDK's logger and httpx's to DEBUG, whatever setup_logging set
before. The SDK then logs each request's options, its body (the prompt) included, and
httpx logs the URL. And about 20 scripts set up logging with ``logging.basicConfig``,
which never had the guard. ``RequestLogGuard`` sits on the handlers instead, and
every script that configures logging itself puts it on its own.
"""
from __future__ import annotations

import ast
import io
import logging
from pathlib import Path

import httpx
import pytest

from core.monitoring.automatos_logging import setup_logging
from core.monitoring.request_log_guard import RequestLogGuard, guard_request_logs

_ORCH = Path(__file__).resolve().parents[1]
MARKER = "MARKER_PROMPT_7"


@pytest.fixture
def captured():
    """A handler on the root logger, as a script's basicConfig or an SDK's own adds one."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    root = logging.getLogger()
    root.addHandler(handler)
    yield stream
    root.removeHandler(handler)


@pytest.fixture
def anthropic_debug(monkeypatch):
    """ANTHROPIC_LOG=debug, applied as the SDK applies it when it's imported."""
    from anthropic._utils import _logs

    for name in ("anthropic", "httpx"):
        monkeypatch.setattr(logging.getLogger(name), "level", logging.getLogger(name).level)
    monkeypatch.setenv("ANTHROPIC_LOG", "debug")
    _logs.setup_logging()


def _anthropic_call():
    import anthropic

    def answer(request):
        return httpx.Response(200, json={
            "id": "m", "type": "message", "role": "assistant", "model": "claude-x",
            "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1}})

    client = anthropic.Anthropic(api_key="test-key", base_url=f"https://models.example/route-{MARKER}",
                                 http_client=httpx.Client(transport=httpx.MockTransport(answer)), max_retries=0)
    client.messages.create(model="claude-x", max_tokens=8, messages=[{"role": "user", "content": MARKER}])


def test_anthropic_log_debug_set_after_setup_logging_leaks_no_prompt_or_url(captured, anthropic_debug):
    setup_logging(service="test", level=logging.INFO, enable_relay=False)
    from anthropic._utils import _logs

    _logs.setup_logging()   # an import after setup_logging resets the levels
    assert logging.getLogger("anthropic").level == logging.DEBUG
    _anthropic_call()
    assert MARKER not in captured.getvalue()


def test_an_sdk_retry_line_and_a_library_warning_still_show(captured):
    setup_logging(service="test", level=logging.INFO, enable_relay=False)
    logging.getLogger("anthropic._base_client").info("Retrying request to /v1/messages in 0.4 seconds")
    logging.getLogger("httpx2").warning("connection pool is full")
    logging.getLogger("anthropic._base_client").debug("Request options: %s", {"json_data": MARKER})
    logging.getLogger("urllib3.poolmanager").info("Redirecting %s -> %s", f"https://a/{MARKER}", "https://b")
    out = captured.getvalue()
    assert "Retrying request to /v1/messages" in out and "connection pool is full" in out
    assert MARKER not in out


def test_a_urllib3_warning_shows_without_its_request_path(captured):
    setup_logging(service="test", level=logging.INFO, enable_relay=False)
    pool = logging.getLogger("urllib3.connectionpool")
    pool.warning("Retrying (%r) after connection broken by '%r': %s", "Retry(total=2)",
                 "NewConnectionError('Connection refused')", f"/bot{MARKER}/getUpdates?offset=7")
    logging.getLogger("urllib3.connection").warning("Failed to parse headers (url=%s): %s",
                                                    f"https://api.telegram.org/bot{MARKER}/x?y=1", "bad header")
    pool.warning("Connection pool is full, discarding connection: %s. Connection pool size: %s", "api.example", 10)
    out = captured.getvalue()
    assert MARKER not in out
    assert "Connection refused" in out and "': /REDACTED\n" in out
    assert "(url=https://api.telegram.org/REDACTED): bad header" in out
    assert "discarding connection: api.example. Connection pool size: 10" in out


def test_a_scripts_own_handler_is_guarded_once():
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        guard_request_logs()
        guard_request_logs()
        assert sum(isinstance(f, RequestLogGuard) for f in handler.filters) == 1
        logging.getLogger("httpx").setLevel(logging.INFO)
        logging.getLogger("httpx").info("HTTP Request: GET https://api.telegram.org/bot%s/getUpdates", MARKER)
        assert MARKER not in stream.getvalue()
    finally:
        root.removeHandler(handler)
        logging.getLogger("httpx").setLevel(logging.NOTSET)


_CONFIGURERS = frozenset({"basicConfig", "fileConfig", "dictConfig"})
_GUARD = frozenset({"guard_request_logs"})
_BLOCK_STATEMENTS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.If, ast.With, ast.Try)


def _calls_any(node: ast.AST, names: frozenset[str]) -> bool:
    return any(isinstance(n, ast.Call) and getattr(n.func, "attr", getattr(n.func, "id", None)) in names
               for n in ast.walk(node))


def _unguarded_in_body(body: list) -> list[int]:
    return [
        statement.lineno
        for index, statement in enumerate(body)
        if not isinstance(statement, _BLOCK_STATEMENTS)
        and _calls_any(statement, _CONFIGURERS)
        and not any(_calls_any(later, _GUARD) for later in body[index:])
    ]


def _unguarded_lines(source: str) -> list[int]:
    if not any(name in source for name in _CONFIGURERS):
        return []
    return [
        lineno
        for node in ast.walk(ast.parse(source))
        if isinstance(getattr(node, "body", None), list)
        for lineno in _unguarded_in_body(node.body)
    ]


def _unguarded_configs(path: Path) -> list[str]:
    """Each logging-config call in ``path`` with no ``guard_request_logs()`` after it in
    the same block of statements, as ``file:line``."""
    lines = _unguarded_lines(path.read_text(encoding="utf-8"))
    if not lines:
        return []
    rel = path.relative_to(_ORCH)
    return [f"{rel}:{lineno}" for lineno in lines]


def test_unguarded_config_checker_catches_missing_guard_and_allows_guarded():
    unguarded = (
        "import logging\n"
        "def main():\n"
        "    logging.basicConfig(level=logging.INFO)\n"
        "if __name__ == '__main__':\n"
        "    logging.config.dictConfig({})\n"
    )
    guarded = (
        "import logging\n"
        "from core.monitoring.request_log_guard import guard_request_logs\n"
        "def main():\n"
        "    logging.basicConfig(level=logging.INFO)\n"
        "    guard_request_logs()\n"
    )
    assert _unguarded_lines(unguarded) == [3, 5]
    assert _unguarded_lines(guarded) == []
    assert _unguarded_lines("x = 1\n") == []


def test_every_script_that_configures_logging_puts_the_guard_on_its_handlers():
    """A script, job or migration that sets up logging itself (basicConfig, fileConfig,
    dictConfig) calls guard_request_logs() after it, in the same block. A new one fails here."""
    unguarded = [hit for path in sorted(_ORCH.rglob("*.py"))
                 if "tests" not in path.parts and ".venv" not in path.parts
                 for hit in _unguarded_configs(path)]
    assert unguarded == []
