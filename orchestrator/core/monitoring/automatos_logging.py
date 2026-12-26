"""
Automatos Log Relay Client — Phase 2: Structured Observability

Drop-in logging handler that ships structured logs to the Automatos log-relay
service, which forwards them to Loki for querying via Grafana.

Features:
- Auto-captures ContextVars (request_id, workspace_id, user_id, agent_id, etc.)
- Error fingerprinting — groups identical errors by exception type + location
- Stack trace hashing — captures full call path for deduplication
- Structured context — every log carries method, path, module, function, line
- Correlation IDs — trace requests across service boundaries
- Async batching — never blocks the caller

Works on any platform — Railway, ECS, bare metal, local dev.

Usage:
    from automatos_logging import setup_logging
    setup_logging(service="automatos-backend")

    import logging
    logger = logging.getLogger(__name__)

    # Basic usage — ContextVars auto-captured from middleware:
    logger.info("Request processed")

    # With explicit context:
    logger.info("Agent heartbeat", extra={"agent_id": "cto", "duration_ms": 1523})

    # Errors auto-fingerprinted:
    try:
        do_something()
    except Exception:
        logger.exception("Failed to process")  # fingerprint + stack hash auto-added
"""

import hashlib
import json
import logging
import queue
import sys
import threading
import time
import traceback
from contextvars import ContextVar
from typing import Any, MutableMapping, Optional

from config import config
from core import editions
# PRD-282 US-301: LOG_FORMAT and LOG_LEVEL, the JSON line, and uvicorn's own lines (standard library only).
from core.monitoring import log_settings
from core.monitoring.json_log_format import EXCEPTION_FIELD, JsonLineFormatter
from core.monitoring.server_log_lines import format_server_lines, level_server_lines
# PRD-264 FR-17, #1642: no file hash or webhook key from a request path in a log line (logging and re only).
from core.monitoring.path_digests import guard_access_log_digests, redact_path
# The request-log guard (#1051, #1178): its own module, which imports nothing but logging,
# so a script that sets up logging itself can use it without config.
from core.monitoring.request_log_guard import REQUEST_LIBRARIES, guard_request_logs
from core.monitoring.secret_scrubber import redact_context_value, redact_log_secrets


# ─────────────────────────────────────────────
# Configuration — read once at module load from the central config (PRD-142 W3-S5 / G7)
# ─────────────────────────────────────────────

LOG_RELAY_URL = config.LOG_RELAY_URL
LOG_RELAY_ENABLED = config.LOG_RELAY_ENABLED
SERVICE_NAME = config.LOG_RELAY_SERVICE_NAME
ENVIRONMENT = config.LOG_RELAY_ENVIRONMENT

# APScheduler writes two INFO lines for every run of every scheduled job ("Running job …", "… executed
# successfully"), which is nearly all an idle install logs. A run it missed is a WARNING and one that
# failed an ERROR: those pass.
SCHEDULED_RUNS_LOGGER = "apscheduler.executors"

# Batch settings
BATCH_SIZE = config.LOG_RELAY_BATCH_SIZE
FLUSH_INTERVAL = config.LOG_RELAY_FLUSH_INTERVAL


# ─────────────────────────────────────────────
# Context Variables (set by middleware, read by handler)
# ─────────────────────────────────────────────

request_id_var: ContextVar[str] = ContextVar("request_id", default="")
correlation_id_var: ContextVar[str] = ContextVar("correlation_id", default="")
workspace_id_var: ContextVar[str] = ContextVar("workspace_id", default="")
user_id_var: ContextVar[str] = ContextVar("user_id", default="")
agent_id_var: ContextVar[str] = ContextVar("agent_id", default="")
workflow_id_var: ContextVar[str] = ContextVar("workflow_id", default="")
run_id_var: ContextVar[str] = ContextVar("run_id", default="")
tenant_id_var: ContextVar[str] = ContextVar("tenant_id", default="")
http_method_var: ContextVar[str] = ContextVar("http_method", default="")
http_path_var: ContextVar[str] = ContextVar("http_path", default="")
# #1659: the request's ASGI scope, which routing fills in later, for the route template on its lines.
http_scope_var: ContextVar[Optional[MutableMapping[str, Any]]] = ContextVar("http_scope", default=None)


# ─────────────────────────────────────────────
# Error Fingerprinting
# ─────────────────────────────────────────────

def compute_error_fingerprint(exc_type: str, filename: str, func_name: str) -> str:
    """Stable fingerprint from exception type + location.

    Same exception in the same function = same fingerprint,
    regardless of error message content or timestamp.
    """
    raw = f"{exc_type}:{filename}:{func_name}"
    return hashlib.sha256(raw.encode()).hexdigest()[:12]


def compute_stack_hash(tb_text: str) -> str:
    """Hash of normalized traceback frames.

    Captures the full call path — two different entry points
    hitting the same underlying error get different stack hashes.
    """
    # Normalize: strip line numbers and variable content, keep structure
    lines = []
    for line in tb_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("File "):
            # Keep file + function, strip line number variations
            parts = stripped.split(",")
            if len(parts) >= 3:
                lines.append(f"{parts[0].strip()},{parts[2].strip()}")
            else:
                lines.append(stripped)
        elif stripped.startswith("in ") or stripped.startswith("raise "):
            lines.append(stripped)
    normalized = "\n".join(lines)
    return hashlib.sha256(normalized.encode()).hexdigest()[:12]


def extract_error_info(record: logging.LogRecord) -> Optional[dict]:
    """Extract structured error info from a log record with exception."""
    if not record.exc_info or record.exc_info[0] is None:
        return None

    exc_type, exc_value, exc_tb = record.exc_info
    type_name = exc_type.__name__ if exc_type else "Unknown"
    message = str(exc_value) if exc_value else ""

    # Get traceback text
    tb_text = ""
    if exc_tb:
        tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))

    # Extract location from the innermost frame
    filename = record.pathname or ""
    func_name = record.funcName or ""
    if exc_tb:
        # Walk to the deepest frame for the actual error location
        tb_frame = exc_tb
        while tb_frame.tb_next:
            tb_frame = tb_frame.tb_next
        filename = tb_frame.tb_frame.f_code.co_filename
        func_name = tb_frame.tb_frame.f_code.co_name

    fingerprint = compute_error_fingerprint(type_name, filename, func_name)
    stack_hash = compute_stack_hash(tb_text) if tb_text else ""

    return {
        "type": type_name,
        "message": redact_log_secrets(message)[:500],  # Scrub secrets & truncate long error messages
        "fingerprint": fingerprint,
        "stack_hash": stack_hash,
        "traceback": redact_log_secrets(tb_text)[:5000] if tb_text else "",  # Scrub & truncate massive traces
    }


# ─────────────────────────────────────────────
# Log Relay Handler
# ─────────────────────────────────────────────

# At shutdown the lines still queued are sent for at most this long.
SHUTDOWN_DRAIN_SECONDS = 5.0


class LogRelayHandler(logging.Handler):
    """Async logging handler that batches and ships structured logs to log-relay.

    Auto-captures ContextVars set by middleware + error fingerprints.
    Uses a background thread with a queue — never blocks the caller. A full batch is
    followed by the next one at once, so a burst is shipped as fast as the relay takes it.
    A line that finds the queue full is dropped, and the relay is told how many were.
    Gracefully degrades if log-relay is unreachable (logs to stderr).
    """

    def __init__(
        self,
        url: str = LOG_RELAY_URL,
        service: str = SERVICE_NAME,
        environment: str = ENVIRONMENT,
        batch_size: int = BATCH_SIZE,
        flush_interval: float = FLUSH_INTERVAL,
    ):
        super().__init__()
        self.url = url
        self.service = service
        self.environment = environment
        self.batch_size = batch_size
        self.flush_interval = flush_interval

        self._queue: queue.Queue = queue.Queue(maxsize=10000)
        self._shutdown = threading.Event()
        self._consecutive_failures = 0
        # Lines the full queue refused (written by emit) and how many of them the relay has
        # been told about (written by the flusher): two counters, so neither needs a lock.
        self._dropped = 0
        self._dropped_reported = 0
        self._thread = threading.Thread(
            target=self._flush_loop,
            name="log-relay-flusher",
            daemon=True,
        )
        self._thread.start()

    def emit(self, record: logging.LogRecord):
        try:
            entry = self._format_entry(record)
            self._queue.put_nowait(entry)
        except queue.Full:
            self._dropped += 1  # better than blocking the app; reported with the next batch

    def _format_entry(self, record: logging.LogRecord) -> dict:
        # Build context from ContextVars (auto-captured from middleware)
        context = {}
        for var_name, ctx_var in _CONTEXT_VARS.items():
            val = ctx_var.get("")
            if val:
                # A request path never leaves with a file hash or a key in it (PRD-264 FR-17, #1659).
                raw_val = logged_path() if var_name == "path" else val
                context[var_name] = redact_context_value(var_name, str(raw_val))

        # Override with explicit extra fields (extra={} takes precedence)
        for key in _EXTRA_FIELDS:
            val = getattr(record, key, None)
            if val is not None:
                context[key] = redact_context_value(key, str(val))

        # Capture any non-standard extra fields
        standard_attrs = _STANDARD_RECORD_ATTRS
        for key, val in record.__dict__.items():
            if (
                key not in standard_attrs
                and key not in context
                and not key.startswith("_")
            ):
                context[key] = redact_context_value(key, str(val))

        # Module info — always included
        context["module"] = record.module
        context["function"] = record.funcName
        context["lineno"] = record.lineno
        context["logger"] = record.name

        # Error info — auto-fingerprinted
        error = extract_error_info(record)

        raw_message = self.format(record) if self.formatter else record.getMessage()

        # Build the structured entry
        entry = {
            "service": self.service,
            "level": record.levelname.lower(),
            "message": redact_log_secrets(raw_message),
            "timestamp": record.created,
            "context": context,
        }

        if error:
            entry["error"] = error

        # Metrics context (if present)
        metrics = {}
        for metric_key in ("duration_ms", "tokens_in", "tokens_out", "cost"):
            val = getattr(record, metric_key, None)
            if val is not None:
                metrics[metric_key] = val
        if context.get("duration_ms"):
            metrics["duration_ms"] = int(context.pop("duration_ms"))
        if metrics:
            entry["metrics"] = metrics

        return entry

    def _flush_loop(self):
        while not self._shutdown.is_set():
            batch = self._drain_queue()
            shipped = bool(batch) and self._ship(batch)
            if shipped and len(batch) >= self.batch_size:
                continue  # more lines are probably waiting
            self._shutdown.wait(timeout=self.flush_interval)

        # Final flush on shutdown
        deadline = time.monotonic() + SHUTDOWN_DRAIN_SECONDS
        while time.monotonic() < deadline:
            batch = self._drain_queue()
            if not batch or not self._ship(batch):
                break

    def _ship(self, batch: list) -> bool:
        """Send ``batch``, with a line that says how many lines were dropped since the last one."""
        dropped = self._dropped - self._dropped_reported
        if not dropped:
            return self._send_batch(batch)
        sent = self._send_batch([*batch, self._dropped_entry(dropped)])
        if sent:
            self._dropped_reported += dropped
        return sent

    def _dropped_entry(self, count: int) -> dict:
        return {
            "service": self.service,
            "level": "warning",
            "message": f"{count} log lines were dropped: the log relay queue was full",
            "timestamp": time.time(),
            "context": {"logger": __name__},
        }

    def _drain_queue(self) -> list:
        batch = []
        while len(batch) < self.batch_size:
            try:
                batch.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return batch

    def _send_batch(self, batch: list) -> bool:
        """POST ``batch`` to the relay; True when the relay took it."""
        from urllib.request import Request, urlopen
        from urllib.error import URLError

        payload = json.dumps(batch).encode("utf-8")
        req = Request(
            self.url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(req, timeout=5) as resp:
                if resp.status < 400:
                    self._consecutive_failures = 0
                    return True
        except (URLError, OSError, TimeoutError):
            pass

        self._consecutive_failures += 1
        if self._consecutive_failures <= 3:
            print(
                f"[log-relay] Failed to send {len(batch)} entries to {self.url} "
                f"(attempt {self._consecutive_failures})",
                file=sys.stderr,
            )
        return False

    def close(self):
        self._shutdown.set()
        self._thread.join(timeout=SHUTDOWN_DRAIN_SECONDS)
        super().close()


# ─────────────────────────────────────────────
# ContextVar → extra field mapping
# ─────────────────────────────────────────────

_CONTEXT_VARS = {
    "request_id": request_id_var,
    "correlation_id": correlation_id_var,
    "workspace_id": workspace_id_var,
    "user_id": user_id_var,
    "agent_id": agent_id_var,
    "workflow_id": workflow_id_var,
    "run_id": run_id_var,
    "tenant_id": tenant_id_var,
    "method": http_method_var,
    "path": http_path_var,
}

_EXTRA_FIELDS = frozenset({
    "request_id", "correlation_id", "workspace_id", "user_id",
    "agent_id", "workflow_id", "run_id", "tenant_id",
    "method", "path", "task_id", "trace_id", "duration_ms",
    "tokens_in", "tokens_out", "cost", "model",
})

# Cache standard LogRecord attributes to avoid re-creating every time
_STANDARD_RECORD_ATTRS = frozenset(
    logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys()
)


def logged_path() -> str:
    """The request's path as a log line carries it (#1659): the route template it was routed to
    (``/api/webhooks/ws/{workspace_key}``), so no path value is on the line; before routing, or
    when no route matched, the path with a webhook's key and a file hash collapsed."""
    from core.route_tree import route_template

    scope = http_scope_var.get()
    template = route_template(scope) if scope is not None else None
    return template or redact_path(http_path_var.get(""))


def request_log_fields() -> dict:
    """The request's own fields for a JSON line (PRD-282 US-301), from the context the
    request middleware sets (``core.monitoring.request_context``): its id, workspace,
    method and path (its route template, :func:`logged_path`), and the trace and span ids
    while a sampled span is current (PRD-256 O5). Each is empty when there is none."""
    from core.observability.otel import current_trace_ids

    trace_id, span_id = current_trace_ids()
    return {
        "request_id": request_id_var.get(""),
        "workspace_id": workspace_id_var.get(""),
        "method": http_method_var.get(""),
        "path": logged_path(),
        "trace_id": trace_id,
        "span_id": span_id,
    }


# ─────────────────────────────────────────────
# Setup Function
# ─────────────────────────────────────────────

# PRD-282: credential handling is not debug-logged. Loggers under this name stay at INFO or
# above, whatever LOG_LEVEL says.
CREDENTIALS_LOGGER = "core.credentials"

# The console's text line before main.py's request-context format replaces it
# (core.utils.logging_adapter.install_request_context_logging).
TEXT_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# The mark ``setup_logging`` puts on each root handler it creates: ``apply_log_level`` moves only those. A
# handler someone else added keeps its own level (core.seeds.fingerprint.ErrorWatch counts ERROR records;
# lowered, it would count INFO lines as errors).
OWN_HANDLER_MARK = "automatos_follows_log_level"


def _own(handler: logging.Handler) -> logging.Handler:
    """``handler``, marked as one ``setup_logging`` created."""
    setattr(handler, OWN_HANDLER_MARK, True)
    return handler


class _ScrubbingTextFormatter(logging.Formatter):
    """Text formatter wrapper that scrubs secrets from rendered messages and tracebacks."""

    def format(self, record: logging.LogRecord) -> str:
        return redact_log_secrets(super().format(record))


class _ScrubbingJsonLineFormatter(JsonLineFormatter):
    """JsonLineFormatter subclass that scrubs secrets from message and exception fields."""

    def format(self, record: logging.LogRecord) -> str:
        raw = super().format(record)
        try:
            payload = json.loads(raw)
        except ValueError:
            return redact_log_secrets(raw)
        if isinstance(payload.get("message"), str):
            payload["message"] = redact_log_secrets(payload["message"])
        if isinstance(payload.get(EXCEPTION_FIELD), str):
            payload[EXCEPTION_FIELD] = redact_log_secrets(payload[EXCEPTION_FIELD])
        return json.dumps(payload, default=str)


def _console_formatter(service: str, log_format: str) -> logging.Formatter:
    if log_format == log_settings.LOG_FORMAT_JSON:
        return _ScrubbingJsonLineFormatter(service, config.AUTOMATOS_VERSION, request_log_fields)
    return _ScrubbingTextFormatter(TEXT_FORMAT)


def _resolve_startup_logging(
    log_format: Optional[str], level: Optional[int]
) -> tuple[int, str, list[str]]:
    """Resolve effective startup level, format, and warnings (enforcing #1659 edition guard)."""
    format_raw = config.LOG_FORMAT if log_format is None else log_format
    warnings = list(log_settings.unusable(format_raw, config.LOG_LEVEL if level is None else None))
    if level is None:
        level, debug_warning = log_settings.effective_log_level(
            config.LOG_LEVEL,
            edition=editions.current_name(),
            allow_debug=config.ALLOW_DEBUG_LOGS,
        )
        if debug_warning:
            warnings.append(debug_warning)
    return level, log_settings.log_format(format_raw), warnings


def setup_logging(
    service: str,
    level: Optional[int] = None,
    relay_url: Optional[str] = None,
    environment: Optional[str] = None,
    enable_relay: Optional[bool] = None,
    log_format: Optional[str] = None,
) -> logging.Logger:
    """Configure Python logging with both console and log-relay output.

    Args:
        service: Service name (e.g. "automatos-backend", "workspace-worker")
        level: Logging level (default: LOG_LEVEL, INFO when unset)
        relay_url: Override LOG_RELAY_URL env var
        environment: Override ENVIRONMENT env var
        enable_relay: Override LOG_RELAY_ENABLED env var
        log_format: ``text`` or ``json`` (default: LOG_FORMAT, text when unset)

    A LOG_LEVEL or LOG_FORMAT that logging cannot use (PRD-282 US-301) never stops start-up:
    the default is used (INFO, text) and one warning names the setting and what it may be.
    uvicorn's own loggers take the level too. The log-relay handler is the same in both formats.

    Returns:
        Root logger (already configured)
    """
    level, resolved_format, warnings = _resolve_startup_logging(log_format, level)
    console_formatter = _console_formatter(service, resolved_format)
    root = logging.getLogger()
    root.setLevel(level)
    logging.getLogger(CREDENTIALS_LOGGER).setLevel(max(level, logging.INFO))

    # httpx logs every request line at INFO, URL included, and some URLs carry a
    # secret in the path: python-telegram-bot polls
    # https://api.telegram.org/bot<token>/getUpdates. After #783 enabled the
    # Telegram driver, the bot token reached the console and log-relay (Loki) on
    # every poll (prod, 23 Sep). The request lines are noise; warnings still show.
    # openai 3.x sends through httpx's fork, httpx2 (with httpcore2), which logs
    # the same request line under its own name: every model call's URL (#1051).
    # urllib3 (requests) logs a redirect's full URL at INFO, so it is held too.
    # The levels skip the work; RequestLogGuard on the handlers is what holds (#1178).
    for noisy in (*REQUEST_LIBRARIES, SCHEDULED_RUNS_LOGGER):
        logging.getLogger(noisy).setLevel(max(level, logging.WARNING))

    # Console handler (always present)
    if not any(isinstance(h, logging.StreamHandler) for h in root.handlers):
        console = _own(logging.StreamHandler())
        console.setLevel(level)
        console.setFormatter(console_formatter)
        root.addHandler(console)

    # Log-relay handler (ships to Loki via log-relay)
    should_enable = enable_relay if enable_relay is not None else LOG_RELAY_ENABLED
    if should_enable:
        relay = _own(LogRelayHandler(
            url=relay_url or LOG_RELAY_URL,
            service=service,
            environment=environment or ENVIRONMENT,
        ))
        relay.setLevel(level)
        root.addHandler(relay)

    # uvicorn's own handlers: the same JSON line, or the text access line with the request id.
    json_formatter = console_formatter if isinstance(console_formatter, JsonLineFormatter) else None
    format_server_lines(json_formatter, request_id_var.get)
    level_server_lines(level)
    guard_request_logs()
    guard_access_log_digests()   # PRD-264 FR-17: no checked file hash in the access log
    for warning in warnings:
        logging.getLogger(__name__).warning(warning)
    return root


def apply_log_level(level: str) -> bool:
    """Put the root logger, the root handlers ``setup_logging`` created and uvicorn's loggers at ``level`` (a
    level name, any case), and change nothing else.

    A root handler someone else added keeps its level (``OWN_HANDLER_MARK``). The format, the formatters and
    the floors ``setup_logging`` gave the HTTP libraries, the scheduler's runs and the credential loggers
    stay as they are. A name logging cannot use is refused: one warning (never the value), the level stays
    as it was, and the answer is False.
    """
    name = level.strip().upper() if isinstance(level, str) else ""
    if name not in log_settings.LOG_LEVELS:
        logging.getLogger(__name__).warning(
            "The log level was not changed: it must be one of %s.", ", ".join(log_settings.LOG_LEVELS))
        return False
    value, debug_warning = log_settings.effective_log_level(
        name,
        edition=editions.current_name(),
        allow_debug=config.ALLOW_DEBUG_LOGS,
    )
    if debug_warning:
        logging.getLogger(__name__).warning(debug_warning)
        name = log_settings.DEFAULT_LOG_LEVEL
    root = logging.getLogger()
    root.setLevel(value)
    for handler in root.handlers:
        if getattr(handler, OWN_HANDLER_MARK, False):
            handler.setLevel(value)
    level_server_lines(value)
    logging.getLogger(__name__).info("The log level is now %s.", name)
    return True
