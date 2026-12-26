"""
Automatos Shared Log Relay — Lightweight Observability for All Services
=======================================================================

Self-contained logging handler that ships structured JSON logs to the
Automatos log-relay service (→ Loki → Grafana). Zero external dependencies
— uses only Python stdlib.

Drop into any service:

    from automatos_logging import setup_logging
    setup_logging(service="my-service")

    import logging
    logger = logging.getLogger(__name__)
    logger.info("It works", extra={"workspace_id": "abc"})

Env vars:
    LOG_RELAY_URL       - Default: http://log-relay.railway.internal:8080/push
    LOG_RELAY_ENABLED   - Default: true
    SERVICE_NAME        - Fallback service name
    ENVIRONMENT         - Default: from RAILWAY_ENVIRONMENT or "development"
    LOG_LEVEL           - Default: INFO (PRD-282: read by worker_config, checked by log_settings)
    LOG_FORMAT          - Default: text; json writes one JSON record per line (PRD-282 US-302)
    LOG_RELAY_BATCH_SIZE    - Default: 50
    LOG_RELAY_FLUSH_INTERVAL - Default: 2.0 (seconds)
"""

import hashlib
import json
import logging
import os
import queue
import re
import sys
import threading
import time
import traceback
from typing import Optional

import log_settings
import worker_config
from json_log_format import EXCEPTION_FIELD, JsonLineFormatter
from worker_log_context import TextLineFormatter, request_log_fields

_REDACTED = "[REDACTED]"
_SECRET_VALUE_RE = (
    re.compile(r"-----BEGIN [A-Z0-9 ]{0,32}PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z0-9 ]{0,32}PRIVATE KEY-----|$)"),
    re.compile(r"\b(?:ak_srv|ak_pub|amd|ams|gtok|amw)_[A-Za-z0-9._-]{8,}\b"),
    re.compile(r"\b(?:sk|pk)_(?:live|test)_[A-Za-z0-9]{12,}\b"),
    re.compile(r"\bsk-(?:ant-|proj-|or-v1-)?[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}(?![A-Za-z0-9_-])"),
)
_SECRET_GROUP_RE = (
    re.compile(r"(?i)((?:proxy-)?authorization['\"]?\s{0,8}[:=]\s{0,8}['\"]?(?:bearer|basic|token)\s{1,8})[^\s\"',;}]+"),
    re.compile(r"(?i)(\bbearer\s{1,8})[A-Za-z0-9._~+/=-]{12,}"),
    re.compile(r"(?i)((?:set-)?cookie['\"]?\s{0,8}[:=]\s{0,8}['\"]?)[^\r\n\"',}]+"),
    re.compile(r"(?i)((?:x-api-key|x-automatos-[a-z-]{1,40})['\"]?\s{0,8}[:=]\s{0,8}['\"]?)[^\s\"',;}]+"),
    re.compile(r"(?i)(/bot\d{1,20}:)[^/\s\"']+"),
    re.compile(r"(?i)((?<![a-z0-9+.-])[a-z][a-z0-9+.-]{0,24}://[^/\s:@]{0,128}:)[^/\s@]{1,2048}(?=@)"),
    re.compile(
        r'(?i)((?<![A-Za-z0-9_.-])(?:[A-Za-z0-9_.-]{0,64}[_.-])?'
        r'(?:password|passwd|client_secret|api[_-]?key|access[_-]?token|refresh[_-]?token|'
        r'auth[_-]?token|id[_-]?token|session[_-]?token|private[_-]?key|encryption[_-]?key|'
        r'signing[_-]?key|webhook[_-]?secret|runner[_-]?token|internal[_-]?token|secret|token)'
        r'["\']?\s{0,8}[:=]\s{0,8}")'
        r'(?:[^"\\\r\n]|\\.){1,4096}(?=")'
    ),
    re.compile(
        r"(?i)((?<![A-Za-z0-9_.-])(?:[A-Za-z0-9_.-]{0,64}[_.-])?"
        r"(?:password|passwd|client_secret|api[_-]?key|access[_-]?token|refresh[_-]?token|"
        r"auth[_-]?token|id[_-]?token|session[_-]?token|private[_-]?key|encryption[_-]?key|"
        r"signing[_-]?key|webhook[_-]?secret|runner[_-]?token|internal[_-]?token|secret|token)"
        r"[\"']?\s{0,8}[:=]\s{0,8}')"
        r"(?:[^'\\\r\n]|\\.){1,4096}(?=')"
    ),
    re.compile(
        r'(?i)((?<![A-Za-z0-9_.-])(?:[A-Za-z0-9_.-]{0,64}[_.-])?'
        r'(?:password|passwd|client_secret|api[_-]?key|access[_-]?token|refresh[_-]?token|'
        r'auth[_-]?token|id[_-]?token|session[_-]?token|private[_-]?key|encryption[_-]?key|'
        r'signing[_-]?key|webhook[_-]?secret|runner[_-]?token|internal[_-]?token|secret|token)'
        r'["\']?\s{0,8}[:=]\s{0,8})(?!["\'])'
        r'[^\s"\'&;,)}]+'
    ),
)
_SAFE_CONTEXT_KEYS = frozenset({
    "module", "function", "lineno", "logger", "method",
    "request_id", "correlation_id", "workspace_id", "user_id",
    "agent_id", "workflow_id", "run_id", "tenant_id", "task_id", "trace_id", "job_id",
    "tokens_in", "tokens_out", "prompt_tokens", "completion_tokens",
    "total_tokens", "max_tokens", "token_count",
})
_SENSITIVE_KEY_TOKENS = (
    "secret", "password", "passwd", "token", "api_key", "private_key",
    "encryption_key", "signing_key", "authorization", "cookie",
)


def redact_log_secrets(text: str) -> str:
    """Scrub known credential/token shapes before log shipping or console output."""
    if not text:
        return text
    cleaned = text
    for pat in _SECRET_VALUE_RE:
        cleaned = pat.sub(_REDACTED, cleaned)
    for pat in _SECRET_GROUP_RE:
        cleaned = pat.sub(r"\1" + _REDACTED, cleaned)
    return cleaned


def _redact_context_value(key: str, value: str) -> str:
    if key in _SAFE_CONTEXT_KEYS:
        return value
    normalized = key.lower().replace("-", "_")
    if any(tok in normalized for tok in _SENSITIVE_KEY_TOKENS):
        return _REDACTED
    return redact_log_secrets(value)


# ---------------------------------------------------------------------------
# Configuration (all from env — no config.py dependency)
# ---------------------------------------------------------------------------

LOG_RELAY_URL = os.environ.get(
    "LOG_RELAY_URL", "http://log-relay.railway.internal:8080/push"
)
LOG_RELAY_ENABLED = os.environ.get("LOG_RELAY_ENABLED", "true").lower() == "true"
SERVICE_NAME = os.environ.get("SERVICE_NAME", "unknown")
ENVIRONMENT = os.environ.get(
    "ENVIRONMENT", os.environ.get("RAILWAY_ENVIRONMENT", "development")
)
BATCH_SIZE = int(os.environ.get("LOG_RELAY_BATCH_SIZE", "50"))
FLUSH_INTERVAL = float(os.environ.get("LOG_RELAY_FLUSH_INTERVAL", "2.0"))


# ---------------------------------------------------------------------------
# Error Fingerprinting
# ---------------------------------------------------------------------------

def _error_fingerprint(exc_type: str, filename: str, func_name: str) -> str:
    """Stable fingerprint: same exception in same function = same hash."""
    raw = f"{exc_type}:{filename}:{func_name}"
    return hashlib.sha256(raw.encode()).hexdigest()[:12]


def _stack_hash(tb_text: str) -> str:
    """Hash of normalized traceback frames for deduplication."""
    lines = []
    for line in tb_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("File "):
            parts = stripped.split(",")
            if len(parts) >= 3:
                lines.append(f"{parts[0].strip()},{parts[2].strip()}")
            else:
                lines.append(stripped)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()[:12]


def _extract_error(record: logging.LogRecord) -> Optional[dict]:
    """Extract structured error info from a log record with exception."""
    if not record.exc_info or record.exc_info[0] is None:
        return None

    exc_type, exc_value, exc_tb = record.exc_info
    type_name = exc_type.__name__ if exc_type else "Unknown"
    message = str(exc_value) if exc_value else ""

    tb_text = ""
    if exc_tb:
        tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))

    filename = record.pathname or ""
    func_name = record.funcName or ""
    if exc_tb:
        tb_frame = exc_tb
        while tb_frame.tb_next:
            tb_frame = tb_frame.tb_next
        filename = tb_frame.tb_frame.f_code.co_filename
        func_name = tb_frame.tb_frame.f_code.co_name

    return {
        "type": type_name,
        "message": redact_log_secrets(message)[:500],
        "fingerprint": _error_fingerprint(type_name, filename, func_name),
        "stack_hash": _stack_hash(tb_text) if tb_text else "",
        "traceback": redact_log_secrets(tb_text)[:5000] if tb_text else "",
    }


# ---------------------------------------------------------------------------
# Extra fields we capture from log records
# ---------------------------------------------------------------------------

_KNOWN_EXTRA = frozenset({
    "request_id", "correlation_id", "workspace_id", "user_id",
    "agent_id", "workflow_id", "run_id", "tenant_id",
    "method", "path", "task_id", "trace_id", "duration_ms",
    "tokens_in", "tokens_out", "cost", "model", "job_id",
})

# Cache standard LogRecord attrs to detect custom extras
_STANDARD_ATTRS = frozenset(
    logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys()
)


# ---------------------------------------------------------------------------
# Log Relay Handler
# ---------------------------------------------------------------------------

# At shutdown the lines still queued are sent for at most this long.
SHUTDOWN_DRAIN_SECONDS = 5.0


class LogRelayHandler(logging.Handler):
    """Async batched handler that ships structured logs to log-relay → Loki.

    Uses a background daemon thread with a queue — never blocks the caller. A full batch
    is followed by the next one at once, so a burst is shipped as fast as the relay takes it.
    A line that finds the queue full is dropped, and the relay is told how many were.
    Gracefully degrades if log-relay is unreachable.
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

        self._queue: queue.Queue = queue.Queue(maxsize=10_000)
        self._shutdown = threading.Event()
        self._consecutive_failures = 0
        # Lines the full queue refused (written by emit) and how many of them the relay has
        # been told about (written by the flusher): two counters, so neither needs a lock.
        self._dropped = 0
        self._dropped_reported = 0
        self._thread = threading.Thread(
            target=self._flush_loop, name="log-relay-flusher", daemon=True
        )
        self._thread.start()

    def emit(self, record: logging.LogRecord):
        try:
            self._queue.put_nowait(self._format_entry(record))
        except queue.Full:
            self._dropped += 1  # never block the app; reported with the next batch

    def _format_entry(self, record: logging.LogRecord) -> dict:
        context = {
            "module": record.module,
            "function": record.funcName,
            "lineno": record.lineno,
            "logger": record.name,
        }

        # Capture known extra fields + any custom extras (scrubbed for secrets)
        for key, val in record.__dict__.items():
            if key in _KNOWN_EXTRA:
                context[key] = _redact_context_value(key, str(val))
            elif key not in _STANDARD_ATTRS and not key.startswith("_"):
                context[key] = _redact_context_value(key, str(val))

        error = _extract_error(record)
        raw_message = self.format(record) if self.formatter else record.getMessage()

        entry = {
            "service": self.service,
            "level": record.levelname.lower(),
            "message": redact_log_secrets(raw_message),
            "timestamp": record.created,
            "context": context,
        }
        if error:
            entry["error"] = error

        # Metrics context
        metrics = {}
        for k in ("duration_ms", "tokens_in", "tokens_out", "cost"):
            val = getattr(record, k, None)
            if val is not None:
                metrics[k] = val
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
            # stderr, not logging: this handler is part of logging, and must not log itself.
            sys.stderr.write(
                f"[log-relay] Failed to send {len(batch)} entries to {self.url} "
                f"(attempt {self._consecutive_failures})\n"
            )
        return False

    def close(self):
        self._shutdown.set()
        self._thread.join(timeout=SHUTDOWN_DRAIN_SECONDS)
        super().close()


# ---------------------------------------------------------------------------
# Setup Function
# ---------------------------------------------------------------------------

class _ScrubbingTextFormatter(TextLineFormatter):
    """TextLineFormatter subclass that scrubs secrets from rendered console lines."""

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
    """The console's line: scrubbed text, or (PRD-282 US-302) scrubbed JSON with the API's fields."""
    if log_format == log_settings.LOG_FORMAT_JSON:
        return _ScrubbingJsonLineFormatter(service, worker_config.automatos_version(), request_log_fields)
    return _ScrubbingTextFormatter()


def _resolve_startup_logging(level: Optional[int]) -> tuple[int, str, list[str]]:
    """Resolve effective startup level, format, and warnings (enforcing #1659 edition guard)."""
    format_raw, level_raw = worker_config.log_format_setting(), worker_config.log_level_setting()
    warnings = list(log_settings.unusable(format_raw, level_raw if level is None else None))
    if level is None:
        level, debug_warning = log_settings.effective_log_level(
            level_raw,
            edition=worker_config.auth_edition_setting(),
            allow_debug=worker_config.allow_debug_logs_setting(),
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
) -> logging.Logger:
    """Configure logging with console + log-relay output.

    Args:
        service: Service name (e.g. "workspace-worker", "mem0-server")
        level: Log level (default from LOG_LEVEL, or INFO; for a value it cannot use, INFO and a warning)
        relay_url: Override LOG_RELAY_URL
        environment: Override ENVIRONMENT
        enable_relay: Override LOG_RELAY_ENABLED

    Returns:
        Root logger
    """
    level, log_format, warnings = _resolve_startup_logging(level)

    root = logging.getLogger()
    root.setLevel(level)

    # httpx logs every request line at INFO, URL included, and a URL can carry a
    # secret in its path (Telegram's bot<token>, Discord webhooks). Hold httpx
    # and httpcore at WARNING, as the backend does (orchestrator/core/monitoring/
    # automatos_logging.py, 23 Sep), and their forks httpx2 and httpcore2, which
    # openai 3.x sends through and which log the same request line (#1051).
    # urllib3 logs a redirect's full URL at INFO, so it is held too.
    for noisy in ("httpx", "httpcore", "httpx2", "httpcore2", "urllib3"):
        logging.getLogger(noisy).setLevel(max(level, logging.WARNING))

    # Console handler (always)
    if not any(isinstance(h, logging.StreamHandler) for h in root.handlers):
        console = logging.StreamHandler()
        console.setLevel(level)
        console.setFormatter(_console_formatter(service, log_format))
        root.addHandler(console)

    # Log-relay handler (ships to Loki)
    should_enable = enable_relay if enable_relay is not None else LOG_RELAY_ENABLED
    if should_enable:
        relay = LogRelayHandler(
            url=relay_url or LOG_RELAY_URL,
            service=service,
            environment=environment or ENVIRONMENT,
        )
        relay.setLevel(level)
        root.addHandler(relay)
        # Log that we're connected (goes to console only since relay just started)
        logging.getLogger(service).info(
            "Log relay enabled → %s", relay_url or LOG_RELAY_URL
        )

    # PRD-282: a LOG_FORMAT or LOG_LEVEL it cannot use is the default, and says so once.
    for warning in warnings:
        logging.getLogger(service).warning(warning)
    return root
