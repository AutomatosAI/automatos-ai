"""
Worker-local config seam (PRD-203 C·S8)
=======================================

The workspace-worker is a self-contained image (``COPY . .`` / ``PYTHONPATH=/app``)
— at runtime it has NO access to the orchestrator's ``config.py``. This module
centralises the worker's environment reads so call sites never do ``os.getenv``
inline (mirrors the orchestrator's config discipline).

Named ``worker_config`` — deliberately NOT ``config`` — so it can never collide
with the orchestrator's ``config.py`` that ``main.py`` transiently places on
``sys.path`` (``sys.path.insert(0, "../../orchestrator")``).
"""

from __future__ import annotations

import os
import ssl
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional

import log_settings

# Workspace mount root inside the worker container (PRD-233 S1). Compose
# bind-mounts the host directory ``${AUTOMATOS_WORKSPACE_DIR:-./workspaces}``
# here; Railway mounts its persistent volume here. Per-workspace roots are
# ``workspace_root() / <workspace_id>`` (``WorkspaceManager.root``) — the
# boundary every canvas tool call is re-bound against (canvas_confinement).
WORKSPACE_ROOT_ENV = "WORKSPACE_VOLUME_PATH"
DEFAULT_WORKSPACE_ROOT = "/workspaces"


def model_auth_env() -> Dict[str, str]:
    """The model credential for the headless Claude Agent SDK subprocess.

    Returns the subset of ``{CLAUDE_CODE_OAUTH_TOKEN, ANTHROPIC_API_KEY}`` that is
    actually set — merged into ``ClaudeAgentOptions.env`` by ``start_session`` so
    the SDK subprocess is authenticated. An OAuth token (subscription) is
    preferred when both are present; either alone is sufficient.

    Empty dict → no credential configured. ``start_session`` treats that as a
    fail-fast condition on the real SDK path (never a silent idle).
    """
    env: Dict[str, str] = {}
    token = os.environ.get("CLAUDE_CODE_OAUTH_TOKEN", "").strip()
    if token:
        env["CLAUDE_CODE_OAUTH_TOKEN"] = token
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if key:
        env["ANTHROPIC_API_KEY"] = key
    return env


# The coding agent's environment. The Claude Agent SDK starts the CLI with the worker's own
# environment, with ``ClaudeAgentOptions.env`` laid over it, and every command the agent runs
# inherits the result. The worker holds the install's database and Redis addresses, its token
# for the API and its cloud role, none of which the agent needs. So every variable the worker
# holds is blanked for the agent, except these names and prefixes: what a CLI and its commands
# need to run (paths, locale, time zone, terminal, temp folders, proxies, CA bundles) and the
# CLI's own switches. The model credential is added back by ``model_auth_env``.
AGENT_ENV_KEPT_NAMES = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "PWD", "LANG", "LANGUAGE", "TZ", "TERM",
    "TMPDIR", "TMP", "TEMP",
    "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "NODE_EXTRA_CA_CERTS",
    "ANTHROPIC_BASE_URL",
})
AGENT_ENV_KEPT_PREFIXES = ("LC_", "DISABLE_")
# The CLI's own switches, except its credentials (``CLAUDE_CODE_OAUTH_TOKEN``, the OAuth refresh
# token, any later ``*_TOKEN``/``*_KEY``/``*_SECRET``): only ``model_auth_env`` passes a credential.
AGENT_ENV_CLI_PREFIX = "CLAUDE_CODE_"
AGENT_ENV_CLI_SECRET_SUFFIXES = ("_TOKEN", "_KEY", "_SECRET")


def _kept_for_agent(name: str) -> bool:
    """True when the coding agent may see the worker's own value of ``name``."""
    if name in AGENT_ENV_KEPT_NAMES or name.startswith(AGENT_ENV_KEPT_PREFIXES):
        return True
    return name.startswith(AGENT_ENV_CLI_PREFIX) and not name.endswith(AGENT_ENV_CLI_SECRET_SUFFIXES)


def agent_environment(inherited: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """What the coding agent's ``ClaudeAgentOptions.env`` lays over the worker's environment.

    Every variable in ``inherited`` (the worker's own environment by default) that the agent is
    not to see is set to the empty string. The SDK cannot drop a variable from the environment it
    passes on, only replace its value, so blanking is how one is withheld. The result never adds
    a value of its own: the caller adds ``CLAUDE_CONFIG_DIR`` and the model credential after it.
    """
    names = os.environ if inherited is None else inherited
    return {name: "" for name in names if not _kept_for_agent(name)}


def has_model_auth() -> bool:
    """True iff a model credential is configured for the SDK subprocess."""
    return bool(model_auth_env())


def workspace_root() -> Path:
    """The workspace mount root (``WORKSPACE_VOLUME_PATH``, default ``/workspaces``).

    Read at call time, not import time, so it always reflects the process
    environment. Blank/whitespace counts as unset: a relative root silently
    anchored to the process cwd is the one thing this must never return.
    """
    raw = os.environ.get(WORKSPACE_ROOT_ENV, "").strip()
    return Path(raw or DEFAULT_WORKSPACE_ROOT)


# The largest binary file the platform may write through /files/write a piece at a
# time (the Socials copies of approved pictures and videos, executor._write_chunk).
MAX_BINARY_WRITE_ENV = "WORKER_MAX_BINARY_WRITE_BYTES"
DEFAULT_MAX_BINARY_WRITE_BYTES = 500 * 1024 * 1024


def max_binary_write_bytes() -> int:
    """The cap on one binary file written in pieces (``WORKER_MAX_BINARY_WRITE_BYTES``)."""
    raw = os.environ.get(MAX_BINARY_WRITE_ENV, "").strip()
    return int(raw) if raw.isdigit() else DEFAULT_MAX_BINARY_WRITE_BYTES


# The internal HTTP server (worker_http.py): the shared secret the platform sends in
# ``X-Internal-Token``. Empty is permitted only on local development installs; on
# multi-tenant/hosted editions (saas, enterprise) or production/staging environments,
# an empty token fails closed (401).
INTERNAL_TOKEN_ENV = "WORKER_INTERNAL_TOKEN"
AUTH_EDITION_ENV = "AUTH_EDITION"
ENVIRONMENT_ENV = "ENVIRONMENT"
BIND_HOST_ENV = "WORKER_BIND_HOST"
DEFAULT_BIND_HOST = "0.0.0.0"
_FAIL_CLOSED_ENVIRONMENTS = frozenset({"production", "prod", "staging"})
_LOCAL_DEV_ENVIRONMENTS = frozenset({"development", "dev", "local", "test"})


def worker_internal_token() -> str:
    """``WORKER_INTERNAL_TOKEN`` stripped of whitespace; empty when unset."""
    return os.environ.get(INTERNAL_TOKEN_ENV, "").strip()


def worker_require_internal_token() -> bool:
    """True when missing ``WORKER_INTERNAL_TOKEN`` must fail closed (401).

    Allowlist-only fail-open: fails closed by default (including Enterprise Helm
    charts where neither ``AUTH_EDITION`` nor ``ENVIRONMENT`` is injected, Railway
    deploys, and any unrecognized ``ENVIRONMENT`` such as ``preprod``/``uat``).
    Only explicitly local/dev postures (``AUTH_EDITION=local`` with unset or
    dev/local/test ``ENVIRONMENT``, or unset edition with dev/local/test
    ``ENVIRONMENT``) may run without a shared token.
    """
    edition = os.environ.get(AUTH_EDITION_ENV, "").strip().lower()
    env = os.environ.get(ENVIRONMENT_ENV, "").strip().lower()
    if os.environ.get("RAILWAY_ENVIRONMENT", "").strip():
        return True
    if env in _FAIL_CLOSED_ENVIRONMENTS:
        return True
    if edition == "local" and (env == "" or env in _LOCAL_DEV_ENVIRONMENTS):
        return False
    if edition == "" and env in _LOCAL_DEV_ENVIRONMENTS:
        return False
    return True


def worker_bind_host() -> str:
    """``WORKER_BIND_HOST``, default ``0.0.0.0``."""
    return os.environ.get(BIND_HOST_ENV, DEFAULT_BIND_HOST)


# PRD-282 US-302: the log format and level, read as the text in the environment.
# log_settings.py (a copy of the platform's) checks both when logging starts, so a value
# it cannot use stops the worker, naming the setting and never the value.
LOG_FORMAT_ENV = "LOG_FORMAT"
LOG_LEVEL_ENV = "LOG_LEVEL"
ALLOW_DEBUG_LOGS_ENV = "ALLOW_DEBUG_LOGS"
# The version a JSON log line names (PRD-279): the platform's setting, under the same
# name and fallback (orchestrator/config.py). The worker's image is not built with it.
AUTOMATOS_VERSION_ENV = "AUTOMATOS_VERSION"
UNVERSIONED_BUILD = "dev"


def log_format_setting() -> str:
    """``LOG_FORMAT`` as set; empty when unset (``text``)."""
    return os.environ.get(LOG_FORMAT_ENV, "")


def log_level_setting() -> str:
    """``LOG_LEVEL`` as set; empty when unset (``INFO``)."""
    return os.environ.get(LOG_LEVEL_ENV, "")


def allow_debug_logs_setting() -> bool:
    """``ALLOW_DEBUG_LOGS``: explicit opt-in required to emit DEBUG logs outside ``local``."""
    return log_settings.is_truthy(os.environ.get(ALLOW_DEBUG_LOGS_ENV, "false"))


def auth_edition_setting() -> str:
    """``AUTH_EDITION`` for policy checks: mirrors ``worker_require_internal_token()`` precedence.

    ``RAILWAY_ENVIRONMENT`` and non-local ``ENVIRONMENT`` values always fail closed, even if
    ``AUTH_EDITION=local`` is set.
    """
    if os.environ.get("RAILWAY_ENVIRONMENT", "").strip():
        return "saas"
    edition = os.environ.get(AUTH_EDITION_ENV, "").strip().lower()
    env = os.environ.get(ENVIRONMENT_ENV, "").strip().lower()
    if edition in ("", "local"):
        if env in _LOCAL_DEV_ENVIRONMENTS or (edition == "local" and env == ""):
            return "local"
        return ""
    return edition


def automatos_version() -> str:
    """``AUTOMATOS_VERSION``, or ``dev`` when it is unset or blank."""
    return os.environ.get(AUTOMATOS_VERSION_ENV, "").strip() or UNVERSIONED_BUILD


# PRD-256 O2b (#847): OpenTelemetry traces (worker_otel.py), the same names and
# defaults as the platform's (orchestrator/config.py), and default OFF.
DEFAULT_OTEL_SERVICE_NAME = "automatos-workspace-worker"
DEFAULT_OTEL_ENDPOINT = "http://localhost:4318"
DEFAULT_OTEL_SAMPLER_RATIO = "1.0"


def otel_enabled() -> bool:
    """``OTEL_ENABLED``: traces for this worker's HTTP requests."""
    return os.environ.get("OTEL_ENABLED", "false").strip().lower() in ("true", "1", "yes", "on")


def otel_service_name() -> str:
    """``OTEL_SERVICE_NAME``, default ``automatos-workspace-worker``."""
    return os.environ.get("OTEL_SERVICE_NAME", "").strip() or DEFAULT_OTEL_SERVICE_NAME


def otel_endpoint() -> str:
    """``OTEL_EXPORTER_OTLP_ENDPOINT``: the collector's OTLP/HTTP base address."""
    return os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip() or DEFAULT_OTEL_ENDPOINT


def otel_headers() -> str:
    """``OTEL_EXPORTER_OTLP_HEADERS`` (``key=value,key2=value2``, URL-encoded values)."""
    return os.environ.get("OTEL_EXPORTER_OTLP_HEADERS", "")


def otel_sampler_ratio() -> str:
    """``OTEL_TRACES_SAMPLER_RATIO``, as text: parsed when tracing starts."""
    return os.environ.get("OTEL_TRACES_SAMPLER_RATIO", DEFAULT_OTEL_SAMPLER_RATIO)


# The platform's Postgres, for the worker's one write: a task's lifecycle in
# task_executions (task_executions_db.py). SQLAlchemy's driver form
# (postgresql+psycopg2://) is accepted; the write normalises it for libpq.
DATABASE_URL_ENV = "DATABASE_URL"


def database_url() -> str:
    """``DATABASE_URL``; empty when unset or blank."""
    return os.environ.get(DATABASE_URL_ENV, "").strip()


# PRD-278 W3: TLS on that connection, from the same two settings the platform reads
# (orchestrator/core/database/tls.py): libpq's sslmode, and the CA file a verify-ca or
# verify-full check uses, which must be a file (a PEM bundle) and is required with either.
# Both unset: no keyword is added, and the write connects as before.
DATABASE_SSLMODE_ENV = "DATABASE_SSLMODE"
DATABASE_SSLROOTCERT_ENV = "DATABASE_SSLROOTCERT"
DATABASE_SSLMODES = ("disable", "allow", "prefer", "require", "verify-ca", "verify-full")
DATABASE_CERTIFICATE_CHECKING_MODES = ("verify-ca", "verify-full")
# A mode that checks a certificate also turns off libpq's GSSAPI encryption, which libpq would
# otherwise use in preference to TLS whatever sslmode says, checking no certificate.
NO_GSS_ENCRYPTION = MappingProxyType({"gssencmode": "disable"})
_UNUSABLE_CA = f"{DATABASE_SSLROOTCERT_ENV} must name a readable file holding at least one PEM certificate"
_CA_REQUIRED = (
    f"{DATABASE_SSLMODE_ENV} verify-ca and verify-full need {DATABASE_SSLROOTCERT_ENV}: the path of a file "
    "holding the CA certificate(s) that signed the database server's certificate"
)


def _require_usable_ca(cafile: str) -> None:
    """Raise ValueError, naming the setting only, unless ``cafile`` loads at least one certificate."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    try:
        context.load_verify_locations(cafile=cafile)
    except OSError:  # ssl.SSLError included: missing, unreadable, or no certificate in it
        raise ValueError(_UNUSABLE_CA) from None
    if not context.cert_store_stats().get("x509"):
        raise ValueError(_UNUSABLE_CA)


def database_tls_params() -> Dict[str, str]:
    """psycopg2's ``sslmode`` and ``sslrootcert`` keywords from the two settings, checked.

    A mode that checks a certificate also gets ``NO_GSS_ENCRYPTION``, so that check is in force.
    Empty when neither is set. Raises ValueError, naming the setting and never the CA
    file's path, for a mode libpq doesn't know, a CA file without a mode that checks it, a
    mode that checks the certificate with no CA file, or a CA file that is missing,
    unreadable or holds no certificate.
    """
    mode = os.environ.get(DATABASE_SSLMODE_ENV, "").strip().lower()
    rootcert = os.environ.get(DATABASE_SSLROOTCERT_ENV, "").strip()
    if mode and mode not in DATABASE_SSLMODES:
        raise ValueError(f"{DATABASE_SSLMODE_ENV} must be one of {', '.join(DATABASE_SSLMODES)}; got {mode!r}")
    if rootcert and mode not in DATABASE_CERTIFICATE_CHECKING_MODES:
        raise ValueError(
            f"{DATABASE_SSLROOTCERT_ENV} is used only with {DATABASE_SSLMODE_ENV} verify-ca or verify-full"
        )
    if mode in DATABASE_CERTIFICATE_CHECKING_MODES and not rootcert:
        raise ValueError(_CA_REQUIRED)
    params: Dict[str, str] = {}
    if mode:
        params["sslmode"] = mode
    if rootcert:
        _require_usable_ca(rootcert)
        params["sslrootcert"] = rootcert
    if mode in DATABASE_CERTIFICATE_CHECKING_MODES:
        params.update(NO_GSS_ENCRYPTION)
    return params


# Optional per-workspace sandbox runner (services/sandbox-runner). Off unless
# SANDBOX_RUNNER_URL is set: with it unset, commands run on the worker exactly as
# before in every edition. The orchestrator's PRD-296 settings
# (SANDBOX_LOCAL_RUNNER_URL, SANDBOX_K8S_RUNNER_URL) never switch it on.
SANDBOX_RUNNER_URL_ENV = "SANDBOX_RUNNER_URL"
SANDBOX_RUNNER_TOKEN_ENV = "SANDBOX_RUNNER_TOKEN"
SANDBOX_WORKSPACE_IMAGE_ENV = "SANDBOX_WORKSPACE_IMAGE"
SANDBOX_EXEC_CPU_LIMIT_ENV = "SANDBOX_EXEC_CPU_LIMIT"
SANDBOX_EXEC_MEMORY_MB_ENV = "SANDBOX_EXEC_MEMORY_MB"
SANDBOX_EXEC_PIDS_LIMIT_ENV = "SANDBOX_EXEC_PIDS_LIMIT"
SANDBOX_EXEC_TTL_SECONDS_ENV = "SANDBOX_EXEC_TTL_SECONDS"
SANDBOX_GIT_TRANSFER_MAX_BYTES_ENV = "SANDBOX_GIT_TRANSFER_MAX_BYTES"
DEFAULT_SANDBOX_CPU_LIMIT = 2.0
DEFAULT_SANDBOX_MEMORY_MB = 2048
DEFAULT_SANDBOX_PIDS_LIMIT = 256
DEFAULT_SANDBOX_TTL_SECONDS = 3600
DEFAULT_SANDBOX_GIT_TRANSFER_MAX_BYTES = 512 * 1024 * 1024
# Workspace containers get no general egress: package installs need an image with
# the dependencies baked in or an internal mirror (PRD-296 decision D5).
SANDBOX_WORKSPACE_EGRESS_MODE = "proxy_only"
# Worker-only state kept beside the workspace directories, never inside one, so a
# workspace container (which mounts only <root>/<workspace_id>) cannot read it.
WORKER_PRIVATE_DIR_NAME = ".worker-private"


def sandbox_runner_url() -> str:
    """Base URL of the sandbox runner; empty means commands run on the worker."""
    return os.environ.get(SANDBOX_RUNNER_URL_ENV, "").strip().rstrip("/")


def sandbox_runner_enabled() -> bool:
    return bool(sandbox_runner_url())


def sandbox_runner_token() -> str:
    """Bearer token the worker presents to the sandbox runner."""
    return os.environ.get(SANDBOX_RUNNER_TOKEN_ENV, "").strip()


def sandbox_workspace_image() -> str:
    """Image for workspace containers; must be in the runner's SANDBOX_ALLOWED_IMAGES."""
    return os.environ.get(SANDBOX_WORKSPACE_IMAGE_ENV, "").strip()


def _env_positive_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw.isdigit() and int(raw) > 0 else default


def _env_positive_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    try:
        value = float(raw) if raw else default
    except ValueError:
        return default
    return value if value > 0 else default


def sandbox_exec_limits() -> Dict[str, Any]:
    """Resource limits requested for each workspace container (the runner clamps them)."""
    return {
        "cpu_limit": _env_positive_float(SANDBOX_EXEC_CPU_LIMIT_ENV, DEFAULT_SANDBOX_CPU_LIMIT),
        "memory_mb": _env_positive_int(SANDBOX_EXEC_MEMORY_MB_ENV, DEFAULT_SANDBOX_MEMORY_MB),
        "pids_limit": _env_positive_int(SANDBOX_EXEC_PIDS_LIMIT_ENV, DEFAULT_SANDBOX_PIDS_LIMIT),
        "ttl_seconds": _env_positive_int(SANDBOX_EXEC_TTL_SECONDS_ENV, DEFAULT_SANDBOX_TTL_SECONDS),
    }


def sandbox_git_transfer_max_bytes() -> int:
    """Largest git bundle the worker moves between a workspace container and its mirror."""
    return _env_positive_int(SANDBOX_GIT_TRANSFER_MAX_BYTES_ENV, DEFAULT_SANDBOX_GIT_TRANSFER_MAX_BYTES)


# PRD-282: the install's exact private endpoints, ``purpose=host:port`` comma-separated,
# the setting the orchestrator reads. The worker honours only ``git_proxy`` entries,
# for git remotes on the sandbox-runner path (sandbox_git_remote).
OUTBOUND_PRIVATE_ALLOW_ENV = "OUTBOUND_PRIVATE_ALLOW"


def outbound_private_allow() -> str:
    """``OUTBOUND_PRIVATE_ALLOW``; empty on the hosted edition, which never reaches private hosts."""
    if os.environ.get(AUTH_EDITION_ENV, "").strip().lower() == "saas":
        return ""
    if os.environ.get("RAILWAY_ENVIRONMENT", "").strip():
        return ""
    return os.environ.get(OUTBOUND_PRIVATE_ALLOW_ENV, "")
