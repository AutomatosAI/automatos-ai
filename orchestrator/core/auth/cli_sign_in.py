"""PRD-309 Wave 4 (D9): Automatos-brokered PKCE sign-in for ``automatos-cli``.

Validates strict RFC 8252 loopback callbacks (literal ``http://127.0.0.1:<1024..65535>/callback``
only — no ``localhost``, no IPv6, no non-callback paths) and RFC 7636 PKCE ``S256`` challenges,
and stores short-lived (120s), single-use, SHA-256-indexed authorization codes in Redis
(with atomic ``GETDEL`` consumption across replicas).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import re
import secrets
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlparse

from config import config
from core import editions
from core.auth.pairing import hash_secret

logger = logging.getLogger(__name__)

CLI_CODE_BYTES = 32
CLI_CODE_TTL_SECONDS = 120
CLI_CODE_PREFIX = "cli_auth_code:"
CHALLENGE_METHOD = "S256"
MIN_LOOPBACK_PORT = 1024
MAX_LOOPBACK_PORT = 65535
CALLBACK_PATH = "/callback"
_CHALLENGE_RE = re.compile(r"^[A-Za-z0-9_-]{43}$")
_VERIFIER_RE = re.compile(r"^[A-Za-z0-9._~-]{43,128}$")
_STATE_RE = re.compile(r"^[A-Za-z0-9._~-]{16,128}$")

# Process-local fallback ONLY when Redis is unavailable in single-node/unit-test environments.
_LOCAL_LOCK = threading.Lock()
_LOCAL_STORE: Dict[str, Tuple[float, str]] = {}


class CliSignInError(ValueError):
    """Malformed CLI PKCE or loopback callback parameters."""


class CliCodeStoreUnavailable(RuntimeError):
    """Raised when the shared Redis store is required (multi-person) and unreachable."""


@dataclass(frozen=True)
class PendingCliCode:
    """Stored payload bound to a single-use CLI authorization code."""

    user_id: int
    workspace_id: Optional[str]
    code_challenge: str
    redirect_uri: str
    auth_time_iso: str
    sid: Optional[str]
    authorizing_session_id: Optional[str] = None


def validate_cli_redirect_uri(uri: str) -> str:
    """Strictly validate ``http://127.0.0.1:<1024..65535>/callback`` (RFC 8252 loopback)."""
    if not isinstance(uri, str) or not uri or any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in uri):
        raise CliSignInError("CLI redirect_uri must not contain whitespace or control characters.")
    raw = uri
    try:
        parsed = urlparse(raw)
    except ValueError as exc:
        raise CliSignInError("Invalid redirect_uri.") from exc
    if parsed.scheme != "http":
        raise CliSignInError("CLI redirect_uri must use http://127.0.0.1:<port>/callback.")
    if parsed.hostname != "127.0.0.1":
        raise CliSignInError("CLI redirect_uri host must be literal 127.0.0.1.")
    if parsed.username is not None or parsed.password is not None:
        raise CliSignInError("CLI redirect_uri must not contain credentials.")
    if parsed.query or parsed.fragment or parsed.params:
        raise CliSignInError("CLI redirect_uri must not include query, params, or fragment.")
    try:
        port = parsed.port
    except ValueError as exc:
        raise CliSignInError("CLI redirect_uri has an invalid port.") from exc
    if port is None or not (MIN_LOOPBACK_PORT <= port <= MAX_LOOPBACK_PORT):
        raise CliSignInError(f"CLI redirect_uri port must be between {MIN_LOOPBACK_PORT} and {MAX_LOOPBACK_PORT}.")
    if parsed.path != CALLBACK_PATH:
        raise CliSignInError(f"CLI redirect_uri path must be exact '{CALLBACK_PATH}'.")
    return f"http://127.0.0.1:{port}{CALLBACK_PATH}"


def validate_code_challenge(challenge: str, method: str) -> str:
    """Validate an RFC 7636 S256 PKCE code challenge."""
    if (method or "").strip() != CHALLENGE_METHOD:
        raise CliSignInError("code_challenge_method must be 'S256'.")
    clean = (challenge or "").strip()
    if not _CHALLENGE_RE.fullmatch(clean):
        raise CliSignInError("code_challenge must be a 43-character base64url S256 digest.")
    return clean


def validate_state(state: str) -> str:
    """Validate CSRF state parameter (16..128 URL-safe characters)."""
    clean = (state or "").strip()
    if not _STATE_RE.fullmatch(clean):
        raise CliSignInError("state must be 16 to 128 URL-safe characters.")
    return clean


def compute_s256_challenge(verifier: str) -> str:
    """Compute base64url(SHA256(verifier)) without '=' padding."""
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def verify_pkce_s256(verifier: str, expected_challenge: str) -> bool:
    """Verify an RFC 7636 S256 PKCE verifier against ``expected_challenge`` in constant time."""
    if not isinstance(verifier, str) or not _VERIFIER_RE.fullmatch(verifier):
        return False
    if not isinstance(expected_challenge, str) or not _CHALLENGE_RE.fullmatch(expected_challenge):
        return False
    return hmac.compare_digest(compute_s256_challenge(verifier), expected_challenge)


def _get_redis_conn() -> Optional[Any]:
    try:
        from core.redis.client import get_redis_client

        wrapper = get_redis_client()
        return wrapper.get_redis() if wrapper is not None else None
    except Exception:  # noqa: BLE001
        return None


def _allow_local_fallback() -> bool:
    return not editions.current().multi_person


def _sweep_local_locked(now: float) -> None:
    expired = [k for k, (exp, _val) in _LOCAL_STORE.items() if exp <= now]
    for k in expired:
        _LOCAL_STORE.pop(k, None)


def _close_redis_conn(conn: Any) -> None:
    close = getattr(conn, "close", None)
    if callable(close):
        try:
            close()
        except Exception:  # noqa: BLE001
            pass


def issue_cli_code(payload: PendingCliCode, *, ttl_seconds: int = CLI_CODE_TTL_SECONDS) -> str:
    """Mint a single-use CLI authorization code and persist its SHA-256-indexed payload."""
    raw_code = secrets.token_urlsafe(CLI_CODE_BYTES)
    key = f"{CLI_CODE_PREFIX}{hash_secret(raw_code)}"
    encoded = json.dumps(
        {
            "user_id": int(payload.user_id),
            "workspace_id": payload.workspace_id,
            "code_challenge": payload.code_challenge,
            "redirect_uri": payload.redirect_uri,
            "auth_time_iso": payload.auth_time_iso,
            "sid": payload.sid,
            "authorizing_session_id": payload.authorizing_session_id,
        },
        separators=(",", ":"),
    )
    conn = _get_redis_conn()
    if conn is not None:
        try:
            conn.set(key, encoded, ex=int(ttl_seconds))
            return raw_code
        except Exception as exc:  # noqa: BLE001
            logger.warning("CLI auth code Redis write failed: %s", type(exc).__name__)
        finally:
            _close_redis_conn(conn)
    if not _allow_local_fallback():
        raise CliCodeStoreUnavailable("CLI sign-in store is temporarily unavailable; try again.")
    with _LOCAL_LOCK:
        now = time.monotonic()
        _sweep_local_locked(now)
        _LOCAL_STORE[key] = (now + ttl_seconds, encoded)
    return raw_code


def _consume_from_redis(conn: Any, key: str) -> Optional[str]:
    if hasattr(conn, "getdel"):
        raw = conn.getdel(key)
    else:
        pipe = conn.pipeline(transaction=True)
        pipe.get(key)
        pipe.delete(key)
        raw = pipe.execute()[0]
    if raw is None:
        return None
    return raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)


def consume_cli_code(raw_code: str) -> Optional[PendingCliCode]:
    """Atomically fetch and delete a single-use CLI authorization code (returns None if missing/expired)."""
    if not raw_code or len(raw_code) > 128:
        return None
    key = f"{CLI_CODE_PREFIX}{hash_secret(raw_code)}"
    raw_json: Optional[str] = None
    conn = _get_redis_conn()
    if conn is not None:
        try:
            raw_json = _consume_from_redis(conn, key)
        except Exception as exc:  # noqa: BLE001
            logger.warning("CLI auth code Redis consume failed: %s", type(exc).__name__)
            if not _allow_local_fallback():
                raise CliCodeStoreUnavailable("CLI sign-in store is temporarily unavailable.") from None
        finally:
            _close_redis_conn(conn)
    elif not _allow_local_fallback():
        raise CliCodeStoreUnavailable("CLI sign-in store is temporarily unavailable.")
    if raw_json is None and _allow_local_fallback():
        with _LOCAL_LOCK:
            now = time.monotonic()
            _sweep_local_locked(now)
            item = _LOCAL_STORE.pop(key, None)
            if item is not None and item[0] > now:
                raw_json = item[1]
    if not raw_json:
        return None
    try:
        data = json.loads(raw_json)
        return PendingCliCode(
            user_id=int(data["user_id"]),
            workspace_id=data.get("workspace_id"),
            code_challenge=str(data["code_challenge"]),
            redirect_uri=str(data["redirect_uri"]),
            auth_time_iso=str(data["auth_time_iso"]),
            sid=data.get("sid"),
            authorizing_session_id=data.get("authorizing_session_id"),
        )
    except (ValueError, KeyError, TypeError):
        return None


def parse_auth_time(iso_str: str) -> datetime:
    """Parse an ISO-8601 UTC timestamp, defaulting to UTC if naive."""
    dt = datetime.fromisoformat(iso_str)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def cli_auth_config() -> Dict[str, Any]:
    """Edition-aware human CLI sign-in discovery payload for ``GET /api/v1/auth/cli/config``."""
    caps = editions.current()
    edition_name = (getattr(config, "AUTH_EDITION", "") or "local").strip().lower()
    if caps.issues_sessions:
        return {
            "edition": edition_name,
            "mode": "oidc_broker",
            "supported": True,
            "authorize_page": "/sign-in/cli",
            "exchange_path": "/api/v1/auth/cli/exchange",
            "whoami_path": "/api/v1/auth/cli/whoami",
            "callback_host": "127.0.0.1",
            "callback_path": CALLBACK_PATH,
        }
    if caps.anonymous_operator:
        remote = (getattr(config, "LOCAL_REMOTE_ACCESS", "") or "off").strip().lower()
        if remote == "paired":
            return {
                "edition": edition_name,
                "mode": "local_paired",
                "supported": True,
                "whoami_path": "/api/v1/auth/cli/whoami",
                "message": "This local install requires a paired device token (Settings -> Phones & devices).",
            }
        return {
            "edition": edition_name,
            "mode": "local_operator",
            "supported": True,
            "whoami_path": "/api/v1/auth/cli/whoami",
            "message": "Local single-operator install accepts direct human CLI requests without browser sign-in.",
        }
    return {
        "edition": edition_name,
        "mode": "unsupported_edition",
        "supported": False,
        "message": (
            "Human browser CLI sign-in for Automatos Cloud (Clerk) is planned for a follow-up wave. "
            "Use the Studio web UI for Credential Store and Datasource management, or a server key for MCP automation."
        ),
    }
