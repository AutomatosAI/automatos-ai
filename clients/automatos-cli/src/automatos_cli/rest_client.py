"""Thin human-authenticated REST client for Credential Store, Datasources & Alerts (PRD-309 Wave 4)."""
from __future__ import annotations

import sys
from typing import Any, Dict, List, Mapping, Optional

import httpx

from automatos_cli.client import CLIENT_HEADER, USER_AGENT
from automatos_cli.config import redact_secret
from automatos_cli.errors import (
    ActionError,
    AuthError,
    ConfigError,
    PermissionDeniedError,
    RouteUnavailableError,
    TransientError,
)
from automatos_cli.session import normalize_api_base_url


class StepUpRequiredError(PermissionDeniedError):
    """Raised when a mutating credential/datasource route requires fresh step-up authentication."""

    code = "step_up_required"


def validate_relative_api_path(path: str) -> str:
    """Validate a server-relative API path to prevent httpx base_url override, traversal, or query/fragment injection."""
    if not isinstance(path, str) or not path.startswith("/") or path.startswith("//") or "://" in path:
        raise ConfigError(f"Invalid API path '{path}': expected a single-leading-slash relative path.")
    if any(ch in path for ch in ("?", "#", "\\")) or ".." in path.split("/"):
        raise ConfigError(f"Invalid API path '{path}': query, fragment, backslash, and '..' segments are not allowed.")
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in path):
        raise ConfigError("API path must not contain whitespace or control characters.")
    return path


def _format_pydantic_detail(items: List[Any]) -> str:
    """Format FastAPI/Pydantic v2 validation error lists using only ``loc`` and ``msg`` (never ``input``)."""
    parts: List[str] = []
    for entry in items[:6]:
        if isinstance(entry, dict):
            loc = entry.get("loc")
            loc_str = ".".join(str(p) for p in loc) if isinstance(loc, list) else str(loc or "field")
            msg = str(entry.get("msg") or "invalid value")
            parts.append(f"{loc_str}: {msg}")
        else:
            parts.append("validation error")
    return "; ".join(parts) or "invalid request payload"


def _strip_control_chars(text: str) -> str:
    return "".join(ch for ch in text if not (ord(ch) < 0x20 or ord(ch) == 0x7F or 0x80 <= ord(ch) <= 0x9F))


def _sanitize_scalar(raw: Any, secret: Optional[str], max_len: int = 128) -> str:
    cleaned = _strip_control_chars(str(raw))
    redacted = redact_secret(cleaned, secret)
    return redacted.strip()[:max_len]


def _confirmation_extra(detail: Mapping[str, Any], *, secret: Optional[str] = None) -> Dict[str, Any]:
    if detail.get("needs_confirmation") is not True:
        return {}
    extra: Dict[str, Any] = {"needs_confirmation": True}
    if detail.get("definition_id") is not None:
        extra["definition_id"] = _sanitize_scalar(detail["definition_id"], secret)
    raw_ver = detail.get("version")
    if isinstance(raw_ver, int) and not isinstance(raw_ver, bool):
        extra["version"] = raw_ver
    return extra


def _error_detail(resp: httpx.Response, *, secret: Optional[str] = None) -> tuple[Optional[str], str, Dict[str, Any]]:
    try:
        body = resp.json()
    except ValueError:
        return None, (resp.text or "").strip()[:300], {}
    if not isinstance(body, dict):
        return None, "request failed", {}
    detail = body.get("detail")
    if isinstance(detail, dict):
        extra = _confirmation_extra(detail, secret=secret)
        raw_code = detail.get("code")
        code = (
            "workflow_confirmation_required"
            if extra
            else (redact_secret(_strip_control_chars(str(raw_code)), secret) if raw_code else None)
        )
        msg = str(detail.get("message") or detail.get("code") or "request failed")
        return code, msg, extra
    if isinstance(detail, list):
        return "validation_error", _format_pydantic_detail(detail), {}
    raw_code = body.get("code")
    code = redact_secret(_strip_control_chars(str(raw_code)), secret) if raw_code else None
    msg = detail if isinstance(detail, str) else body.get("message")
    return code, str(msg or "request failed"), {}


def _raise_conflict_error(detail: str, extra: Dict[str, Any]) -> None:
    if extra.get("needs_confirmation"):
        def_id = extra.get("definition_id") or "?"
        ver = extra.get("version") if extra.get("version") is not None else "?"
        msg_detail = (detail or "confirmation required").rstrip(".")
        raise ActionError(
            f"Workflow confirmation required (409): {msg_detail} "
            f"(definition_id={def_id}, version={ver}). "
            "Have a second workspace member confirm the workflow in Studio, then retry.",
            code="workflow_confirmation_required",
            extra=extra,
        )
    raise ActionError(f"Conflict (409): {detail}")


def _check_rest_status(resp: httpx.Response, url: str, *, secret: Optional[str] = None) -> None:
    code = resp.status_code
    if 200 <= code < 300:
        return
    err_code, raw_detail, extra = _error_detail(resp, secret=secret)
    detail = redact_secret(_strip_control_chars(raw_detail), secret)
    if code == 401:
        raise AuthError(
            f"Human authentication failed (401): {(detail or 'session missing or expired').rstrip('.')}. "
            "Run 'automatos auth login --user' to sign in again."
        )
    if code == 403 and err_code == "step_up_required":
        raise StepUpRequiredError(
            "Fresh sign-in required (step_up_required). Re-authenticate with 'automatos auth login --user' and retry."
        )
    if code == 403:
        raise PermissionDeniedError(f"Access denied (403): {(detail or 'workspace:manage required').rstrip('.')}.")
    if code in (404, 405):
        raise RouteUnavailableError(f"Endpoint unavailable ({code}) at {url}: {(detail or 'not enabled').rstrip('.')}.")
    if code == 409:
        _raise_conflict_error(detail, extra)
    if code == 422:
        raise ActionError(f"Validation failed (422): {detail}")
    if code == 429 or code >= 500:
        raise TransientError(f"Server returned HTTP {code} from {url}: {detail}")
    raise ActionError(f"Unexpected HTTP {code} from {url}: {detail}")


class HumanApiClient:
    """Synchronous REST client authenticated with a human session (never ``ak_srv_``)."""

    def __init__(
        self,
        base_url: str,
        session_token: Optional[str] = None,
        *,
        workspace_id: Optional[str] = None,
        timeout: float = 30.0,
        allow_insecure_http: bool = False,
        verbose: bool = False,
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        self.base_url = normalize_api_base_url(base_url, allow_insecure_http=allow_insecure_http)
        self._token = session_token or ""
        if self._token.startswith("ak_srv_"):
            raise AuthError("Server keys (ak_srv_) are not accepted on human-only endpoints.")
        self.verbose = verbose
        headers: Dict[str, str] = {
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
            "X-Automatos-Client": CLIENT_HEADER,
        }
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        if workspace_id:
            headers["X-Workspace-ID"] = workspace_id
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=timeout,
            follow_redirects=False,
            transport=transport,
            headers=headers,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "HumanApiClient":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _log(self, msg: str) -> None:
        if self.verbose:
            sys.stderr.write(f"[automatos-cli] {redact_secret(msg, self._token)}\n")

    def request_json(
        self,
        method: str,
        path: str,
        *,
        params: Optional[Mapping[str, Any]] = None,
        json_body: Optional[Mapping[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> Any:
        safe_path = validate_relative_api_path(path)
        self._log(f"{method} {self.base_url}{safe_path}")
        kwargs: Dict[str, Any] = {"params": params, "json": json_body}
        if timeout is not None:
            kwargs["timeout"] = timeout
        try:
            resp = self._client.request(method, safe_path, **kwargs)
        except httpx.TransportError as exc:
            detail = redact_secret(str(exc), self._token).strip() or type(exc).__name__
            raise TransientError(f"Network error contacting {self.base_url}{safe_path}: {detail}") from exc
        _check_rest_status(resp, f"{self.base_url}{safe_path}", secret=self._token or None)
        if resp.status_code == 204 or not resp.content:
            return {}
        try:
            return resp.json()
        except ValueError as exc:
            raise ActionError(f"Server returned non-JSON response ({resp.status_code}).") from exc

    def request_text(
        self,
        method: str,
        path: str,
        *,
        params: Optional[Mapping[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> tuple[str, Dict[str, str]]:
        safe_path = validate_relative_api_path(path)
        self._log(f"{method} {self.base_url}{safe_path}")
        kwargs: Dict[str, Any] = {"params": params}
        if timeout is not None:
            kwargs["timeout"] = timeout
        try:
            resp = self._client.request(method, safe_path, **kwargs)
        except httpx.TransportError as exc:
            detail = redact_secret(str(exc), self._token).strip() or type(exc).__name__
            raise TransientError(f"Network error contacting {self.base_url}{safe_path}: {detail}") from exc
        _check_rest_status(resp, f"{self.base_url}{safe_path}", secret=self._token or None)
        return resp.text, {k.lower(): v for k, v in resp.headers.items()}

    def request_bytes_json(
        self,
        method: str,
        path: str,
        *,
        content: bytes,
        content_type: str = "application/x-ndjson",
        params: Optional[Mapping[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> Any:
        safe_path = validate_relative_api_path(path)
        self._log(f"{method} {self.base_url}{safe_path}")
        kwargs: Dict[str, Any] = {
            "params": params,
            "content": content,
            "headers": {"Content-Type": content_type},
        }
        if timeout is not None:
            kwargs["timeout"] = timeout
        try:
            resp = self._client.request(method, safe_path, **kwargs)
        except httpx.TransportError as exc:
            detail = redact_secret(str(exc), self._token).strip() or type(exc).__name__
            raise TransientError(f"Network error contacting {self.base_url}{safe_path}: {detail}") from exc
        _check_rest_status(resp, f"{self.base_url}{safe_path}", secret=self._token or None)
        return resp.json() if resp.content else {}

