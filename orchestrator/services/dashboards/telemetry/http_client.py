"""PRD-308 §5.2: edition-aware, pinned, size-bounded outbound HTTP client for telemetry reads.

Policy (strictly via ``core/editions.py`` capabilities — zero raw ``AUTH_EDITION`` checks):
* ``https://`` is required by default everywhere.
* SaaS (``editions.current().hosts_automatos_cloud``): unconditionally ``https://`` only,
  private and loopback IPs denied via ``resolve_outbound(..., purpose="telemetry")``.
* Single-operator local (``not editions.current().multi_person``): permits ``https://`` and
  ``http://`` (including loopback ``127.0.0.1``/``localhost``/``::1`` and RFC1918), still
  blocking cloud metadata endpoints (``169.254.169.254``, ``fd00:ec2::254``).
* Enterprise / multi-person non-SaaS: ``https://`` via ``resolve_outbound(..., purpose="telemetry")``;
  ``http://`` is permitted ONLY when ``(host, port)`` matches an exact ``telemetry=host:port``
  entry in ``OUTBOUND_PRIVATE_ALLOW`` (ENT-020 D-151/D-184).

Every call re-resolves and pins the IP (defeating DNS rebinding), disables redirects
(``follow_redirects=False``), and streams bytes up to ``DASHBOARD_TELEMETRY_MAX_RESPONSE_BYTES``.
"""
from __future__ import annotations

import base64
import ipaddress
import json
import socket
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlencode, urlparse

import httpx

from config import config
from core import editions
from core.security.outbound_allow import is_allowed_private_target
from core.security.web_access import (
    OutboundTarget,
    build_pinned_request,
    resolve_outbound,
    resolve_outbound_async,
)

TELEMETRY_PURPOSE = "telemetry"
AUTH_MODES = ("none", "bearer", "basic", "header", "proxy_token")
_BLOCKED_METADATA_IPS = frozenset({"169.254.169.254", "fd00:ec2::254"})
_BLOCKED_METADATA_HOSTS = frozenset({
    "metadata", "metadata.google.internal", "metadata.goog",
    "instance-data", "metadata.azure.internal",
})


class TelemetryHttpError(RuntimeError):
    """Raised when outbound validation, transport, or response limits fail."""


class TelemetryUrlRefused(TelemetryHttpError):
    """Raised when a telemetry base_url violates edition or SSRF policy."""


class TelemetryResponseTooLarge(TelemetryHttpError):
    """Raised when a telemetry response exceeds ``DASHBOARD_TELEMETRY_MAX_RESPONSE_BYTES``."""


def _parse_base_url(url: str) -> Tuple[str, str, int]:
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise TelemetryUrlRefused("Datasource base_url must use http:// or https://")
    if parsed.username or parsed.password:
        raise TelemetryUrlRefused("Datasource base_url must not embed credentials")
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise TelemetryUrlRefused("Datasource base_url must include a host")
    try:
        port = parsed.port or (443 if scheme == "https" else 80)
    except ValueError as exc:
        raise TelemetryUrlRefused("Datasource base_url has an invalid port") from exc
    return scheme, host, port


def _resolve_local_target(url: str, scheme: str, host: str, port: int) -> OutboundTarget:
    """Local single-operator resolution: allows loopback & RFC1918, still blocks cloud IMDS."""
    if host in _BLOCKED_METADATA_HOSTS:
        raise TelemetryUrlRefused("Cloud metadata hostnames are forbidden for telemetry datasources")
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise TelemetryUrlRefused(f"Could not resolve telemetry host {host!r}") from exc
    ips = [info[4][0] for info in infos if info and info[4]]
    if not ips:
        raise TelemetryUrlRefused(f"No IP addresses resolved for telemetry host {host!r}")
    for ip_str in ips:
        try:
            addr = ipaddress.ip_address(ip_str)
            if addr.version == 6 and addr.ipv4_mapped is not None:
                addr = addr.ipv4_mapped
            canonical = str(addr)
        except ValueError as exc:
            raise TelemetryUrlRefused(f"Invalid IP resolved for telemetry host {host!r}") from exc
        if canonical in _BLOCKED_METADATA_IPS or (addr.is_link_local and not addr.is_loopback):
            raise TelemetryUrlRefused("Link-local and cloud metadata addresses are forbidden")
    return OutboundTarget(ok=True, reason="OK", host=host, ip=ips[0], port=port, scheme=scheme)


def _check_scheme_policy(scheme: str, host: str, port: int) -> None:
    caps = editions.current()
    if caps.hosts_automatos_cloud:
        if scheme != "https":
            raise TelemetryUrlRefused("Hosted installs require https:// for telemetry datasources")
        return
    if not caps.multi_person:
        return  # single-operator local allows http:// and https://
    if scheme == "http":
        raw_allow = getattr(config, "OUTBOUND_PRIVATE_ALLOW", "") or ""
        if not is_allowed_private_target(TELEMETRY_PURPOSE, host, port, raw_allow, allow_private=True):
            raise TelemetryUrlRefused(
                "Plain http:// telemetry endpoints require an exact telemetry=host:port entry in OUTBOUND_PRIVATE_ALLOW"
            )


def resolve_telemetry_target(url: str) -> OutboundTarget:
    """Validate and resolve ``url`` synchronously according to edition & SSRF rules."""
    scheme, host, port = _parse_base_url(url)
    _check_scheme_policy(scheme, host, port)
    caps = editions.current()
    if not caps.multi_person and not caps.hosts_automatos_cloud:
        return _resolve_local_target(url, scheme, host, port)
    target = resolve_outbound(url, purpose=TELEMETRY_PURPOSE, enforce_switch=False)
    if not target.ok:
        raise TelemetryUrlRefused(f"Telemetry URL blocked by outbound policy: {target.reason}")
    return target


async def resolve_telemetry_target_async(url: str) -> OutboundTarget:
    """Validate and resolve ``url`` asynchronously according to edition & SSRF rules."""
    scheme, host, port = _parse_base_url(url)
    _check_scheme_policy(scheme, host, port)
    caps = editions.current()
    if not caps.multi_person and not caps.hosts_automatos_cloud:
        import asyncio
        return await asyncio.to_thread(_resolve_local_target, url, scheme, host, port)
    target = await resolve_outbound_async(url, purpose=TELEMETRY_PURPOSE, enforce_switch=False)
    if not target.ok:
        raise TelemetryUrlRefused(f"Telemetry URL blocked by outbound policy: {target.reason}")
    return target


def _apply_header_auth(headers: Dict[str, str], credential: str) -> None:
    if ":" not in credential:
        raise TelemetryHttpError("Header auth credential must be formatted as 'Header-Name: value'")
    name, val = credential.split(":", 1)
    clean_name = name.strip()
    if not clean_name or any(ch in clean_name or ch in val for ch in ("\n", "\r")):
        raise TelemetryHttpError("Invalid header auth credential format")
    headers[clean_name] = val.strip()


def build_auth_headers(
    auth_mode: str,
    credential: Optional[str],
    *,
    workspace_id: Optional[str] = None,
) -> Dict[str, str]:
    """Build outbound HTTP auth headers without ever echoing secrets into errors."""
    headers: Dict[str, str] = {"Accept": "application/json", "Accept-Encoding": "identity"}
    if auth_mode == "none" or not credential:
        return headers
    if auth_mode in ("bearer", "proxy_token"):
        headers["Authorization"] = f"Bearer {credential.strip()}"
        if auth_mode == "proxy_token" and workspace_id:
            headers["X-Automatos-Workspace-Id"] = str(workspace_id)
    elif auth_mode == "basic":
        encoded = base64.b64encode(credential.encode("utf-8")).decode("ascii")
        headers["Authorization"] = f"Basic {encoded}"
    elif auth_mode == "header":
        _apply_header_auth(headers, credential)
    return headers


def join_telemetry_url(base_url: str, path: str, params: Sequence[Tuple[str, str]]) -> str:
    """Build a full GET URL with encoded query parameters."""
    root = base_url.rstrip("/")
    suffix = path if path.startswith("/") else f"/{path}"
    qs = urlencode(list(params), doseq=True)
    return f"{root}{suffix}?{qs}" if qs else f"{root}{suffix}"


def _parse_json_bytes(raw: bytes) -> Dict[str, Any]:
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TelemetryHttpError("Telemetry datasource returned invalid JSON") from exc
    if not isinstance(parsed, dict):
        raise TelemetryHttpError("Telemetry datasource returned a non-object JSON payload")
    return parsed


def _check_status(response: httpx.Response) -> None:
    if 300 <= response.status_code < 400:
        raise TelemetryHttpError(f"Telemetry datasource attempted a redirect (HTTP {response.status_code})")
    if response.status_code >= 400:
        raise TelemetryHttpError(f"Telemetry datasource returned HTTP {response.status_code}")


async def _read_bounded_async(response: httpx.Response, cap: int) -> bytes:
    _check_status(response)
    buf = bytearray()
    async for chunk in response.aiter_bytes():
        buf.extend(chunk)
        if len(buf) > cap:
            raise TelemetryResponseTooLarge(f"Telemetry response exceeded limit of {cap} bytes")
    return bytes(buf)


def _read_bounded_sync(response: httpx.Response, cap: int) -> bytes:
    _check_status(response)
    buf = bytearray()
    for chunk in response.iter_bytes():
        buf.extend(chunk)
        if len(buf) > cap:
            raise TelemetryResponseTooLarge(f"Telemetry response exceeded limit of {cap} bytes")
    return bytes(buf)


async def telemetry_get_json_async(
    base_url: str,
    path: str,
    params: Sequence[Tuple[str, str]],
    *,
    headers: Optional[Mapping[str, str]] = None,
    timeout_seconds: Optional[float] = None,
    max_bytes: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute a pinned, redirect-free, size-capped async GET returning JSON."""
    full_url = join_telemetry_url(base_url, path, params)
    target = await resolve_telemetry_target_async(full_url)
    timeout = float(timeout_seconds or config.DASHBOARD_TELEMETRY_TIMEOUT_SECONDS)
    cap = int(max_bytes or config.DASHBOARD_TELEMETRY_MAX_RESPONSE_BYTES)
    req_headers = dict(headers or {"Accept": "application/json", "Accept-Encoding": "identity"})
    try:
        async with httpx.AsyncClient(follow_redirects=False, timeout=timeout) as client:
            req = build_pinned_request(client, "GET", full_url, target, headers=req_headers)
            async with client.stream(req.method, req.url, headers=req.headers, extensions=req.extensions) as resp:
                return _parse_json_bytes(await _read_bounded_async(resp, cap))
    except TelemetryHttpError:
        raise
    except httpx.HTTPError as exc:
        raise TelemetryHttpError(f"Telemetry request failed: {exc.__class__.__name__}") from exc


def telemetry_get_json_sync(
    base_url: str,
    path: str,
    params: Sequence[Tuple[str, str]],
    *,
    headers: Optional[Mapping[str, str]] = None,
    timeout_seconds: Optional[float] = None,
    max_bytes: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute a pinned, redirect-free, size-capped sync GET returning JSON."""
    full_url = join_telemetry_url(base_url, path, params)
    target = resolve_telemetry_target(full_url)
    timeout = float(timeout_seconds or config.DASHBOARD_TELEMETRY_TIMEOUT_SECONDS)
    cap = int(max_bytes or config.DASHBOARD_TELEMETRY_MAX_RESPONSE_BYTES)
    req_headers = dict(headers or {"Accept": "application/json", "Accept-Encoding": "identity"})
    try:
        with httpx.Client(follow_redirects=False, timeout=timeout) as client:
            req = build_pinned_request(client, "GET", full_url, target, headers=req_headers)
            with client.stream(req.method, req.url, headers=req.headers, extensions=req.extensions) as resp:
                return _parse_json_bytes(_read_bounded_sync(resp, cap))
    except TelemetryHttpError:
        raise
    except httpx.HTTPError as exc:
        raise TelemetryHttpError(f"Telemetry request failed: {exc.__class__.__name__}") from exc


__all__ = [
    "AUTH_MODES", "TELEMETRY_PURPOSE", "TelemetryHttpError", "TelemetryResponseTooLarge",
    "TelemetryUrlRefused", "build_auth_headers", "join_telemetry_url",
    "resolve_telemetry_target", "resolve_telemetry_target_async",
    "telemetry_get_json_async", "telemetry_get_json_sync",
]
