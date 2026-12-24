"""PRD-308 §5.2: edition-aware, pinned, size-bounded outbound HTTP client for telemetry reads.

Policy (strictly via ``core/editions.py`` capabilities — zero raw ``AUTH_EDITION`` checks):
* ``https://`` is required by default everywhere.
* Hosted SaaS (``editions.current().hosts_automatos_cloud``): unconditionally ``https://`` only,
  private and loopback IPs denied via ``resolve_outbound(..., purpose="telemetry")``.
* Single-operator local (``not editions.current().multi_person``): permits ``https://`` and
  ``http://`` (including loopback ``127.0.0.1``/``localhost``/``::1`` and RFC1918), still
  blocking cloud metadata, link-local, unspecified, and IPv6-embedded IMDS addresses.
* Multi-person self-hosted / enterprise: ``https://`` via ``resolve_outbound(..., purpose="telemetry")``;
  ``http://`` is permitted ONLY when ``(host, port)`` matches an exact ``telemetry=host:port``
  entry in ``OUTBOUND_PRIVATE_ALLOW``.

Every call re-resolves and pins the IP (defeating DNS rebinding), disables redirects
(``follow_redirects=False``), and streams bytes up to ``DASHBOARD_TELEMETRY_MAX_RESPONSE_BYTES``.
"""
from __future__ import annotations

import asyncio
import base64
import functools
import ipaddress
import json
from pathlib import Path
import re
import socket
import ssl
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import unquote, urlencode, urlparse, urlunparse

import httpx

from config import config
from core import editions
from core.security.outbound_allow import is_allowed_private_target
from core.security.web_access import (
    OutboundTarget,
    build_pinned_request,
    host_denied,
    resolve_outbound,
    resolve_outbound_async,
)

TELEMETRY_PURPOSE = "telemetry"
AUTH_MODES = ("none", "bearer", "basic", "header", "proxy_token", "cluster_proxy")
_LOCAL_DNS_TIMEOUT_SECONDS = 5.0
_BLOCKED_METADATA_IPS = frozenset({"169.254.169.254", "fd00:ec2::254", "100.100.100.200"})
_BLOCKED_METADATA_HOSTS = frozenset({
    "metadata", "metadata.google.internal", "metadata.goog",
    "instance-data", "metadata.azure.internal",
})
_NAT64_NET = ipaddress.ip_network("64:ff9b::/96")
_IPV4_COMPAT_NET = ipaddress.ip_network("::/96")
_HEADER_NAME_RE = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]{1,64}$")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_FORBIDDEN_AUTH_HEADERS = frozenset({
    "host", "accept-encoding", "content-length", "transfer-encoding",
    "connection", "keep-alive", "te", "trailer", "upgrade",
    "proxy-authorization", "proxy-connection", "x-automatos-workspace-id",
})


TOO_MANY_REQUESTS = 429
CONTENT_ENCODING_HEADER = "Content-Encoding"
IDENTITY = "identity"
ENCODED_REFUSED = "Telemetry datasource answered an encoded (compressed) body; only an unencoded answer is read"
RETRY_AFTER_HEADER = "Retry-After"
# A Retry-After is read only as a short number of seconds (at most this many digits), and at most a day, the longest
# a feed's interval may be (``feeds.definition.EVERY_MAX_SECONDS``); anything else is treated as absent.
RETRY_AFTER_MAX_DIGITS = 6
RETRY_AFTER_MAX_SECONDS = 86400


class TelemetryHttpError(RuntimeError):
    """Raised when outbound validation, transport, or response limits fail. ``retry_after``: the seconds a 429
    answer's ``Retry-After`` asked for, when it gave a number; the feed's next run waits at least that long.
    ``status_code``: the HTTP status of an answer that was an error, when the server answered one."""

    def __init__(self, message: str, retry_after: Optional[int] = None, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after
        self.status_code = status_code


def retry_after_of(response: httpx.Response) -> Optional[int]:
    """The whole seconds of a 429 answer's ``Retry-After`` header, at most ``RETRY_AFTER_MAX_SECONDS``; None for no
    header, a date, anything but a short run of ASCII digits (``RETRY_AFTER_MAX_DIGITS``), or another status."""
    raw = (response.headers.get(RETRY_AFTER_HEADER) or "").strip()
    if response.status_code != TOO_MANY_REQUESTS:
        return None
    if not (raw.isascii() and raw.isdigit() and len(raw) <= RETRY_AFTER_MAX_DIGITS):
        return None
    return min(int(raw), RETRY_AFTER_MAX_SECONDS)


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
    if parsed.username or parsed.password or "@" in (parsed.netloc or ""):
        raise TelemetryUrlRefused("Datasource base_url must not embed credentials")
    if parsed.query or parsed.fragment or parsed.params:
        raise TelemetryUrlRefused("Datasource base_url must not contain query strings, params, or fragments")
    decoded_path = unquote(parsed.path or "")
    if any(seg == ".." for seg in decoded_path.split("/")):
        raise TelemetryUrlRefused("Datasource base_url must not contain path traversal segments")
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise TelemetryUrlRefused("Datasource base_url must include a host")
    try:
        explicit_port = parsed.port
    except ValueError as exc:
        raise TelemetryUrlRefused("Datasource base_url has an invalid port") from exc
    if explicit_port == 0:
        raise TelemetryUrlRefused("Datasource base_url port must be between 1 and 65535")
    port = explicit_port if explicit_port is not None else (443 if scheme == "https" else 80)
    return scheme, host, port


def url_origin(url: str) -> Tuple[str, str, int]:
    """``(scheme, host, port)`` of a datasource's ``base_url``, the port filled in from the scheme: two addresses
    with one origin are the same server. ``TelemetryUrlRefused`` for an address that is no datasource's."""
    return _parse_base_url(url)


def _embedded_ipv4(addr: ipaddress.IPv6Address) -> Optional[ipaddress.IPv4Address]:
    if addr.ipv4_mapped is not None:
        return addr.ipv4_mapped
    if addr.sixtofour is not None:
        return addr.sixtofour
    if addr.teredo is not None:
        return addr.teredo[1]
    if addr in _NAT64_NET:
        return ipaddress.IPv4Address(int(addr) & 0xFFFFFFFF)
    if addr in _IPV4_COMPAT_NET and int(addr) > 1:
        return ipaddress.IPv4Address(int(addr) & 0xFFFFFFFF)
    return None


def _check_local_ip(ip_str: str, host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    try:
        raw_addr = ipaddress.ip_address(ip_str)
    except ValueError as exc:
        raise TelemetryUrlRefused(f"Invalid IP resolved for telemetry host {host!r}") from exc
    if str(raw_addr) in _BLOCKED_METADATA_IPS or raw_addr.is_unspecified:
        raise TelemetryUrlRefused("Unspecified and cloud metadata addresses are forbidden")
    if raw_addr.is_link_local and not raw_addr.is_loopback:
        raise TelemetryUrlRefused("Link-local and cloud metadata addresses are forbidden")
    if isinstance(raw_addr, ipaddress.IPv6Address):
        embedded = _embedded_ipv4(raw_addr)
        if embedded is not None:
            if str(embedded) in _BLOCKED_METADATA_IPS or embedded.is_link_local or embedded.is_unspecified:
                raise TelemetryUrlRefused("IPv6-embedded link-local or cloud metadata addresses are forbidden")
    return raw_addr


def _resolve_local_target(scheme: str, host: str, port: int) -> OutboundTarget:
    """Local single-operator resolution: allows loopback & RFC1918, blocks IMDS/link-local/unspecified, and a host
    on the operator's ``WEB_ACCESS_DENY`` list, as every other outbound call does."""
    if host in _BLOCKED_METADATA_HOSTS:
        raise TelemetryUrlRefused("Cloud metadata hostnames are forbidden for telemetry datasources")
    if host_denied(host):
        raise TelemetryUrlRefused(f"'{host}' is on this server's WEB_ACCESS_DENY list")
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise TelemetryUrlRefused(f"Could not resolve telemetry host {host!r}") from exc
    ips = [info[4][0] for info in infos if info and info[4]]
    if not ips:
        raise TelemetryUrlRefused(f"No IP addresses resolved for telemetry host {host!r}")
    parsed_addrs: List[Tuple[str, ipaddress.IPv4Address | ipaddress.IPv6Address]] = [
        (ip_str, _check_local_ip(ip_str, host)) for ip_str in ips
    ]
    # Prefer IPv4 when both v4 and v6 resolve (avoids localhost -> ::1 mismatch against IPv4-bound Prom/Loki).
    chosen_ip = next((ip for ip, addr in parsed_addrs if addr.version == 4), parsed_addrs[0][0])
    return OutboundTarget(ok=True, reason="OK", host=host, ip=chosen_ip, port=port, scheme=scheme)


def _check_scheme_policy(scheme: str, host: str, port: int) -> None:
    caps = editions.current()
    if caps.hosts_automatos_cloud:
        if scheme != "https":
            raise TelemetryUrlRefused("Hosted installs require https:// for telemetry datasources")
        return
    if not caps.multi_person:
        return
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
        return _resolve_local_target(scheme, host, port)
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
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(_resolve_local_target, scheme, host, port),
                timeout=_LOCAL_DNS_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            raise TelemetryUrlRefused(f"Timed out resolving telemetry host {host!r}") from None
    target = await resolve_outbound_async(url, purpose=TELEMETRY_PURPOSE, enforce_switch=False)
    if not target.ok:
        raise TelemetryUrlRefused(f"Telemetry URL blocked by outbound policy: {target.reason}")
    return target


def _apply_header_auth(headers: Dict[str, str], credential: str) -> None:
    if ":" not in credential:
        raise TelemetryHttpError("Header auth credential must be formatted as 'Header-Name: value'")
    name, val = credential.split(":", 1)
    clean_name = name.strip()
    clean_val = val.strip()
    if not _HEADER_NAME_RE.match(clean_name) or _CONTROL_CHAR_RE.search(clean_val):
        raise TelemetryHttpError("Invalid header auth credential format")
    if clean_name.lower() in _FORBIDDEN_AUTH_HEADERS:
        raise TelemetryHttpError(f"Header {clean_name!r} cannot be set via telemetry header auth")
    headers[clean_name] = clean_val


def validate_credential_format(auth_mode: str, credential: Optional[str]) -> None:
    """Validate credential syntax at save time without ever logging or echoing the secret."""
    if auth_mode == "none" or credential is None or not str(credential).strip():
        return
    raw = str(credential)
    if _CONTROL_CHAR_RE.search(raw):
        raise TelemetryHttpError("Datasource credential must not contain control characters")
    if auth_mode in ("bearer", "proxy_token", "header") and not raw.isascii():
        raise TelemetryHttpError("Datasource credential must contain ASCII characters only")
    if auth_mode == "header":
        _apply_header_auth({}, raw)


def read_cluster_proxy_token() -> str:
    """Read the ESO-mounted cluster telemetry proxy bearer token fresh on each call.

    Supports both plain-text token files and dual-token JSON envelopes ``{"current": "..."}``.
    Never logs or echoes token bytes.
    """
    auth_file = (getattr(config, "TELEMETRY_PROXY_AUTH_FILE", "") or "").strip()
    if not auth_file:
        raise TelemetryHttpError("Cluster telemetry proxy auth file is not configured on this install")
    path = Path(auth_file)
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise TelemetryHttpError("Cluster telemetry proxy auth file could not be read") from exc
    if not raw:
        raise TelemetryHttpError("Cluster telemetry proxy auth file is empty")
    if raw.startswith("{"):
        try:
            parsed = json.loads(raw)
        except ValueError as exc:
            raise TelemetryHttpError("Cluster telemetry proxy auth file contains invalid JSON") from exc
        if not isinstance(parsed, dict) or not str(parsed.get("current") or "").strip():
            raise TelemetryHttpError("Cluster telemetry proxy auth JSON is missing non-empty 'current' key")
        raw = str(parsed["current"]).strip()
    validate_credential_format("proxy_token", raw)
    return raw


def build_auth_headers(
    auth_mode: str,
    credential: Optional[str],
    *,
    workspace_id: Optional[str] = None,
    base_url: Optional[str] = None,
) -> Dict[str, str]:
    """Build outbound HTTP auth headers without ever echoing secrets into errors."""
    headers: Dict[str, str] = {"Accept": "application/json", "Accept-Encoding": "identity"}
    if auth_mode == "cluster_proxy":
        if not workspace_id:
            raise TelemetryHttpError("cluster_proxy auth requires workspace_id")
        locked_url = (getattr(config, "TELEMETRY_PROXY_URL", "") or "").strip().rstrip("/")
        if not locked_url:
            raise TelemetryHttpError("Cluster telemetry proxy URL is not configured on this install")
        if not base_url or base_url.strip().rstrip("/") != locked_url:
            raise TelemetryHttpError("cluster_proxy target URL does not match configured TELEMETRY_PROXY_URL")
        token = read_cluster_proxy_token()
        headers["Authorization"] = f"Bearer {token}"
        headers["X-Automatos-Workspace-Id"] = str(workspace_id)
        return headers
    if auth_mode == "none" or not credential:
        return headers
    validate_credential_format(auth_mode, credential)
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
    """Safely join ``base_url``, ``path``, and ``params`` after validating ``base_url``."""
    _parse_base_url(base_url)
    parsed = urlparse(base_url.strip())
    base_path = (parsed.path or "").rstrip("/")
    suffix = path if path.startswith("/") else f"/{path}"
    qs = urlencode(list(params), doseq=True)
    return urlunparse((parsed.scheme.lower(), parsed.netloc, f"{base_path}{suffix}", "", qs, ""))


def _parse_json_bytes(raw: bytes) -> Dict[str, Any]:
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TelemetryHttpError("Telemetry datasource returned invalid JSON") from exc
    if not isinstance(parsed, dict):
        raise TelemetryHttpError("Telemetry datasource returned a non-object JSON payload")
    return parsed


def _check_encoding(response: httpx.Response) -> None:
    """Refuse an answer sent encoded (gzip, br, ...): a telemetry read asks for ``identity``, and an encoded body
    could grow past the size cap within one chunk before it is counted."""
    encoding = (response.headers.get(CONTENT_ENCODING_HEADER) or IDENTITY).strip().lower()
    if encoding != IDENTITY:
        raise TelemetryHttpError(ENCODED_REFUSED)


def _check_status(response: httpx.Response) -> None:
    if 300 <= response.status_code < 400:
        raise TelemetryHttpError(f"Telemetry datasource attempted a redirect (HTTP {response.status_code})")
    if response.status_code >= 400:
        raise TelemetryHttpError(f"Telemetry datasource returned HTTP {response.status_code}",
                                 retry_after=retry_after_of(response), status_code=response.status_code)


async def _read_bounded_async(response: httpx.Response, cap: int) -> bytes:
    _check_status(response)
    _check_encoding(response)
    buf = bytearray()
    async for chunk in response.aiter_bytes():
        buf.extend(chunk)
        if len(buf) > cap:
            raise TelemetryResponseTooLarge(f"Telemetry response exceeded limit of {cap} bytes")
    return bytes(buf)


def _read_bounded_sync(response: httpx.Response, cap: int) -> bytes:
    _check_status(response)
    _check_encoding(response)
    buf = bytearray()
    for chunk in response.iter_bytes():
        buf.extend(chunk)
        if len(buf) > cap:
            raise TelemetryResponseTooLarge(f"Telemetry response exceeded limit of {cap} bytes")
    return bytes(buf)


@functools.lru_cache(maxsize=1)
def _tls_context() -> ssl.SSLContext:
    """httpx's own verifying TLS context, made once for this process: httpx reads the CA bundle anew for every client
    it is not given one for (tens of milliseconds, on the event loop), and each query opens its own client."""
    return httpx.create_ssl_context()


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
    target = await resolve_telemetry_target_async(base_url)
    timeout = float(timeout_seconds or config.DASHBOARD_TELEMETRY_TIMEOUT_SECONDS)
    cap = int(max_bytes or config.DASHBOARD_TELEMETRY_MAX_RESPONSE_BYTES)
    req_headers = dict(headers or {"Accept": "application/json", "Accept-Encoding": "identity"})
    try:
        async with httpx.AsyncClient(follow_redirects=False, timeout=timeout, verify=_tls_context()) as client:
            req = build_pinned_request(client, "GET", full_url, target, headers=req_headers)
            async with client.stream(req.method, req.url, headers=req.headers, extensions=req.extensions) as resp:
                raw = await _read_bounded_async(resp, cap)
    except TelemetryHttpError:
        raise
    except httpx.HTTPError as exc:
        raise TelemetryHttpError(f"Telemetry request failed: {exc.__class__.__name__}") from None
    return await asyncio.to_thread(_parse_json_bytes, raw)  # up to the cap of JSON: parsed off the event loop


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
    target = resolve_telemetry_target(base_url)
    timeout = float(timeout_seconds or config.DASHBOARD_TELEMETRY_TIMEOUT_SECONDS)
    cap = int(max_bytes or config.DASHBOARD_TELEMETRY_MAX_RESPONSE_BYTES)
    req_headers = dict(headers or {"Accept": "application/json", "Accept-Encoding": "identity"})
    try:
        with httpx.Client(follow_redirects=False, timeout=timeout, verify=_tls_context()) as client:
            req = build_pinned_request(client, "GET", full_url, target, headers=req_headers)
            with client.stream(req.method, req.url, headers=req.headers, extensions=req.extensions) as resp:
                return _parse_json_bytes(_read_bounded_sync(resp, cap))
    except TelemetryHttpError:
        raise
    except httpx.HTTPError as exc:
        raise TelemetryHttpError(f"Telemetry request failed: {exc.__class__.__name__}") from None


__all__ = [
    "AUTH_MODES", "TELEMETRY_PURPOSE", "TelemetryHttpError", "TelemetryResponseTooLarge",
    "TelemetryUrlRefused", "build_auth_headers", "join_telemetry_url",
    "resolve_telemetry_target", "resolve_telemetry_target_async",
    "telemetry_get_json_async", "telemetry_get_json_sync", "url_origin", "validate_credential_format",
]
