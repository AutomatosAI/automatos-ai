"""Worker-local SSRF URL guard for headless browser rendering (``html_to_png``).

The workspace-worker container is self-contained (``COPY . .`` / ``PYTHONPATH=/app``)
and cannot import ``orchestrator/core/security/url_validator.py`` at runtime.
This module mirrors the blocked IPv4/IPv6 ranges and embedded IPv4-in-IPv6
handling from ``url_validator.py`` so both top-level ``http(s)://`` navigations
and Playwright sub-resource/redirect requests are validated against private,
loopback, link-local, CGNAT, and reserved addresses.
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from typing import Callable
from urllib.parse import urlparse

# Blocked networks (IPv4 + IPv6) — mirrors orchestrator/core/security/url_validator.py.
_BLOCKED_NETWORKS = (
    # IPv4
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("0.0.0.0/8"),
    # CGNAT — cloud private networking and some providers' metadata endpoints.
    ipaddress.ip_network("100.64.0.0/10"),
    # IPv6
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
    ipaddress.ip_network("::/128"),
    # IPv4-compatible (``::127.0.0.1``), deprecated by RFC 4291.
    ipaddress.ip_network("::/96"),
)

# NAT64's well-known prefix (RFC 6052): ``64:ff9b::a.b.c.d`` is a.b.c.d.
_NAT64_WELL_KNOWN = ipaddress.ip_network("64:ff9b::/96")

_ALLOWED_HTTP_SCHEMES = frozenset({"http", "https"})
_ALLOWED_INLINE_SCHEMES = frozenset({"data", "blob", "about"})

BLOCKED_NETWORKS = _BLOCKED_NETWORKS


def _embedded_ipv4(addr: ipaddress.IPv6Address) -> ipaddress.IPv4Address | None:
    """Return the IPv4 address embedded in an IPv6 literal (mapped, 6to4, or NAT64)."""
    if addr.ipv4_mapped is not None:
        return addr.ipv4_mapped
    if addr.sixtofour is not None:
        return addr.sixtofour
    if addr in _NAT64_WELL_KNOWN:
        return ipaddress.IPv4Address(int(addr) & 0xFFFFFFFF)
    return None


def blocked_network_for(ip_str: str) -> str | None:
    """Return the blocked CIDR range ``ip_str`` falls in, ``"invalid"`` for a
    non-address, or ``None`` when the address is publicly routable."""
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return "invalid"
    if addr.version == 6:
        carried = _embedded_ipv4(addr)
        if carried is not None:
            addr = carried
    for network in _BLOCKED_NETWORKS:
        if addr.version == network.version and addr in network:
            return str(network)
    return None


def _resolve_and_check_host(hostname: str, port: int) -> tuple[bool, str]:
    """Validate an IP literal or resolve ``hostname`` and check every returned IP."""
    literal_blocked = blocked_network_for(hostname)
    if literal_blocked is None:
        return True, "OK"
    if literal_blocked != "invalid":
        return False, f"Resolved to blocked range ({literal_blocked})"

    try:
        addrinfos = socket.getaddrinfo(hostname, port, proto=socket.IPPROTO_TCP)
    except (socket.gaierror, UnicodeError, OSError, ValueError):
        return False, f"DNS resolution failed for {hostname}"

    if not addrinfos:
        return False, f"DNS resolution returned no addresses for {hostname}"

    for _, _, _, _, sockaddr in addrinfos:
        ip_str = sockaddr[0]
        blocked = blocked_network_for(ip_str)
        if blocked == "invalid":
            return False, f"Invalid IP from DNS: {ip_str}"
        if blocked:
            return False, f"Resolved to blocked range ({blocked})"

    return True, "OK"


def validate_http_url(url: str) -> tuple[bool, str]:
    """Validate an ``http://`` or ``https://`` URL is safe for outbound access.

    Resolves hostnames via ``socket.getaddrinfo`` and rejects any target whose
    literal or resolved IP falls in a private, loopback, link-local, CGNAT, or
    reserved range. Fails closed on malformed URLs, missing hostnames,
    malformed ports, or DNS resolution failures.
    """
    try:
        parsed = urlparse(url)
    except Exception:  # noqa: BLE001 — fail closed on malformed URL
        return False, "Malformed URL"

    scheme = (parsed.scheme or "").lower()
    if scheme not in _ALLOWED_HTTP_SCHEMES:
        return False, f"Disallowed scheme: {scheme or 'missing'}"

    hostname = parsed.hostname
    if not hostname:
        return False, "No hostname in URL"

    try:
        port = parsed.port or (443 if scheme == "https" else 80)
    except ValueError:
        return False, "Malformed port in URL"

    return _resolve_and_check_host(hostname, port)


async def is_render_request_blocked(
    url: str,
    file_url_blocked: Callable[[str], bool],
) -> tuple[bool, str]:
    """Check whether a Playwright render request URL should be aborted.

    Allows in-workspace ``file://`` URLs (via ``file_url_blocked``), publicly
    routable ``http://``/``https://`` URLs (via ``validate_http_url``), and
    safe inline schemes (``data:``, ``blob:``, ``about:``). All other schemes
    and any blocked or unresolvable HTTP(S) targets are refused.
    """
    parsed = urlparse(url)
    scheme = (parsed.scheme or "").lower()
    if scheme == "file":
        return (True, "Blocked file:// URL") if file_url_blocked(url) else (False, "OK")
    if scheme in _ALLOWED_HTTP_SCHEMES:
        ok, reason = await asyncio.to_thread(validate_http_url, url)
        return (False, "OK") if ok else (True, reason)
    if scheme in _ALLOWED_INLINE_SCHEMES:
        return False, "OK"
    return True, f"Disallowed scheme: {scheme or 'missing'}"
