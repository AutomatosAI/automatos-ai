"""PRD-277 D-12 (#1605): the hosts an agent's ``http_request`` tool may call, per edition.

The tool may call the platform's own internal API and web hosts ``config`` names, plus
Automatos's public API and web hosts outside ``enterprise``
(``EditionCapabilities.agent_http_own_hosts_only``).

Loopback and unspecified hosts (``localhost``, ``localhost.localdomain``, ``*.localhost``,
``127.0.0.0/8``, ``0.0.0.0/8``, ``::1``, legacy IPv4 forms, and embedded-IPv4 IPv6) are
REFUSED by default across every edition (``AGENT_HTTP_ALLOW_LOOPBACK=false``), even when
``INTERNAL_API_HOSTNAME`` / ``INTERNAL_FRONTEND_HOSTNAME`` default to ``localhost`` on a
local install, so a prompt-injected agent cannot dial local services or the unauthenticated
local operator API. Set ``AGENT_HTTP_ALLOW_LOOPBACK=true`` to opt back in explicitly.
"""
from __future__ import annotations

import ipaddress
import socket
from dataclasses import replace
from typing import Any, Optional, Tuple

from core import editions

AUTOMATOS_PUBLIC_HOSTS: Tuple[str, ...] = ("api.automatos.app", "ui.automatos.app")
LOOPBACK_HOSTS: Tuple[str, ...] = ("localhost", "127.0.0.1")
_ALLOWED_SCHEMES: Tuple[str, ...] = ("http", "https")
_LOCAL_ZERO_NET = ipaddress.ip_network("0.0.0.0/8")
_NAT64_NET = ipaddress.ip_network("64:ff9b::/96")
_IPV4_COMPAT_NET = ipaddress.ip_network("::/96")


def _parse_ip_address(normalized: str) -> Optional[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    """Parse standard IPv4/IPv6 literals as well as legacy IPv4 forms (decimal/hex/octal/short)."""
    try:
        return ipaddress.ip_address(normalized)
    except ValueError:
        pass
    try:
        packed = socket.inet_aton(normalized)
        return ipaddress.IPv4Address(packed)
    except OSError:
        return None


def _unwrap_embedded_ipv4(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    """Extract embedded IPv4 from mapped, 6to4, NAT64, or deprecated IPv4-compatible IPv6 addresses."""
    if addr.version != 6:
        return addr
    if addr.ipv4_mapped is not None:
        return addr.ipv4_mapped
    if addr.sixtofour is not None:
        return addr.sixtofour
    if addr in _NAT64_NET:
        return ipaddress.IPv4Address(int(addr) & 0xFFFFFFFF)
    if addr in _IPV4_COMPAT_NET and addr not in (ipaddress.IPv6Address("::"), ipaddress.IPv6Address("::1")):
        return ipaddress.IPv4Address(int(addr) & 0xFFFFFFFF)
    return addr


def is_loopback_host(host: str) -> bool:
    """True when ``host`` names loopback or unspecified local bind addresses."""
    normalized = (host or "").strip().lower().rstrip(".").strip("[]")
    if not normalized:
        return False
    if normalized in ("localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback") or normalized.endswith(".localhost"):
        return True
    addr = _parse_ip_address(normalized)
    if addr is None:
        return False
    addr = _unwrap_embedded_ipv4(addr)
    if addr.version == 4 and addr in _LOCAL_ZERO_NET:
        return True
    return addr.is_loopback or addr.is_unspecified


def loopback_allowed() -> bool:
    """Whether ``http_request`` may call loopback addresses (explicit opt-in; default False)."""
    from config import config

    return bool(getattr(config, "AGENT_HTTP_ALLOW_LOOPBACK", False))


def automatos_public_hosts() -> Tuple[str, ...]:
    """Automatos's public API and web hosts where the edition's agents may call them; none in ``enterprise``."""
    return () if editions.current().agent_http_own_hosts_only else AUTOMATOS_PUBLIC_HOSTS


def allowed_http_hosts() -> Tuple[str, ...]:
    """Every host the tool may call, in the order its description and metadata name them."""
    from config import config

    allow_loopback = loopback_allowed()
    candidates = [
        getattr(config, "INTERNAL_API_HOSTNAME", ""),
        getattr(config, "INTERNAL_FRONTEND_HOSTNAME", ""),
        *automatos_public_hosts(),
        *(LOOPBACK_HOSTS if allow_loopback else ()),
    ]
    result: list[str] = []
    seen: set[str] = set()
    for raw in candidates:
        host = (raw or "").strip().lower()
        if not host or host in seen:
            continue
        if not allow_loopback and is_loopback_host(host):
            continue
        seen.add(host)
        result.append(host)
    return tuple(result)


class HostNotAllowed(Exception):
    """A request the tool was about to send, a redirect's included, is to a host off the list."""

    def __init__(self, host: str) -> None:
        super().__init__(f"Redirect to '{host}' refused: that host is not whitelisted")
        self.host = host


async def refuse_hosts_off_the_list(request: Any) -> None:
    """An httpx ``request`` event hook: raise ``HostNotAllowed`` unless ``request``'s scheme and host are allowed.

    httpx runs a client's request hooks before every request it sends, each redirect it follows
    included, so a redirect from an allowed host to any other (or loopback) is refused before it is sent (#1656).
    """
    scheme = (getattr(request.url, "scheme", None) or "").lower()
    host = (request.url.host or "").lower()
    if scheme not in _ALLOWED_SCHEMES:
        raise HostNotAllowed(f"{scheme}://{host}")
    if (not loopback_allowed() and is_loopback_host(host)) or host not in allowed_http_hosts():
        raise HostNotAllowed(host)


def verifies_tls() -> bool:
    """Whether the tool checks an ``https`` server's certificate: everywhere but ``local`` (#1656)."""
    return editions.current().agent_http_verifies_tls


def fitted_to_edition(spec: Any) -> Any:
    """Return ``http_request`` tool spec tailored to the active edition and loopback setting."""
    allowed = list(allowed_http_hosts())
    if automatos_public_hosts() and loopback_allowed():
        return spec
    hosts_text = ", ".join(allowed) if allowed else "(none configured)"
    description = (
        "Make HTTP requests to INTERNAL platform URLs only. "
        "Use for testing API endpoints, checking health status, and verifying responses. "
        f"RESTRICTED to whitelisted domains: {hosts_text}. "
        "Will FAIL on external URLs. For external web requests, use web search tools or Composio actions."
    )
    return replace(
        spec,
        description=description,
        metadata={**spec.metadata, "allowed_domains": allowed},
    )


__all__ = [
    "AUTOMATOS_PUBLIC_HOSTS",
    "LOOPBACK_HOSTS",
    "HostNotAllowed",
    "allowed_http_hosts",
    "automatos_public_hosts",
    "fitted_to_edition",
    "is_loopback_host",
    "loopback_allowed",
    "refuse_hosts_off_the_list",
    "verifies_tls",
]
