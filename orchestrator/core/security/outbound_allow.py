"""PRD-282 US-102/103/104 + PRD-295 D3: purpose-scoped ``OUTBOUND_PRIVATE_ALLOW``.

Every outbound guard check declares *why* the call is being made (``purpose``):
``partner``, ``identity``, ``model``, ``callback``, ``fetch``, ``mcp``, or
``git_proxy``.

``OUTBOUND_PRIVATE_ALLOW`` lets a non-``saas`` install explicitly allow exact
``purpose=host:port`` endpoints on RFC1918 / IPv6 ULA private networks for
``partner``, ``model``, ``mcp``, and ``git_proxy`` only. Wildcards, CIDR ranges,
missing ports, loopback, link-local / cloud metadata, and any non-empty value
under ``AUTH_EDITION=saas`` fail startup loudly.
"""
from __future__ import annotations

import ipaddress
import logging
import re
from dataclasses import dataclass
from typing import FrozenSet, Optional, Tuple

logger = logging.getLogger(__name__)

OUTBOUND_PURPOSES: FrozenSet[str] = frozenset({
    "partner", "identity", "model", "callback", "fetch", "mcp", "git_proxy",
})
ALLOWABLE_PRIVATE_PURPOSES: FrozenSet[str] = frozenset({
    "partner", "model", "mcp", "git_proxy",
})

# Only true private networks (RFC1918 + IPv6 ULA, excluding AWS IPv6 IMDS).
_ALLOWABLE_PRIVATE_NETWORKS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("fc00::/7"),
)
# AWS IPv6 IMDS lives inside ULA — never allow it.
_AWS_IPV6_IMDS = ipaddress.ip_address("fd00:ec2::254")
_HOST_RE = re.compile(r"^[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?$")
_MAX_PORT = 65535


@dataclass(frozen=True)
class AllowedPrivateEndpoint:
    purpose: str
    host: str
    port: int


def is_private_ip_allowable(ip_str: str) -> bool:
    """True iff ``ip_str`` is a private RFC1918 or IPv6 ULA address (never loopback/IMDS/CGNAT)."""
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    if addr.version == 6 and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    if addr == _AWS_IPV6_IMDS:
        return False
    return any(addr.version == net.version and addr in net for net in _ALLOWABLE_PRIVATE_NETWORKS)


def _split_host_port(host_port: str, entry: str) -> Tuple[str, int]:
    if host_port.startswith("["):
        end = host_port.find("]")
        if end < 0 or end + 2 > len(host_port) or host_port[end + 1] != ":":
            raise ValueError(f"OUTBOUND_PRIVATE_ALLOW entry {entry!r} must have exact [ipv6]:port form")
        host, port_str = host_port[1:end], host_port[end + 2:]
    else:
        if host_port.count(":") != 1:
            raise ValueError(f"OUTBOUND_PRIVATE_ALLOW entry {entry!r} must include an exact host and :port")
        host, port_str = host_port.split(":", 1)
    host = host.strip().lower().rstrip(".")
    if not host or not port_str.isdigit():
        raise ValueError(f"OUTBOUND_PRIVATE_ALLOW entry {entry!r} has an invalid host or port")
    port = int(port_str)
    if not 1 <= port <= _MAX_PORT:
        raise ValueError(f"OUTBOUND_PRIVATE_ALLOW entry {entry!r} has out-of-range port {port}")
    return host, port


def _validate_host_literal(host: str, entry: str) -> None:
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        if not _HOST_RE.match(host):
            raise ValueError(f"OUTBOUND_PRIVATE_ALLOW entry {entry!r} has invalid hostname {host!r}") from None
        return
    if not is_private_ip_allowable(str(addr)):
        raise ValueError(
            f"OUTBOUND_PRIVATE_ALLOW entry {entry!r} names a non-allowable address "
            "(loopback, link-local, metadata, CGNAT, or public addresses cannot be listed)"
        )


def _parse_single_entry(raw_entry: str) -> AllowedPrivateEndpoint:
    entry = raw_entry.strip()
    if "*" in entry:
        raise ValueError(f"OUTBOUND_PRIVATE_ALLOW entry {entry!r} must not contain wildcards")
    if "/" in entry:
        raise ValueError(f"OUTBOUND_PRIVATE_ALLOW entry {entry!r} must not contain a CIDR range or path")
    if "=" not in entry:
        raise ValueError(f"OUTBOUND_PRIVATE_ALLOW entry {entry!r} must use purpose=host:port format")
    purpose, host_port = entry.split("=", 1)
    purpose = purpose.strip().lower()
    if purpose not in ALLOWABLE_PRIVATE_PURPOSES:
        allowed = ", ".join(sorted(ALLOWABLE_PRIVATE_PURPOSES))
        raise ValueError(
            f"OUTBOUND_PRIVATE_ALLOW entry {entry!r} has disallowed purpose {purpose!r} "
            f"(only {allowed} may use private allowances)"
        )
    host, port = _split_host_port(host_port.strip(), entry)
    _validate_host_literal(host, entry)
    return AllowedPrivateEndpoint(purpose=purpose, host=host, port=port)


def parse_outbound_private_allow(
    raw: Optional[str], *, edition_name: Optional[str] = None,
) -> Tuple[AllowedPrivateEndpoint, ...]:
    """Parse and strictly validate ``OUTBOUND_PRIVATE_ALLOW`` (PRD-282 US-103/104 + PRD-295 D3)."""
    text = (raw or "").strip()
    if not text:
        return ()
    if (edition_name or "").strip().lower() == "saas":
        raise ValueError(
            "OUTBOUND_PRIVATE_ALLOW cannot be set in AUTH_EDITION=saas: "
            "the hosted edition must never reach private network addresses."
        )
    parts = [p for p in text.split(",") if p.strip()]
    return tuple(_parse_single_entry(part) for part in parts)


def validate_outbound_private_allow(raw: Optional[str], *, edition_name: Optional[str] = None) -> Tuple[AllowedPrivateEndpoint, ...]:
    """Startup check: raises RuntimeError on invalid config; logs valid entries once."""
    try:
        entries = parse_outbound_private_allow(raw, edition_name=edition_name)
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc
    if entries:
        summary = ", ".join(f"{e.purpose}={e.host}:{e.port}" for e in entries)
        logger.info("OUTBOUND_PRIVATE_ALLOW active (%d entries): %s", len(entries), summary)
    return entries


def is_allowed_private_target(
    purpose: str, host: str, port: int, raw: Optional[str], *, edition_name: Optional[str] = None,
) -> bool:
    """True iff ``(purpose, host, port)`` matches an exact validated entry in ``OUTBOUND_PRIVATE_ALLOW``."""
    if purpose not in ALLOWABLE_PRIVATE_PURPOSES:
        return False
    if not (raw or "").strip():
        return False
    try:
        entries = parse_outbound_private_allow(raw, edition_name=edition_name)
    except ValueError:
        return False
    norm_host = (host or "").strip().lower().rstrip(".")
    return any(e.purpose == purpose and e.host == norm_host and e.port == port for e in entries)


__all__ = [
    "ALLOWABLE_PRIVATE_PURPOSES",
    "OUTBOUND_PURPOSES",
    "AllowedPrivateEndpoint",
    "is_allowed_private_target",
    "is_private_ip_allowable",
    "parse_outbound_private_allow",
    "validate_outbound_private_allow",
]
