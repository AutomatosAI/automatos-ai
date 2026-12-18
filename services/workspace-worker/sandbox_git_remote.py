"""Which git remotes the worker connects to on the sandbox-runner path.

With a sandbox runner the workspace's container has no network; the worker clones,
fetches and pushes for it (``sandbox_git``). So the worker must not become the
container's way onto the network:

- a remote's URL is taken once, from the clone request, and kept in the worker's own
  bare mirror; fetch, pull and push use that recorded URL and never the one in the
  container's repository config, which the container can rewrite;
- a clone's host must resolve only to public addresses. A private git server is
  reached only when the install lists it as ``git_proxy=host:port`` in
  ``OUTBOUND_PRIVATE_ALLOW`` (the setting the orchestrator reads, never honoured on
  ``AUTH_EDITION=saas``) and it resolves only to RFC1918 / IPv6 ULA addresses.
  Loopback, link-local and cloud metadata addresses are never reached.

The host is resolved here and again by git, so a name that changes between the two
can still slip through; the recorded URL keeps that to the clone a person asked for.
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
import urllib.parse
from typing import FrozenSet, Optional, Tuple

from sandbox_git_host import GitTransferError
from url_guard import blocked_network_for
from worker_config import outbound_private_allow

GIT_PURPOSE = "git_proxy"
_HTTPS_PORT = 443
_SSH_PORT = 22
_ALLOWABLE_PRIVATE = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("fc00::/7"),
)
_AWS_IPV6_IMDS = ipaddress.ip_address("fd00:ec2::254")


def private_git_hosts() -> FrozenSet[Tuple[str, int]]:
    """``(host, port)`` pairs listed as ``git_proxy=host:port``; none on the hosted edition."""
    allowed = set()
    for entry in outbound_private_allow().split(","):
        purpose, _, host_port = entry.strip().partition("=")
        host, _, port = host_port.strip().rpartition(":")
        if purpose.strip() == GIT_PURPOSE and host and port.isdigit():
            allowed.add((host.strip().lower().strip("[]"), int(port)))
    return frozenset(allowed)


def remote_host_port(url: str) -> Tuple[str, int]:
    """The host and port an https, ssh:// or ``user@host:path`` remote connects to."""
    if not url.startswith(("https://", "ssh://")):
        return url.split("@", 1)[1].split(":", 1)[0].lower(), _SSH_PORT
    parts = urllib.parse.urlsplit(url)
    default = _HTTPS_PORT if parts.scheme == "https" else _SSH_PORT
    return (parts.hostname or "").lower(), parts.port or default


def _private_and_allowable(ip: str) -> bool:
    addr = ipaddress.ip_address(ip)
    return addr != _AWS_IPV6_IMDS and any(addr in net for net in _ALLOWABLE_PRIVATE if addr.version == net.version)


def refusal_for(host: str, port: int) -> Optional[str]:
    """Why the worker will not connect to ``host:port`` for git; None when it may."""
    if not host:
        return "the remote names no host"
    try:
        infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
    except (OSError, UnicodeError, ValueError):
        return f"{host} could not be resolved"
    listed = (host, port) in private_git_hosts()
    for *_, sockaddr in infos:
        ip = str(sockaddr[0])
        blocked = blocked_network_for(ip)
        if blocked and not (listed and blocked != "invalid" and _private_and_allowable(ip)):
            return f"{host} resolves to a blocked range ({blocked})"
    return None if infos else f"{host} could not be resolved"


async def guard_remote(url: str) -> None:
    """Refuse a clone remote whose host is not a public address or a listed private git server."""
    host, port = remote_host_port(url)
    reason = await asyncio.to_thread(refusal_for, host, port)
    if reason:
        raise GitTransferError(f"With command isolation on, this git remote is refused: {reason}.")
