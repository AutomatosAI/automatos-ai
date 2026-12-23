"""Where a credential test may connect: the outbound guard, applied to ``CredentialTester``.

A credential's host, port and URLs are whatever a workspace user typed, and the test
runs from the server's own network position. Where several people share the server
(``web_access.destinations_guarded``), every address the name resolves to is checked
against the private, loopback, link-local and metadata ranges and ``WEB_ACCESS_DENY``,
and the test connects to the address that was checked, with the name kept for TLS (SNI
and the certificate check) and, for SSH, the host-key lookup. An HTTP test follows no
redirect, since a hop could land in a blocked range. On a single-operator install the
destination is used as given: testing your own local database is the point there.

PostgreSQL SSL normalization (PRD-318 US-103, D7) also lives here so ``CredentialTester``
(``asyncpg``) and NL2SQL live connections (``psycopg2``) interpret ``ssl_mode``, legacy
``ssl``, and ``allowUnauthorizedCerts`` identically and surface clear SSL refusal reasons.
"""

from __future__ import annotations

from pathlib import Path
import socket
import ssl
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Tuple, Union

from core.security.web_access import (
    OutboundTarget,
    operator_destination_async,
    pinned_request_parts,
)

#: The six canonical PostgreSQL SSL modes.
POSTGRES_SSL_MODES = ("disable", "allow", "prefer", "require", "verify-ca", "verify-full")
#: The Postgres ``ssl`` modes that build a TLS context here; the others leave it to asyncpg.
POSTGRES_TLS_MODES = ("require", "verify-ca", "verify-full")
POSTGRES_TLS_OFF = "disable"
_PG_SSL_FALSE_STRINGS = frozenset({"0", "false", "no", "off", "disable", "disabled", "none"})
_PG_SSL_TRUE_STRINGS = frozenset({"1", "true", "yes", "on", "enable", "enabled"})


@dataclass(frozen=True)
class HttpDestination:
    """An aiohttp request's URL and options, or the guard's ``refusal``."""

    refusal: str = ""
    url: str = ""
    options: Mapping[str, Any] = field(default_factory=dict)


async def http_destination(
    url: str, headers: Optional[Mapping[str, str]] = None, *, purpose: str = "partner",
) -> HttpDestination:
    """The request for ``url`` with ``headers``: refused, pinned (the checked address,
    ``Host`` and ``server_hostname`` = the name, no redirects), or, unguarded, as given."""
    target = await operator_destination_async(url, purpose=purpose)
    if not target.ok:
        return HttpDestination(refusal=target.reason)
    parts = pinned_request_parts(url, target, headers)
    if not target.pinned:
        return HttpDestination(url=url, options={"headers": parts["headers"]})
    options = {"headers": parts["headers"], "server_hostname": target.host, "allow_redirects": False}
    return HttpDestination(url=parts["url"], options=options)


def connect_address(target: OutboundTarget) -> str:
    """The address to open: the checked IP when pinned, else the host as given."""
    return target.ip if target.pinned else target.host


class _NamedTLSContext(ssl.SSLContext):
    """A TLS context that sends ``server_name`` as SNI and checks the certificate
    against it, whatever address the socket was opened to (asyncpg passes the
    address it connected to as the server name)."""

    server_name: str = ""

    def wrap_bio(self, incoming, outgoing, server_side=False, server_hostname=None, session=None):
        return super().wrap_bio(incoming, outgoing, server_side, self.server_name or server_hostname, session)


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in _PG_SSL_TRUE_STRINGS
    return False


def _normalize_ssl_mode_value(raw: Any, *, strict: bool = True) -> str:
    if raw is None:
        return "prefer"
    if isinstance(raw, bool):
        return "require" if raw else "disable"
    if not isinstance(raw, str):
        if strict:
            raise ValueError(
                f"Unsupported PostgreSQL SSL mode: {raw!r}. Expected one of: {', '.join(POSTGRES_SSL_MODES)}."
            )
        return "prefer"
    text = raw.strip().lower().replace("_", "-")
    if not text:
        return "prefer"
    if text in POSTGRES_SSL_MODES:
        return text
    if text in _PG_SSL_FALSE_STRINGS:
        return "disable"
    if text in _PG_SSL_TRUE_STRINGS:
        return "require"
    if strict:
        raise ValueError(
            f"Unsupported PostgreSQL SSL mode: {raw!r}. Expected one of: {', '.join(POSTGRES_SSL_MODES)}."
        )
    return "prefer"


def normalize_postgres_ssl(credentials: Mapping[str, Any], *, strict: bool = True) -> Tuple[str, bool]:
    """Turn saved Postgres credential fields (``ssl_mode``, legacy ``ssl``, ``allowUnauthorizedCerts``)
    into ``(ssl_mode, allow_unauthorized)`` for both ``asyncpg`` and ``psycopg2`` (PRD-318 US-103)."""
    raw_mode = credentials.get("ssl_mode")
    if raw_mode is None or (isinstance(raw_mode, str) and not raw_mode.strip()):
        raw_mode = credentials.get("ssl")
    mode = _normalize_ssl_mode_value(raw_mode, strict=strict)
    allow_unauthorized = _as_bool(credentials.get("allowUnauthorizedCerts"))
    return mode, allow_unauthorized


def _system_ca_bundle() -> str:
    """Path to the trusted CA bundle for libpq ``sslrootcert`` (Python's ``ssl`` honors ``SSL_CERT_FILE``)."""
    paths = ssl.get_default_verify_paths()
    for candidate in (paths.cafile, paths.openssl_cafile):
        if candidate and Path(candidate).is_file():
            return candidate
    return "system"


def postgres_tls(ssl_mode: str, allow_unauthorized: bool, server_name: str) -> Union[ssl.SSLContext, bool, str]:
    """asyncpg's ``ssl`` argument for ``ssl_mode``: False to disable, ``"allow"`` for allow,
    ``"prefer"`` explicitly for ``prefer`` (so ``PGSSLMODE`` in the process environment cannot
    silently diverge from psycopg2), else a context named for ``server_name`` that checks the
    certificate unless ``require`` or ``allow_unauthorized``. ``verify-ca`` checks the name too
    (D7): the CAs trusted here are the public ones, which sign for anybody."""
    mode = _normalize_ssl_mode_value(ssl_mode, strict=True)
    if mode == POSTGRES_TLS_OFF:
        return False
    if mode in ("allow", "prefer"):
        return mode
    context = _NamedTLSContext(ssl.PROTOCOL_TLS_CLIENT)
    context.load_default_certs(ssl.Purpose.SERVER_AUTH)
    context.server_name = server_name
    if allow_unauthorized or mode == "require":
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
    return context


def postgres_psycopg2_ssl_args(credentials: Mapping[str, Any]) -> Dict[str, str]:
    """libpq/psycopg2 ``connect_args`` for PostgreSQL SSL matching :func:`postgres_tls` (PRD-318 US-103, D7).

    * ``verify-ca`` maps to ``verify-full`` (D7: public CAs must verify hostname too).
    * ``allowUnauthorizedCerts=True`` downgrades ``verify-ca`` / ``verify-full`` to ``require``.
    * ``verify-full`` passes ``sslrootcert`` pointing to the system CA bundle so libpq does not
      require ``~/.postgresql/root.crt``.
    """
    mode, allow_unauthorized = normalize_postgres_ssl(credentials)
    if mode in ("verify-ca", "verify-full"):
        if allow_unauthorized:
            return {"sslmode": "require"}
        return {"sslmode": "verify-full", "sslrootcert": _system_ca_bundle()}
    return {"sslmode": mode}


def _exception_chain(err: BaseException) -> Tuple[BaseException, ...]:
    seen: list[BaseException] = []
    cur: Optional[BaseException] = err
    while cur is not None and len(seen) < 8 and cur not in seen:
        seen.append(cur)
        orig = getattr(cur, "orig", None)
        if isinstance(orig, BaseException) and orig not in seen:
            cur = orig
        else:
            cur = cur.__cause__ or cur.__context__
    return tuple(seen)


def explain_postgres_ssl_error(
    err: BaseException,
    ssl_mode: str,
    allow_unauthorized: bool = False,
) -> Optional[str]:
    """Return a plain-language sentence when ``err`` is a PostgreSQL SSL refusal, else None."""
    mode = _normalize_ssl_mode_value(ssl_mode, strict=False)
    chain = _exception_chain(err)
    combined = " ".join(str(exc) for exc in chain).lower()
    if "does not support ssl" in combined or "ssl was required" in combined or "rejected ssl upgrade" in combined:
        return "The server does not support SSL, and this sign-in requires it."
    if mode == POSTGRES_TLS_OFF and (
        ("pg_hba.conf" in combined and ("no encryption" in combined or "ssl off" in combined))
        or "requires ssl" in combined
        or "ssl is required" in combined
    ):
        return "The server requires SSL, and this sign-in has SSL disabled."
    cert_markers = (
        "certificate verify failed", "self-signed certificate", "self signed certificate",
        "hostname mismatch", "does not match host name", "does not match ip address",
        "certificate has expired", "unable to get local issuer certificate", "unknown ca",
        "root certificate file", "server certificate for", "server common name",
    )
    if any(isinstance(exc, ssl.SSLCertVerificationError) for exc in chain) or any(m in combined for m in cert_markers):
        return "The server's SSL certificate is not trusted or does not match the host name."
    if any(isinstance(exc, ssl.SSLError) for exc in chain) or "ssl error" in combined or "ssl handshake" in combined:
        return "The SSL connection to the server failed."
    if mode in POSTGRES_TLS_MODES and not allow_unauthorized and "ssl" in combined and "certificate" in combined:
        return "The server's SSL certificate is not trusted or does not match the host name."
    return None


def ssh_socket(target: OutboundTarget) -> Optional[socket.socket]:
    """For paramiko's ``sock=``: a connection to the checked address when pinned, so
    the host key is still looked up under the name; None to let paramiko connect."""
    if not target.pinned:
        return None
    return socket.create_connection((target.ip, target.port))


__all__ = [
    "HttpDestination",
    "POSTGRES_SSL_MODES",
    "POSTGRES_TLS_MODES",
    "POSTGRES_TLS_OFF",
    "connect_address",
    "explain_postgres_ssl_error",
    "http_destination",
    "normalize_postgres_ssl",
    "postgres_psycopg2_ssl_args",
    "postgres_tls",
    "ssh_socket",
]
