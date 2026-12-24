"""Guarded SQLAlchemy connection builder for user-configured NL2SQL databases.

Every NL2SQL database connection path (introspection, NL2SQL query execution,
value sampling, grounding fact probes, and validated SQL execution) builds its
SQLAlchemy URL and driver ``connect_args`` here:

* On shared-server editions (``web_access.destinations_guarded()`` is True:
  ``saas`` and ``enterprise``), the host and port are resolved and checked via
  ``core.security.web_access.resolve_host(..., purpose="partner")``. Blocked
  targets fail closed with :class:`BlockedDatabaseHostError` before any socket
  is opened, and allowed targets connect to the pinned IP returned by
  ``core.credentials.destinations.connect_address(target)`` while preserving
  TLS hostname verification.
* On single-operator ``local`` installs, DNS is not resolved and the host is
  used as given.
* Credentials are always assembled with :meth:`sqlalchemy.engine.URL.create` so
  special characters in usernames, passwords, or database names cannot alter
  the target host or inject connection query parameters.
* A MySQL connection is read-only for its whole session, so a stored function
  called from a SELECT cannot write, and its binary values arrive as text.
"""
from __future__ import annotations

import ssl
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Tuple

from pymysql.constants import FIELD_TYPE
from pymysql.converters import conversions as PYMYSQL_CONVERSIONS
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL as SAURL

import core.security.web_access as web_access
from core.credentials.destinations import (
    connect_address,
    explain_postgres_ssl_error,
    normalize_postgres_ssl,
    postgres_psycopg2_ssl_args,
)

_DIALECT_SPECS: Dict[str, Tuple[str, str, int]] = {
    "postgres": ("postgres", "postgresql+psycopg2", 5432),
    "mysql": ("mysql", "mysql+pymysql", 3306),
}
_SSL_DISABLED_VALUES = frozenset({"", "0", "false", "no", "off", "disable", "disabled", "none"})
_SSL_NO_VERIFY_VALUES = frozenset({"require"})
_MYSQL_READ_ONLY_SESSION = "SET SESSION TRANSACTION READ ONLY"


def _bit_as_int(value: bytes) -> int:
    """A BIT column's bytes as a number, so BIT(1), MySQL's usual boolean, reads 0 or 1."""
    return int.from_bytes(value, "big")


def _binary_as_hex(value: Any) -> Any:
    """Binary bytes as hex, as MySQL's HEX() shows them; text, already decoded, unchanged."""
    return value.hex() if isinstance(value, bytes) else value


# A result row is sent as JSON, which has no bytes: a BINARY(16) id would fail the answer.
_MYSQL_CONVERSIONS = {
    **PYMYSQL_CONVERSIONS,
    FIELD_TYPE.BIT: _bit_as_int,
    **{kind: _binary_as_hex for kind in (
        FIELD_TYPE.STRING, FIELD_TYPE.VAR_STRING, FIELD_TYPE.VARCHAR, FIELD_TYPE.TINY_BLOB,
        FIELD_TYPE.BLOB, FIELD_TYPE.MEDIUM_BLOB, FIELD_TYPE.LONG_BLOB, FIELD_TYPE.GEOMETRY)},
}


class BlockedDatabaseHostError(ValueError):
    """Raised when an NL2SQL database host is refused by the outbound guard."""


class DatabaseSSLError(ValueError):
    """Raised when a PostgreSQL connection is refused because of its SSL settings."""


def wrap_postgres_ssl_error(
    err: BaseException,
    credentials: Mapping[str, Any],
    dialect: str,
) -> DatabaseSSLError | None:
    """Translate a PostgreSQL driver SSL refusal into :class:`DatabaseSSLError`, else None."""
    if not (dialect or "").strip().lower().startswith("postgres"):
        return None
    ssl_mode, allow_unauthorized = normalize_postgres_ssl(credentials, strict=False)
    reason = explain_postgres_ssl_error(err, ssl_mode, allow_unauthorized)
    return DatabaseSSLError(reason) if reason else None


@dataclass(frozen=True)
class GuardedDBConnection:
    """Validated SQLAlchemy URL and driver ``connect_args`` for a database source."""

    url: SAURL
    connect_args: Dict[str, Any]
    target: web_access.OutboundTarget


class _PinnedServerSSLContext(ssl.SSLContext):
    """SSLContext that sends and verifies ``server_name`` even when connected to a pinned IP."""

    server_name: str = ""

    def wrap_socket(self, sock, server_side=False, do_handshake_on_connect=True,
                    suppress_ragged_eofs=True, server_hostname=None, session=None):
        return super().wrap_socket(
            sock,
            server_side=server_side,
            do_handshake_on_connect=do_handshake_on_connect,
            suppress_ragged_eofs=suppress_ragged_eofs,
            server_hostname=self.server_name or server_hostname,
            session=session,
        )


def _normalize_dialect(dialect: str) -> Tuple[str, str, int]:
    norm = (dialect or "").strip().lower()
    for prefix, spec in _DIALECT_SPECS.items():
        if norm.startswith(prefix):
            return spec
    raise ValueError(f"Unsupported dialect: {dialect}")


def _parse_port(raw_port: Any, default_port: int) -> int:
    if raw_port is None or (isinstance(raw_port, str) and not raw_port.strip()):
        return default_port
    if isinstance(raw_port, bool):
        raise ValueError("Invalid database port")
    try:
        port = int(raw_port)
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid database port") from exc
    if not 1 <= port <= web_access.MAX_PORT:
        raise ValueError("Invalid database port")
    return port


def _mysql_ssl_context(credentials: Mapping[str, Any], server_name: str) -> ssl.SSLContext | None:
    raw_ssl = credentials.get("ssl")
    if raw_ssl is None:
        raw_ssl = credentials.get("ssl_enabled")  # the MySQL credential form's own name for it
    if raw_ssl is None or raw_ssl is False:
        return None
    if isinstance(raw_ssl, ssl.SSLContext):
        return raw_ssl
    mode = str(raw_ssl).strip().lower() if not isinstance(raw_ssl, bool) else "verify-full"
    if mode in _SSL_DISABLED_VALUES:
        return None
    ctx = _PinnedServerSSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.load_default_certs(ssl.Purpose.SERVER_AUTH)
    ctx.server_name = server_name
    if credentials.get("allowUnauthorizedCerts") or mode in _SSL_NO_VERIFY_VALUES:
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
    return ctx


def build_guarded_db_connection(
    credentials: Mapping[str, Any],
    dialect: str,
) -> GuardedDBConnection:
    """Validate host/port against ``web_access`` and build a safe SQLAlchemy URL."""
    kind, drivername, default_port = _normalize_dialect(dialect)
    raw_host = credentials.get("host")
    host = str(raw_host).strip().strip("[]") if raw_host is not None else ""
    if not host:
        raise ValueError("Database host is required")
    port = _parse_port(credentials.get("port"), default_port)

    if web_access.destinations_guarded():
        target = web_access.resolve_host(host, port, purpose="partner")
        if not target.ok:
            raise BlockedDatabaseHostError(f"Database host is not allowed: {target.reason}")
    else:
        target = web_access.OutboundTarget(True, "OK", host, "", port)

    connect_args: Dict[str, Any] = {}
    if kind == "postgres":
        url_host = target.host if target.pinned else connect_address(target)
        if target.pinned:
            # libpq connects to hostaddr (no DNS) while verifying TLS against host.
            connect_args["hostaddr"] = connect_address(target)
        connect_args.update(postgres_psycopg2_ssl_args(credentials))
    else:
        url_host = connect_address(target)
        connect_args.update(init_command=_MYSQL_READ_ONLY_SESSION, conv=_MYSQL_CONVERSIONS)
        ssl_ctx = _mysql_ssl_context(credentials, target.host)
        if ssl_ctx is not None:
            connect_args["ssl"] = ssl_ctx

    url = SAURL.create(
        drivername=drivername,
        username=credentials.get("user") or credentials.get("username"),
        password=credentials.get("password"),
        host=url_host,
        port=port,
        database=credentials.get("database"),
    )
    return GuardedDBConnection(url=url, connect_args=connect_args, target=target)


def mysql_connection_test(credentials: Mapping[str, Any]) -> Dict[str, Any]:
    """Test a MySQL credential over the connection a MySQL source uses, as the credential
    tester answers: ``success``, ``message`` and ``details``. Blocking: run it on a thread."""
    try:
        spec = build_guarded_db_connection(credentials, "mysql")
        engine = create_engine(spec.url, connect_args=spec.connect_args)
        try:
            with engine.connect() as conn:
                version = conn.execute(text("SELECT VERSION()")).scalar()
        finally:
            engine.dispose()
    except Exception as err:  # noqa: BLE001 - every failure is the test's answer
        reason = str(getattr(err, "orig", None) or err)
        return {"success": False, "message": f"MySQL connection failed: {reason}", "details": {"error": reason}}
    return {
        "success": True,
        "message": "MySQL connection successful",
        "details": {"version": version, "host": credentials.get("host"), "database": credentials.get("database")},
    }
