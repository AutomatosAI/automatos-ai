"""PRD-309 Wave 2: the servers a Credential Store credential bound to telemetry datasources is sent to.

Since 23 Dec 2026 a credential bound by id to a telemetry datasource is sent only to the servers (``origin_of``:
scheme, host and port) it was bound for, kept in ``telemetry_credential_servers`` (``TelemetryCredentialServer``).

* A bind, on create or update, takes the credential's row ``FOR UPDATE`` (``credential_binding``), then checks the
  server (``bind_server``) and writes it in the same transaction, so two binds of one credential never interleave.
* With servers written, a bind to any other server is refused (``NOT_ITS_SERVER``): that datasource takes its secret
  entered again, or a credential made for it. Nothing else is ever added.
* With none written yet (a credential bound before the table was filled), the servers of the datasources using it
  stand in: a bind to another server is refused, never allowed. A credential nobody uses yet takes its first server.
* A run reads the written servers (``recorded_servers``) and is refused when its server is not one of them.

The migration ``prd300_credential_servers_20261223`` writes the servers of the datasources already bound.
"""
from __future__ import annotations

from typing import Any, FrozenSet, Optional

from sqlalchemy.orm import Session

from core.models.dashboards import TelemetryCredentialServer, TelemetryDatasource
from services.dashboards.telemetry.http_client import TelemetryHttpError, url_origin
from services.module_host.module_pages import UNFIT, PageProblem

NOT_ITS_SERVER = ("This credential is sent to another server, so it is not bound to this one. Enter this "
                  "datasource's secret, or bind a credential made for this server.")


def origin_of(base_url: Optional[str]) -> Optional[str]:
    """``scheme://host:port`` of a datasource's address, the port filled in; ``None`` for one that does not parse."""
    try:
        scheme, host, port = url_origin(str(base_url or ""))
    except TelemetryHttpError:
        return None
    return f"{scheme}://{host}:{port}"


def recorded_servers(db: Session, workspace_id: Any, credential_id: int) -> FrozenSet[str]:
    """The servers written for the credential in its workspace."""
    rows = (
        db.query(TelemetryCredentialServer.origin)
        .filter(
            TelemetryCredentialServer.workspace_id == workspace_id,
            TelemetryCredentialServer.credential_id == int(credential_id),
        )
        .all()
    )
    return frozenset(str(origin) for (origin,) in rows)


def _servers_in_use(db: Session, workspace_id: Any, credential_id: int) -> FrozenSet[str]:
    """The servers of the workspace's datasources bound to the credential now."""
    rows = (
        db.query(TelemetryDatasource.base_url)
        .filter(
            TelemetryDatasource.workspace_id == workspace_id,
            TelemetryDatasource.credential_id == int(credential_id),
        )
        .all()
    )
    origins = (origin_of(base_url) for (base_url,) in rows)
    return frozenset(origin for origin in origins if origin)


def _checked_server(db: Session, workspace_id: Any, credential_id: int, base_url: str) -> str:
    """The server of ``base_url`` once the credential may be bound to it (module docstring); refused otherwise."""
    origin = origin_of(base_url)
    recorded = recorded_servers(db, workspace_id, credential_id)
    allowed = recorded or _servers_in_use(db, workspace_id, credential_id)
    if origin is None or (allowed and origin not in allowed):
        raise PageProblem(UNFIT, NOT_ITS_SERVER)
    return origin


def bind_server(db: Session, workspace_id: Any, credential_id: int, base_url: str, bound_by: Any) -> None:
    """Check that the credential may be sent to ``base_url``'s server and write that server when it is not written
    yet, in the caller's transaction. The caller holds the credential's row ``FOR UPDATE``."""
    origin = _checked_server(db, workspace_id, credential_id, base_url)
    written = (
        db.query(TelemetryCredentialServer)
        .filter(
            TelemetryCredentialServer.workspace_id == workspace_id,
            TelemetryCredentialServer.credential_id == int(credential_id),
            TelemetryCredentialServer.origin == origin,
        )
        .first()
    )
    if written is None:
        db.add(TelemetryCredentialServer(workspace_id=workspace_id, credential_id=int(credential_id), origin=origin,
                                         created_by=bound_by if isinstance(bound_by, int) else None))
        db.flush()


__all__ = ["NOT_ITS_SERVER", "bind_server", "origin_of", "recorded_servers"]
