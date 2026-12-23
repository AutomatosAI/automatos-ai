"""PRD-309 Wave 2: the servers a Credential Store credential bound to telemetry datasources is sent to.

Since 23 Dec 2026 a credential bound by id to a telemetry datasource is tied to the servers (``origin_of``: scheme,
host and port) it was bound for. Each bind writes the servers the credential is then sent to into its own append-only
credential audit history (``BOUND_ACTION``), which no route edits. A later bind, on create or update, to a server the
credential is not sent to is refused (``NOT_ITS_SERVER``): that datasource takes its secret entered again, or a
credential made for it. A credential bound before 23 Dec 2026 has no servers written yet; its servers are those of the
datasources using it, and its first bind writes them.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, FrozenSet, Iterable, Optional

from sqlalchemy.orm import Session

from core.models.credentials import CredentialAuditLog
from core.models.dashboards import TelemetryDatasource
from services.dashboards.telemetry.http_client import TelemetryHttpError, url_origin
from services.module_host.module_pages import UNFIT, PageProblem

BOUND_ACTION = "telemetry_bound"
SERVICE_NAME = "telemetry_datasource"
ORIGIN_KEY = "origin"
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
    """The servers written into the credential's audit history by its binds."""
    rows = (
        db.query(CredentialAuditLog.audit_metadata)
        .filter(
            CredentialAuditLog.credential_id == int(credential_id),
            CredentialAuditLog.workspace_id == workspace_id,
            CredentialAuditLog.action == BOUND_ACTION,
        )
        .all()
    )
    found = (meta.get(ORIGIN_KEY) for (meta,) in rows if isinstance(meta, dict))
    return frozenset(str(origin) for origin in found if origin)


def _servers_in_use(db: Session, workspace_id: Any, credential_id: int, leaving_out: Any) -> FrozenSet[str]:
    """The servers of the workspace's datasources bound to the credential, but ``leaving_out``'s."""
    query = db.query(TelemetryDatasource.id, TelemetryDatasource.base_url).filter(
        TelemetryDatasource.workspace_id == workspace_id,
        TelemetryDatasource.credential_id == int(credential_id),
    )
    origins = (origin_of(base_url) for ds_id, base_url in query.all() if str(ds_id) != str(leaving_out))
    return frozenset(origin for origin in origins if origin)


def check_bound_server(db: Session, workspace_id: Any, credential_id: int, base_url: str,
                       *, leaving_out: Any = None) -> None:
    """Refuse binding the credential to ``base_url`` when it is sent to other servers and not to this one."""
    servers = recorded_servers(db, workspace_id, credential_id) | _servers_in_use(
        db, workspace_id, credential_id, leaving_out)
    if servers and origin_of(base_url) not in servers:
        raise PageProblem(UNFIT, NOT_ITS_SERVER)


def _audit_row(workspace_id: Any, credential_id: int, origin: str, user_id: Any) -> CredentialAuditLog:
    return CredentialAuditLog(
        credential_id=int(credential_id), workspace_id=workspace_id, action=BOUND_ACTION,
        user_id=str(user_id) if user_id is not None else None, success=True,
        audit_metadata={"service": SERVICE_NAME, ORIGIN_KEY: origin}, created_at=datetime.utcnow(),
    )


def record_bound_servers(db: Session, workspace_id: Any, credential_id: Optional[int], user_id: Any) -> None:
    """After a bind: write every server the credential is now sent to that its audit history does not hold yet."""
    if credential_id is None:
        return
    written = recorded_servers(db, workspace_id, credential_id)
    fresh: Iterable[str] = sorted(_servers_in_use(db, workspace_id, credential_id, None) - written)
    for origin in fresh:
        db.add(_audit_row(workspace_id, credential_id, origin, user_id))
    db.flush()


__all__ = ["BOUND_ACTION", "NOT_ITS_SERVER", "check_bound_server", "origin_of", "record_bound_servers",
           "recorded_servers"]
