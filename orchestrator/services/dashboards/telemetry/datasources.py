"""PRD-308 §5.1–§5.2: workspace-scoped telemetry datasource CRUD, validation, and feed execution."""
from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from uuid import UUID

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from config import config
from core import editions
from core.credentials.encryption import EncryptionKeyError, get_encryption_service
from core.models.dashboards import (
    DATASOURCE_NAME_MAX,
    Dashboard,
    DashboardFeedValue,
    TelemetryDatasource,
)
from core.models.module_host import PAGE_OWNER_DASHBOARD, PAGE_SHOWN, PAGE_WAITING, PageDocument
from services.a2ui_pages.document import feeds_of
from services.dashboards.access import DASHBOARD_PAGE, check_manager
from services.dashboards.feed_rows import STATUS_PENDING, utc_now
from services.dashboards.feeds.definition import EVERY_MAX_SECONDS, KIND_DATASOURCE, Feed
from services.dashboards.feeds.problem import STATUS_FAILED, STATUS_NOT_CONNECTED, STATUS_UNAVAILABLE, FeedProblem
from services.dashboards.telemetry.adapters import (
    ENGINES,
    DatasourceTarget,
    describe_datasource_metadata_async,
    describe_datasource_metadata_sync,
)
from services.dashboards.telemetry.http_client import (
    AUTH_MODES,
    TelemetryHttpError,
    TelemetryUrlRefused,
    resolve_telemetry_target,
    resolve_telemetry_target_async,
)
from services.dashboards.telemetry.label_enforcer import (
    QueryScopeRefused,
    enforce_query_tenant,
    validate_tenant_scope,
)
from services.module_host.module_pages import CONFLICT, NOT_FOUND, UNFIT, PageCaller, PageProblem

TELEMETRY_OFF = "Live telemetry datasources are switched off on this install."
NOT_FOUND_MSG = "Telemetry datasource not found in this workspace."
NAME_TAKEN_MSG = "A telemetry datasource with that name already exists in this workspace."
REMOVED_FEED_MSG = "The telemetry datasource used by this feed was removed."
DISABLED_FEED_MSG = "The telemetry datasource '{name}' is disabled."
MISSING_DS_MSG = "The feed '{key}' names a telemetry datasource that does not exist in this workspace."
ENGINE_MISMATCH_MSG = "The feed '{key}' asks for engine '{want}', but datasource '{name}' uses '{have}'."
MIN_INTERVAL_MSG = "The feed '{key}' runs every {every}s, below the datasource minimum of {floor}s."


class DatasourceInUseError(Exception):
    """Raised when deleting a datasource still referenced by dashboards without ``force=True``."""

    def __init__(self, dependent_dashboards: List[Dict[str, str]]) -> None:
        self.dependent_dashboards = dependent_dashboards
        super().__init__(
            f"Telemetry datasource is referenced by {len(dependent_dashboards)} dashboard(s); "
            "pass force=true to delete and mark dependent feeds not_connected."
        )


@dataclass(frozen=True)
class NewDatasource:
    name: str
    engine: str
    base_url: str
    tenant_label: str
    tenant_values: Sequence[str]
    auth_mode: str = "none"
    credential: Optional[str] = None
    min_interval_seconds: Optional[int] = None
    is_enabled: bool = True


def telemetry_min_interval_seconds() -> int:
    """Edition-aware minimum datasource refresh interval (D3 / PRD-277 compliant)."""
    if editions.current().hosts_automatos_cloud:
        return max(1, int(config.DASHBOARD_TELEMETRY_MIN_SECONDS_SAAS))
    return max(1, int(config.DASHBOARD_TELEMETRY_MIN_SECONDS_LOCAL))


def _parse_uuid(raw: Any) -> Optional[UUID]:
    if isinstance(raw, UUID):
        return raw
    try:
        return UUID(str(raw))
    except (TypeError, ValueError):
        return None


def _encrypt_secret(secret: Optional[str]) -> Optional[str]:
    if secret is None or not str(secret).strip():
        return None
    try:
        return get_encryption_service().encrypt(str(secret))
    except EncryptionKeyError as exc:
        raise PageProblem(UNFIT, "Could not encrypt datasource credential on this install.") from exc


def _decrypt_secret(ciphertext: Optional[str]) -> Optional[str]:
    if not ciphertext:
        return None
    return get_encryption_service().decrypt(ciphertext)


def datasource_view(row: TelemetryDatasource) -> Dict[str, Any]:
    """Redacted public view of one datasource (never includes ``credential_encrypted``)."""
    return {
        "id": str(row.id),
        "workspace_id": str(row.workspace_id),
        "name": row.name,
        "engine": row.engine,
        "base_url": row.base_url,
        "auth_mode": row.auth_mode,
        "has_credential": bool(row.credential_encrypted),
        "tenant_label": row.tenant_label,
        "tenant_values": list(row.tenant_values or []),
        "min_interval_seconds": row.min_interval_seconds,
        "is_enabled": bool(row.is_enabled),
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
    }


def _target_of(row: TelemetryDatasource) -> DatasourceTarget:
    return DatasourceTarget(
        connection_id=str(row.id),
        workspace_id=str(row.workspace_id),
        name=row.name,
        engine=row.engine,
        base_url=row.base_url,
        auth_mode=row.auth_mode,
        credential=_decrypt_secret(row.credential_encrypted),
        tenant_label=row.tenant_label,
        tenant_values=tuple(str(v) for v in (row.tenant_values or [])),
    )


def _validate_fields(
    *,
    name: str,
    engine: str,
    base_url: str,
    auth_mode: str,
    tenant_label: str,
    tenant_values: Sequence[str],
    min_interval_seconds: Optional[int],
) -> Tuple[str, str, str, str, str, List[str], Optional[int]]:
    clean_name = (name or "").strip()
    if not clean_name or len(clean_name) > DATASOURCE_NAME_MAX:
        raise PageProblem(UNFIT, f"Datasource name must be 1 to {DATASOURCE_NAME_MAX} characters.")
    clean_engine = (engine or "").strip().lower()
    if clean_engine not in ENGINES:
        raise PageProblem(UNFIT, f"Unsupported datasource engine {engine!r}; use one of {', '.join(ENGINES)}.")
    clean_auth = (auth_mode or "none").strip().lower()
    if clean_auth not in AUTH_MODES:
        raise PageProblem(UNFIT, f"Unsupported auth_mode {auth_mode!r}; use one of {', '.join(AUTH_MODES)}.")
    try:
        clean_label, clean_values = validate_tenant_scope(tenant_label, tenant_values)
    except QueryScopeRefused as exc:
        raise PageProblem(UNFIT, str(exc)) from None
    clean_url = (base_url or "").strip().rstrip("/")
    try:
        resolve_telemetry_target(clean_url)
    except TelemetryUrlRefused as exc:
        raise PageProblem(UNFIT, str(exc)) from None
    floor = telemetry_min_interval_seconds()
    clean_min: Optional[int] = None
    if min_interval_seconds is not None:
        if isinstance(min_interval_seconds, bool) or not isinstance(min_interval_seconds, int):
            raise PageProblem(UNFIT, "min_interval_seconds must be an integer.")
        if not floor <= min_interval_seconds <= EVERY_MAX_SECONDS:
            raise PageProblem(UNFIT, f"min_interval_seconds must be between {floor} and {EVERY_MAX_SECONDS}.")
        clean_min = min_interval_seconds
    return clean_name, clean_engine, clean_url, clean_auth, clean_label, list(clean_values), clean_min


def _get_row(db: Session, workspace_id: Any, datasource_id: Any) -> TelemetryDatasource:
    parsed = _parse_uuid(datasource_id)
    if parsed is None:
        raise PageProblem(NOT_FOUND, NOT_FOUND_MSG)
    row = (
        db.query(TelemetryDatasource)
        .filter(TelemetryDatasource.workspace_id == workspace_id, TelemetryDatasource.id == parsed)
        .first()
    )
    if row is None:
        raise PageProblem(NOT_FOUND, NOT_FOUND_MSG)
    return row


def list_datasources(db: Session, workspace_id: Any) -> List[Dict[str, Any]]:
    rows = (
        db.query(TelemetryDatasource)
        .filter(TelemetryDatasource.workspace_id == workspace_id)
        .order_by(TelemetryDatasource.name.asc())
        .all()
    )
    return [datasource_view(row) for row in rows]


def create_datasource(db: Session, caller: PageCaller, spec: NewDatasource) -> Dict[str, Any]:
    check_manager(caller)
    name, engine, base_url, auth_mode, label, values, min_iv = _validate_fields(
        name=spec.name,
        engine=spec.engine,
        base_url=spec.base_url,
        auth_mode=spec.auth_mode,
        tenant_label=spec.tenant_label,
        tenant_values=spec.tenant_values,
        min_interval_seconds=spec.min_interval_seconds,
    )
    row = TelemetryDatasource(
        workspace_id=caller.workspace_id,
        name=name,
        engine=engine,
        base_url=base_url,
        auth_mode=auth_mode,
        credential_encrypted=_encrypt_secret(spec.credential),
        tenant_label=label,
        tenant_values=values,
        min_interval_seconds=min_iv,
        is_enabled=bool(spec.is_enabled),
        created_by=caller.user_id,
    )
    db.add(row)
    try:
        db.flush()
    except IntegrityError:
        raise PageProblem(CONFLICT, NAME_TAKEN_MSG) from None
    return datasource_view(row)


def _dependent_feeds(
    db: Session, workspace_id: Any, datasource_id: str, *, include_waiting: bool = True
) -> Tuple[List[Dict[str, str]], List[Tuple[UUID, str]]]:
    """Return ``(dependent_dashboards, [(dashboard_uuid, feed_key), ...])`` referencing ``datasource_id``."""
    statuses = (PAGE_SHOWN, PAGE_WAITING) if include_waiting else (PAGE_SHOWN,)
    docs = (
        db.query(PageDocument.owner_id, PageDocument.document)
        .filter(
            PageDocument.workspace_id == workspace_id,
            PageDocument.owner_kind == PAGE_OWNER_DASHBOARD,
            PageDocument.page_id == DASHBOARD_PAGE,
            PageDocument.status.in_(statuses),
        )
        .all()
    )
    matched_dash_ids: set[UUID] = set()
    feed_pairs: List[Tuple[UUID, str]] = []
    for owner_id, doc in docs:
        dash_uuid = _parse_uuid(owner_id)
        if dash_uuid is None:
            continue
        for key, definition in feeds_of(doc).items():
            source = definition.get("source") if isinstance(definition, Mapping) else None
            if (
                isinstance(source, Mapping)
                and source.get("kind") == KIND_DATASOURCE
                and str(source.get("connection_id") or "") == datasource_id
            ):
                matched_dash_ids.add(dash_uuid)
                feed_pairs.append((dash_uuid, key))
    if not matched_dash_ids:
        return [], []
    dashboards = (
        db.query(Dashboard.id, Dashboard.title)
        .filter(Dashboard.workspace_id == workspace_id, Dashboard.id.in_(matched_dash_ids))
        .order_by(Dashboard.title.asc())
        .all()
    )
    return [{"id": str(d_id), "title": title} for d_id, title in dashboards], feed_pairs


def _purge_dependent_cache(db: Session, workspace_id: Any, datasource_id: str, now: datetime) -> int:
    """Clear cached ``dashboard_feed_values`` for feeds pointing at ``datasource_id``."""
    _, pairs = _dependent_feeds(db, workspace_id, datasource_id, include_waiting=False)
    if not pairs:
        return 0
    purged = 0
    for dash_id, feed_key in set(pairs):
        row = (
            db.query(DashboardFeedValue)
            .filter(
                DashboardFeedValue.workspace_id == workspace_id,
                DashboardFeedValue.dashboard_id == dash_id,
                DashboardFeedValue.feed_key == feed_key,
            )
            .first()
        )
        if row is not None:
            row.data = None
            row.status = STATUS_PENDING
            row.fetched_at = None
            row.error = None
            row.failures = 0
            row.next_run_at = now
            purged += 1
    db.flush()
    return purged


def update_datasource(
    db: Session,
    caller: PageCaller,
    datasource_id: str,
    patch: Mapping[str, Any],
) -> Dict[str, Any]:
    """Update a datasource; omitted credential keeps existing secret, explicit ``None`` clears it.

    Changing ``base_url``, ``tenant_label``, or ``tenant_values`` immediately purges cached
    ``dashboard_feed_values`` for dependent feeds so stale data from an old endpoint/tenant
    is never served.
    """
    check_manager(caller)
    row = _get_row(db, caller.workspace_id, datasource_id)
    new_name = patch["name"] if "name" in patch and patch["name"] is not None else row.name
    new_url = patch["base_url"] if "base_url" in patch and patch["base_url"] is not None else row.base_url
    new_auth = patch["auth_mode"] if "auth_mode" in patch and patch["auth_mode"] is not None else row.auth_mode
    new_label = patch["tenant_label"] if "tenant_label" in patch and patch["tenant_label"] is not None else row.tenant_label
    new_values = patch["tenant_values"] if "tenant_values" in patch and patch["tenant_values"] is not None else row.tenant_values
    new_min = patch["min_interval_seconds"] if "min_interval_seconds" in patch else row.min_interval_seconds

    name, _eng, base_url, auth_mode, label, values, min_iv = _validate_fields(
        name=new_name,
        engine=row.engine,
        base_url=new_url,
        auth_mode=new_auth,
        tenant_label=new_label,
        tenant_values=new_values,
        min_interval_seconds=new_min,
    )
    scope_changed = (
        base_url != row.base_url
        or label != row.tenant_label
        or list(values) != list(row.tenant_values or [])
    )
    row.name = name
    row.base_url = base_url
    row.auth_mode = auth_mode
    row.tenant_label = label
    row.tenant_values = values
    row.min_interval_seconds = min_iv
    if "is_enabled" in patch and patch["is_enabled"] is not None:
        row.is_enabled = bool(patch["is_enabled"])
    if "credential" in patch:
        row.credential_encrypted = _encrypt_secret(patch["credential"])
    row.updated_at = utc_now()
    try:
        db.flush()
    except IntegrityError:
        raise PageProblem(CONFLICT, NAME_TAKEN_MSG) from None
    if scope_changed:
        _purge_dependent_cache(db, caller.workspace_id, str(row.id), utc_now())
    return datasource_view(row)


def delete_datasource(db: Session, caller: PageCaller, datasource_id: str, *, force: bool = False) -> Dict[str, Any]:
    check_manager(caller)
    row = _get_row(db, caller.workspace_id, datasource_id)
    dependents, pairs = _dependent_feeds(db, caller.workspace_id, str(row.id), include_waiting=True)
    if dependents and not force:
        raise DatasourceInUseError(dependents)
    if pairs:
        for dash_id, feed_key in set(pairs):
            fv = (
                db.query(DashboardFeedValue)
                .filter(
                    DashboardFeedValue.workspace_id == caller.workspace_id,
                    DashboardFeedValue.dashboard_id == dash_id,
                    DashboardFeedValue.feed_key == feed_key,
                )
                .first()
            )
            if fv is not None:
                fv.status = STATUS_NOT_CONNECTED
                fv.data = None
                fv.error = REMOVED_FEED_MSG
    db.delete(row)
    db.flush()
    return {"deleted": True, "id": str(row.id), "affected_feeds": len(set(pairs))}


def load_datasource_target(db: Session, workspace_id: Any, datasource_id: str) -> DatasourceTarget:
    row = _get_row(db, workspace_id, datasource_id)
    return _target_of(row)


async def test_datasource_async(target: DatasourceTarget) -> Dict[str, Any]:
    """Run a pinned, read-only D7 metadata probe against ``target``."""
    started = time.monotonic()
    try:
        await resolve_telemetry_target_async(target.base_url)
        outline = await describe_datasource_metadata_async(target)
        took_ms = int((time.monotonic() - started) * 1000)
        return {
            "ok": True,
            "engine": target.engine,
            "metric_count": len(outline["metric_names"]),
            "label_count": len(outline["label_keys"]),
            "values_hidden": True,
            "took_ms": took_ms,
            "error": None,
        }
    except (TelemetryHttpError, QueryScopeRefused) as exc:
        took_ms = int((time.monotonic() - started) * 1000)
        return {
            "ok": False,
            "engine": target.engine,
            "metric_count": 0,
            "label_count": 0,
            "values_hidden": True,
            "took_ms": took_ms,
            "error": str(exc),
        }


def datasource_metadata_sync(db: Session, workspace_id: Any, datasource_id: str) -> Dict[str, Any]:
    """D7 metadata outline for ``GET /api/dashboards/sources?datasource=<id>``."""
    target = load_datasource_target(db, workspace_id, datasource_id)
    try:
        return describe_datasource_metadata_sync(target)
    except (TelemetryHttpError, QueryScopeRefused) as exc:
        raise PageProblem(UNFIT, str(exc)) from None


def datasource_feed_problem(db: Session, workspace_id: Any, feed: Feed) -> Optional[FeedProblem]:
    """Validate workspace ownership, enabled state, min interval, and tenant query scope."""
    if not config.DASHBOARD_TELEMETRY_ENABLED:
        return FeedProblem(STATUS_UNAVAILABLE, TELEMETRY_OFF)
    conn_id = _parse_uuid(feed.source.get("connection_id"))
    if conn_id is None:
        return FeedProblem(STATUS_NOT_CONNECTED, MISSING_DS_MSG.format(key=feed.key))
    row = (
        db.query(TelemetryDatasource)
        .filter(TelemetryDatasource.workspace_id == workspace_id, TelemetryDatasource.id == conn_id)
        .first()
    )
    if row is None:
        return FeedProblem(STATUS_NOT_CONNECTED, MISSING_DS_MSG.format(key=feed.key))
    if not row.is_enabled:
        return FeedProblem(STATUS_UNAVAILABLE, DISABLED_FEED_MSG.format(name=row.name))
    want_engine = str(feed.source.get("engine") or "").lower()
    if want_engine != row.engine:
        return FeedProblem(
            STATUS_FAILED,
            ENGINE_MISMATCH_MSG.format(key=feed.key, want=want_engine, name=row.name, have=row.engine),
        )
    floor = max(telemetry_min_interval_seconds(), int(row.min_interval_seconds or 0))
    if feed.every is not None and int(feed.every) < floor:
        return FeedProblem(STATUS_FAILED, MIN_INTERVAL_MSG.format(key=feed.key, every=feed.every, floor=floor))
    try:
        enforce_query_tenant(row.engine, str(feed.source.get("query") or ""), row.tenant_label, row.tenant_values or [])
    except QueryScopeRefused as exc:
        return FeedProblem(STATUS_FAILED, str(exc))
    return None


__all__ = [
    "DatasourceInUseError", "MISSING_DS_MSG", "NewDatasource", "create_datasource", "datasource_feed_problem",
    "datasource_metadata_sync", "datasource_view", "delete_datasource", "list_datasources",
    "load_datasource_target", "telemetry_min_interval_seconds", "test_datasource_async", "update_datasource",
]
