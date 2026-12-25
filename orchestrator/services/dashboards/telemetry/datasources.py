"""PRD-308 §5.1–§5.2: workspace-scoped telemetry datasource CRUD, validation, and feed execution."""
from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from uuid import UUID

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from config import config
from core import editions
from core.credentials.encryption import EncryptionKeyError, get_encryption_service
from core.models.dashboards import (
    DATASOURCE_NAME_MAX,
    Dashboard,
    TelemetryDatasource,
)
from core.models.module_host import PAGE_OWNER_DASHBOARD, PAGE_SHOWN, PAGE_WAITING, PageDocument
from services.a2ui_pages.document import feeds_of
from services.dashboards.access import DASHBOARD_PAGE, check_manager
from services.dashboards.audit import audit_workspace
from services.dashboards.feed_rows import STATUS_PENDING, locked_rows, utc_now
from services.dashboards.feeds.definition import EVERY_MAX_SECONDS, KIND_DATASOURCE, Feed
from services.dashboards.feeds.problem import STATUS_FAILED, STATUS_NOT_CONNECTED, STATUS_UNAVAILABLE, FeedProblem
from services.dashboards.telemetry.adapters import (
    ENGINES,
    DatasourceTarget,
    describe_datasource_metadata_async,
    describe_datasource_metadata_sync,
)
from services.dashboards.telemetry.cluster_proxy import (
    check_namespaces_now_async,
    check_namespaces_now_sync,
    cluster_proxy_configured,
    validate_cluster_proxy_binding,
)
from services.dashboards.telemetry.credential_binding import (
    BoundCredentialSnapshot,
    credential_for_new_address,
    load_bound_credential_snapshot,
    load_credential_summaries,
    resolve_snapshot_async,
    resolve_snapshot_sync,
    validate_credential_binding,
)
from services.dashboards.telemetry.http_client import (
    AUTH_MODES,
    TelemetryHttpError,
    TelemetryUrlRefused,
    resolve_telemetry_target,
    validate_credential_format,
)
from services.dashboards.telemetry.label_enforcer import (
    QueryScopeRefused,
    enforce_query_tenant,
    validate_tenant_scope,
)
from services.module_host.module_pages import CONFLICT, NOT_FOUND, UNFIT, PageCaller, PageProblem

DATASOURCE_CREATED = "telemetry_datasource.created"
DATASOURCE_UPDATED = "telemetry_datasource.updated"
DATASOURCE_DELETED = "telemetry_datasource.deleted"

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
    credential_id: Optional[int] = None
    min_interval_seconds: Optional[int] = None
    is_enabled: bool = True
    allow_agent_read: Optional[bool] = None


def default_allow_agent_read() -> bool:
    """PRD-311 D1/D4: default True on local single-operator installs, False (DPO fail-closed) on multi-person/Enterprise."""
    return not editions.current().multi_person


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
    try:
        return get_encryption_service().decrypt(ciphertext)
    except EncryptionKeyError as exc:
        raise PageProblem(UNFIT, "Could not decrypt datasource credential on this install.") from exc


def datasource_view(
    row: TelemetryDatasource,
    *,
    credential_summary: Optional[Tuple[str, str]] = None,
) -> Dict[str, Any]:
    """Redacted public view of one datasource (never includes ``credential_encrypted``)."""
    cred_id = getattr(row, "credential_id", None)
    return {
        "id": str(row.id),
        "workspace_id": str(row.workspace_id),
        "name": row.name,
        "engine": row.engine,
        "base_url": row.base_url,
        "auth_mode": row.auth_mode,
        "credential_id": cred_id,
        "credential_name": credential_summary[0] if credential_summary else None,
        "credential_source_kind": credential_summary[1] if credential_summary else None,
        "has_credential": bool(cred_id or row.credential_encrypted or row.auth_mode == "cluster_proxy"),
        "tenant_label": row.tenant_label,
        "tenant_values": list(row.tenant_values or []),
        "min_interval_seconds": row.min_interval_seconds,
        "is_enabled": bool(row.is_enabled),
        "allow_agent_read": bool(getattr(row, "allow_agent_read", False)),
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
    }


@dataclass(frozen=True)
class DatasourceSnapshot:
    """Detached DB-only snapshot of a datasource and any bound credential (zero outbound HTTP)."""

    connection_id: str
    workspace_id: str
    name: str
    engine: str
    base_url: str
    auth_mode: str
    credential_encrypted: Optional[str]
    bound_credential: Optional[BoundCredentialSnapshot]
    tenant_label: str
    tenant_values: Tuple[str, ...]
    allow_agent_read: bool = False


def _snapshot_of(db: Session, row: TelemetryDatasource) -> DatasourceSnapshot:
    bound = load_bound_credential_snapshot(db, row)
    return DatasourceSnapshot(
        connection_id=str(row.id),
        workspace_id=str(row.workspace_id),
        name=row.name,
        engine=row.engine,
        base_url=row.base_url,
        auth_mode=row.auth_mode,
        credential_encrypted=row.credential_encrypted,
        bound_credential=bound,
        tenant_label=row.tenant_label,
        tenant_values=tuple(str(v) for v in (row.tenant_values or [])),
        allow_agent_read=bool(getattr(row, "allow_agent_read", False)),
    )


def _verify_cluster_proxy_runtime(snap: DatasourceSnapshot) -> None:
    if snap.auth_mode != "cluster_proxy":
        return
    if not cluster_proxy_configured():
        raise PageProblem(
            UNFIT,
            "auth_mode='cluster_proxy' is unavailable because TELEMETRY_PROXY_URL or TELEMETRY_PROXY_AUTH_FILE is not configured.",
        )
    locked_url = (getattr(config, "TELEMETRY_PROXY_URL", "") or "").strip().rstrip("/")
    if snap.base_url.rstrip("/") != locked_url:
        raise PageProblem(UNFIT, "Datasource base_url no longer matches the platform TELEMETRY_PROXY_URL.")


def materialize_target_sync(snap: DatasourceSnapshot) -> DatasourceTarget:
    """Resolve a detached datasource snapshot into a ``DatasourceTarget`` (outside any DB txn)."""
    _verify_cluster_proxy_runtime(snap)
    if snap.auth_mode == "cluster_proxy":
        check_namespaces_now_sync(snap.workspace_id, snap.tenant_label, snap.tenant_values)
        cred_str: Optional[str] = None
    elif snap.bound_credential is not None:
        cred_str = resolve_snapshot_sync(snap.bound_credential, snap.auth_mode)
    else:
        cred_str = _decrypt_secret(snap.credential_encrypted)
    return DatasourceTarget(
        connection_id=snap.connection_id,
        workspace_id=snap.workspace_id,
        name=snap.name,
        engine=snap.engine,
        base_url=snap.base_url,
        auth_mode=snap.auth_mode,
        credential=cred_str,
        tenant_label=snap.tenant_label,
        tenant_values=snap.tenant_values,
    )


async def materialize_target_async(snap: DatasourceSnapshot) -> DatasourceTarget:
    """Async variant of ``materialize_target_sync`` for FastAPI/worker paths (outside any DB txn)."""
    _verify_cluster_proxy_runtime(snap)
    if snap.auth_mode == "cluster_proxy":
        await check_namespaces_now_async(snap.workspace_id, snap.tenant_label, snap.tenant_values)
        cred_str: Optional[str] = None
    elif snap.bound_credential is not None:
        cred_str = await resolve_snapshot_async(snap.bound_credential, snap.auth_mode)
    else:
        cred_str = _decrypt_secret(snap.credential_encrypted)
    return DatasourceTarget(
        connection_id=snap.connection_id,
        workspace_id=snap.workspace_id,
        name=snap.name,
        engine=snap.engine,
        base_url=snap.base_url,
        auth_mode=snap.auth_mode,
        credential=cred_str,
        tenant_label=snap.tenant_label,
        tenant_values=snap.tenant_values,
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
    floor = telemetry_min_interval_seconds()
    clean_min: Optional[int] = None
    if min_interval_seconds is not None:
        if isinstance(min_interval_seconds, bool) or not isinstance(min_interval_seconds, int):
            raise PageProblem(UNFIT, "min_interval_seconds must be an integer.")
        if not floor <= min_interval_seconds <= EVERY_MAX_SECONDS:
            raise PageProblem(UNFIT, f"min_interval_seconds must be between {floor} and {EVERY_MAX_SECONDS}.")
        clean_min = min_interval_seconds
    return clean_name, clean_engine, clean_url, clean_auth, clean_label, list(clean_values), clean_min


def _check_address(base_url: str) -> None:
    """Refuse an address that does not resolve now, or that this install may not call."""
    try:
        resolve_telemetry_target(base_url)
    except TelemetryUrlRefused as exc:
        raise PageProblem(UNFIT, str(exc)) from None


def _get_row(db: Session, workspace_id: Any, datasource_id: Any, *, locked: bool = False) -> TelemetryDatasource:
    """The workspace's datasource; with ``locked``, held ``FOR UPDATE`` and read afresh (a change: its row first, then
    the bound credential's, then its feeds' rows)."""
    parsed = _parse_uuid(datasource_id)
    if parsed is None:
        raise PageProblem(NOT_FOUND, NOT_FOUND_MSG)
    query = db.query(TelemetryDatasource).filter(
        TelemetryDatasource.workspace_id == workspace_id, TelemetryDatasource.id == parsed)
    if locked:
        query = query.with_for_update().populate_existing()
    row = query.first()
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
    summaries = load_credential_summaries(db, workspace_id, [getattr(r, "credential_id", None) for r in rows])
    return [datasource_view(row, credential_summary=summaries.get(row.credential_id)) for row in rows]


def _resolve_create_auth(
    db: Session,
    workspace_id: Any,
    spec: NewDatasource,
    auth_mode: str,
    base_url: str,
    bound_by: Any,
) -> Tuple[Optional[int], Optional[str], Optional[Tuple[str, str]]]:
    if auth_mode in ("none", "cluster_proxy"):
        if spec.credential_id is not None:
            raise PageProblem(UNFIT, f"credential_id cannot be set when auth_mode is '{auth_mode}'.")
        return None, None, None
    if spec.credential_id is not None:
        if spec.credential is not None and str(spec.credential).strip():
            raise PageProblem(UNFIT, "Provide either credential_id or inline credential, not both.")
        cred = validate_credential_binding(db, workspace_id, auth_mode, spec.credential_id, base_url=base_url,
                                           bound_by=bound_by)
        summary = (str(cred.name), str(getattr(cred, "source_kind", None) or "internal_encrypted")) if cred else None
        return spec.credential_id, None, summary
    try:
        validate_credential_format(auth_mode, spec.credential)
    except TelemetryHttpError as exc:
        raise PageProblem(UNFIT, str(exc)) from None
    return None, _encrypt_secret(spec.credential), None


def _datasource_audit_details(row: TelemetryDatasource, *, allow_agent_read_changed: bool = False) -> Dict[str, Any]:
    details: Dict[str, Any] = {
        "datasource_id": str(row.id),
        "name": row.name,
        "engine": row.engine,
        "allow_agent_read": bool(row.allow_agent_read),
    }
    if allow_agent_read_changed:
        details["allow_agent_read_changed"] = True
    return details


def _validated_create_fields(
    workspace_id: Any, spec: NewDatasource, cluster_defaults: Optional[Dict[str, Any]]
) -> Tuple[str, str, str, str, str, List[str], Optional[int]]:
    name, engine, base_url, auth_mode, label, values, min_iv = _validate_fields(
        name=spec.name, engine=spec.engine, base_url=spec.base_url, auth_mode=spec.auth_mode,
        tenant_label=spec.tenant_label, tenant_values=spec.tenant_values,
        min_interval_seconds=spec.min_interval_seconds,
    )
    _check_address(base_url)
    if auth_mode == "cluster_proxy":
        base_url, label, values = validate_cluster_proxy_binding(
            workspace_id, engine=engine, base_url=base_url, tenant_label=label, tenant_values=values,
            credential_id=spec.credential_id, credential=spec.credential, defaults=cluster_defaults,
        )
    return name, engine, base_url, auth_mode, label, values, min_iv


def create_datasource(
    db: Session,
    caller: PageCaller,
    spec: NewDatasource,
    *,
    cluster_defaults: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    check_manager(caller)
    name, engine, base_url, auth_mode, label, values, min_iv = _validated_create_fields(
        caller.workspace_id, spec, cluster_defaults
    )
    cred_id, encrypted, summary = _resolve_create_auth(db, caller.workspace_id, spec, auth_mode, base_url,
                                                       caller.user_id)
    allow_read = bool(spec.allow_agent_read) if spec.allow_agent_read is not None else default_allow_agent_read()
    row = TelemetryDatasource(
        workspace_id=caller.workspace_id, name=name, engine=engine, base_url=base_url, auth_mode=auth_mode,
        credential_encrypted=encrypted, credential_id=cred_id, tenant_label=label, tenant_values=values,
        min_interval_seconds=min_iv, is_enabled=bool(spec.is_enabled), allow_agent_read=allow_read,
        created_by=caller.user_id,
    )
    db.add(row)
    try:
        db.flush()
    except IntegrityError:
        raise PageProblem(CONFLICT, NAME_TAKEN_MSG) from None
    audit_workspace(db, caller, DATASOURCE_CREATED, _datasource_audit_details(row))
    return datasource_view(row, credential_summary=summary)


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


def _purge_dependent_cache(
    db: Session,
    workspace_id: Any,
    datasource_id: str,
    now: datetime,
    *,
    status_to: str = STATUS_PENDING,
    error_msg: Optional[str] = None,
    clear_next_run: bool = False,
) -> int:
    """Lock and clear cached ``dashboard_feed_values`` for feeds pointing at ``datasource_id``. The rows are
    locked in one query in ``(dashboard_id, feed_key)`` order (``feed_rows.locked_rows``), the order a save takes
    them in."""
    from services.dashboards.telemetry.threshold_alerts import resolve_firing_alert_row

    _, pairs = _dependent_feeds(db, workspace_id, datasource_id, include_waiting=False)
    if not pairs:
        return 0
    purged = 0
    for row in locked_rows(db, workspace_id, pairs).values():
        resolve_firing_alert_row(db, row, now, reason=error_msg or "Datasource configuration changed.")
        row.data = None
        row.status = status_to
        row.fetched_at = None
        row.duration_ms = None
        row.tried_at = None
        row.error = error_msg
        row.failures = 0
        row.next_run_at = None if clear_next_run else now
        row.alert_status = None
        row.alert_pending_since = None
        row.alert_active_fired_at = None
        row.alert_cooldown_until = None
        row.alert_clean_ticks = 0
        row.alert_active_task_id = None
        row.alert_active_room_id = None
        purged += 1
    db.flush()
    return purged


def _validate_legacy_secret_for_mode(auth_mode: str, ciphertext: Optional[str]) -> None:
    if not ciphertext:
        return
    try:
        validate_credential_format(auth_mode, _decrypt_secret(ciphertext))
    except TelemetryHttpError as exc:
        raise PageProblem(UNFIT, str(exc)) from None


def _clear_credentials(row: TelemetryDatasource, auth_mode: str, patch: Mapping[str, Any]) -> bool:
    if patch.get("credential_id") is not None:
        raise PageProblem(UNFIT, f"credential_id cannot be set when auth_mode is '{auth_mode}'.")
    changed = row.credential_encrypted is not None or row.credential_id is not None
    row.credential_encrypted = None
    row.credential_id = None
    return changed


def _bind_credential_id_patch(
    db: Session,
    workspace_id: Any,
    row: TelemetryDatasource,
    auth_mode: str,
    patch: Mapping[str, Any],
    base_url: str,
    bound_by: Any,
) -> bool:
    if patch.get("credential") is not None and str(patch["credential"]).strip():
        raise PageProblem(UNFIT, "Provide either credential_id or inline credential, not both.")
    if (patch["credential_id"], auth_mode, base_url) == (row.credential_id, row.auth_mode, row.base_url):
        return False  # the same binding sent again (a rename, a switch off): it is not checked again
    validate_credential_binding(db, workspace_id, auth_mode, patch["credential_id"], base_url=base_url,
                                bound_by=bound_by)
    changed = row.credential_id != patch["credential_id"] or row.credential_encrypted is not None
    row.credential_id, row.credential_encrypted = patch["credential_id"], None
    return changed


def _apply_credential_patch(
    db: Session,
    workspace_id: Any,
    row: TelemetryDatasource,
    auth_mode: str,
    patch: Mapping[str, Any],
    base_url: str,
    bound_by: Any = None,
) -> bool:
    if auth_mode in ("none", "cluster_proxy"):
        return _clear_credentials(row, auth_mode, patch)
    if patch.get("credential_id") is not None:
        return _bind_credential_id_patch(db, workspace_id, row, auth_mode, patch, base_url, bound_by)
    if "credential" not in patch:
        cleared = "credential_id" in patch and row.credential_id is not None
        if "credential_id" in patch:
            row.credential_id = None
        if auth_mode != row.auth_mode:
            if row.credential_id is not None:
                validate_credential_binding(db, workspace_id, auth_mode, row.credential_id, base_url=base_url,
                                            bound_by=bound_by)
            else:
                _validate_legacy_secret_for_mode(auth_mode, row.credential_encrypted)
        return cleared
    raw = patch["credential"]
    try:
        validate_credential_format(auth_mode, raw)
    except TelemetryHttpError as exc:
        raise PageProblem(UNFIT, str(exc)) from None
    row.credential_id, row.credential_encrypted = None, _encrypt_secret(raw)
    return True


def _reads_elsewhere(
    row: TelemetryDatasource, patch: Mapping[str, Any], base_url: str, auth_mode: str, label: str, values: List[str]
) -> bool:
    """Whether a change makes the datasource read somewhere or something new: its address, auth mode or scope differs
    from the row's, it is switched on, or a cluster datasource is given a credential (which it may not have)."""
    if bool(patch.get("is_enabled")) and not row.is_enabled:
        return True
    if (base_url, auth_mode, label, values) != (
            row.base_url, row.auth_mode, row.tenant_label, list(row.tenant_values or [])):
        return True
    given = patch.get("credential_id") is not None or bool(str(patch.get("credential") or "").strip())
    return auth_mode == "cluster_proxy" and given


def _validate_update_fields(
    row: TelemetryDatasource,
    patch: Mapping[str, Any],
    workspace_id: Any,
    cluster_defaults: Optional[Dict[str, Any]],
) -> Tuple[str, str, str, str, List[str], Optional[int]]:
    """The row's fields after ``patch``. The address and a cluster datasource's namespaces are checked only when the
    change reads somewhere new (``_reads_elsewhere``): one whose server is gone can still be renamed or switched off,
    and every run checks both again."""
    name, _eng, base_url, auth_mode, label, values, min_iv = _validate_fields(
        name=patch.get("name") if patch.get("name") is not None else row.name,
        engine=row.engine,
        base_url=patch.get("base_url") if patch.get("base_url") is not None else row.base_url,
        auth_mode=patch.get("auth_mode") if patch.get("auth_mode") is not None else row.auth_mode,
        tenant_label=patch.get("tenant_label") if patch.get("tenant_label") is not None else row.tenant_label,
        tenant_values=patch.get("tenant_values") if patch.get("tenant_values") is not None else row.tenant_values,
        min_interval_seconds=patch["min_interval_seconds"] if "min_interval_seconds" in patch else row.min_interval_seconds,
    )
    if not _reads_elsewhere(row, patch, base_url, auth_mode, label, values):
        return name, base_url, auth_mode, label, values, min_iv
    _check_address(base_url)
    if auth_mode == "cluster_proxy":
        base_url, label, values = validate_cluster_proxy_binding(
            workspace_id,
            engine=row.engine,
            base_url=base_url,
            tenant_label=label,
            tenant_values=values,
            credential_id=patch.get("credential_id"),
            credential=patch.get("credential"),
            defaults=cluster_defaults,
        )
    return name, base_url, auth_mode, label, values, min_iv


def _apply_update_cache_purge(
    db: Session,
    workspace_id: Any,
    row: TelemetryDatasource,
    was_enabled: bool,
    scope_changed: bool,
) -> None:
    if not row.is_enabled:
        if was_enabled or scope_changed:
            _purge_dependent_cache(
                db, workspace_id, str(row.id), utc_now(),
                status_to=STATUS_UNAVAILABLE, error_msg=DISABLED_FEED_MSG.format(name=row.name), clear_next_run=True,
            )
    elif scope_changed or not was_enabled:
        _purge_dependent_cache(db, workspace_id, str(row.id), utc_now())


def update_datasource(
    db: Session,
    caller: PageCaller,
    datasource_id: str,
    patch: Mapping[str, Any],
    *,
    cluster_defaults: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Update a datasource; omitted credential keeps existing secret, explicit ``None`` clears it."""
    check_manager(caller)
    row = _get_row(db, caller.workspace_id, datasource_id, locked=True)
    name, base_url, auth_mode, label, values, min_iv = _validate_update_fields(
        row, patch, caller.workspace_id, cluster_defaults
    )
    credential_for_new_address(row, base_url, auth_mode, patch)
    was_enabled = bool(row.is_enabled)
    was_allow_agent_read = bool(row.allow_agent_read)
    cred_changed = _apply_credential_patch(db, caller.workspace_id, row, auth_mode, patch, base_url, caller.user_id)
    scope_changed = (
        base_url != row.base_url
        or auth_mode != row.auth_mode
        or cred_changed
        or label != row.tenant_label
        or list(values) != list(row.tenant_values or [])
    )
    row.name, row.base_url, row.auth_mode = name, base_url, auth_mode
    row.tenant_label, row.tenant_values, row.min_interval_seconds = label, values, min_iv
    if patch.get("is_enabled") is not None:
        row.is_enabled = bool(patch["is_enabled"])
    if patch.get("allow_agent_read") is not None:
        row.allow_agent_read = bool(patch["allow_agent_read"])
    row.updated_at = utc_now()
    try:
        db.flush()
    except IntegrityError:
        raise PageProblem(CONFLICT, NAME_TAKEN_MSG) from None
    _apply_update_cache_purge(db, caller.workspace_id, row, was_enabled, scope_changed)
    audit_workspace(
        db,
        caller,
        DATASOURCE_UPDATED,
        _datasource_audit_details(row, allow_agent_read_changed=was_allow_agent_read != bool(row.allow_agent_read)),
    )
    summaries = load_credential_summaries(db, caller.workspace_id, [row.credential_id])
    return datasource_view(row, credential_summary=summaries.get(row.credential_id))


def delete_datasource(db: Session, caller: PageCaller, datasource_id: str, *, force: bool = False) -> Dict[str, Any]:
    check_manager(caller)
    row = _get_row(db, caller.workspace_id, datasource_id)
    dependents, pairs = _dependent_feeds(db, caller.workspace_id, str(row.id), include_waiting=True)
    if dependents and not force:
        raise DatasourceInUseError(dependents)
    if pairs:
        _purge_dependent_cache(
            db, caller.workspace_id, str(row.id), utc_now(),
            status_to=STATUS_NOT_CONNECTED, error_msg=REMOVED_FEED_MSG, clear_next_run=True,
        )
    ds_id_str, ds_name, ds_engine = str(row.id), row.name, row.engine
    db.delete(row)
    db.flush()
    audit_workspace(db, caller, DATASOURCE_DELETED, {"datasource_id": ds_id_str, "name": ds_name, "engine": ds_engine})
    return {"deleted": True, "id": ds_id_str, "affected_feeds": len(set(pairs))}


def load_datasource_snapshot(db: Session, workspace_id: Any, datasource_id: str) -> DatasourceSnapshot:
    row = _get_row(db, workspace_id, datasource_id)
    return _snapshot_of(db, row)


def load_enabled_datasource_snapshot(db: Session, workspace_id: Any, datasource_id: str) -> DatasourceSnapshot:
    row = _get_row(db, workspace_id, datasource_id)
    if not row.is_enabled:
        raise PageProblem(UNFIT, DISABLED_FEED_MSG.format(name=row.name))
    return _snapshot_of(db, row)


def load_datasource_target(db: Session, workspace_id: Any, datasource_id: str) -> DatasourceTarget:
    return materialize_target_sync(load_datasource_snapshot(db, workspace_id, datasource_id))


def load_enabled_datasource_target(db: Session, workspace_id: Any, datasource_id: str) -> DatasourceTarget:
    return materialize_target_sync(load_enabled_datasource_snapshot(db, workspace_id, datasource_id))


async def test_datasource_async(target: DatasourceTarget) -> Dict[str, Any]:
    """Run a pinned, read-only D7 metadata probe against ``target``."""
    started = time.monotonic()
    try:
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
    snapshot = load_enabled_datasource_snapshot(db, workspace_id, datasource_id)
    db.rollback()  # release read transaction before external vault & telemetry HTTP
    target = materialize_target_sync(snapshot)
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
    "DatasourceInUseError", "DatasourceSnapshot", "MISSING_DS_MSG", "NewDatasource", "create_datasource",
    "datasource_feed_problem", "datasource_metadata_sync", "datasource_view", "delete_datasource",
    "list_datasources", "load_datasource_snapshot", "load_datasource_target", "load_enabled_datasource_snapshot",
    "materialize_target_async", "materialize_target_sync", "telemetry_min_interval_seconds",
    "test_datasource_async", "update_datasource",
]
