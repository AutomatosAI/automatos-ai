"""
System Settings API
==================

FastAPI routes for managing system-wide configuration settings.
Replaces .env file with database-backed settings management.

One rule for a secret (PRD-293 §4.7, D32). Every answer carries a row's ``is_set``, ``set_at`` and the
name of the person who set it (``set_by_name``), and never the value of a row marked ``is_sensitive``.
A secret is saved on its own: in a bulk update a sensitive row sent empty keeps its value, and only an
item with ``remove: true`` empties it. A save from these routes records when and by whom
(``set_at``, ``set_by``); a reset clears both, never touches a secret, and writes one audit record per
row it changes. Code inside the server reads a secret from the row, as before.

Where a value comes from (PRD-293 §4.6, D24; ``core/settings_register/resolver.py``). Every row answered
carries ``source`` (``here``, ``environment`` or ``default``) and ``locked``; a row whose source is the
environment shows the environment's value, never a secret's. A write to a locked row, or to a setting only the
environment sets, is refused (409) unless it sends the value the row shows; so is a reset of one. A reset of
one row (``key`` with ``category``) returns it to the environment's value or the default, as a section's
reset does. Every save and reset makes this process's resolver forget what it cached.

What a Settings row needs (PRD-293 US-413). Every row answered also carries the settings register's
``section``, ``label`` and ``help`` (``core/settings_register``). A setting only the environment sets is
answered with the value this process runs with, never the stored row (D12). A value that is not of the
setting's type or not in its range is refused (422) with one sentence (``resolver.write_refusal``). Settings
are changed only through ``POST /bulk-update`` (one row or many) and ``POST /reset-to-defaults``: the seed and
the Alembic revisions create every row, so no route creates one.
"""

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
import logging

from config import config
from core.database.database import get_db
from core.auth.hybrid import get_request_context_hybrid
from core.auth.dependencies import RequestContext
from core.auth.principal import resolve_user_pk
from core.auth.step_up import require_step_up
from core.auth.workspace_permission import require_workspace_permission
from core.llm import auto_model_sync
from core.llm.model_policy_install import DisallowedModelError, enforce_system_setting_write
from core.models.system_settings import (
    SystemSetting, SystemSettingResponse, SystemSettingsByCategory,
    clear_set, record_set,
)
from core.settings_register import entry_for, resolver
from core.workspaces.audit import AuditService
from core.workspaces.audit_capture import log_is_here
from modules.voice import live_settings
from modules.voice.arming import webhook_secret_takes_new_key
from pydantic import BaseModel, ConfigDict, Field
from services.mobile.edition_change import RESERVED_SETTING_CATEGORIES
from services.prompt_route_jobs import queue_check_after_settings_write
from services.rooms.roster import names_of


class BulkUpdateItem(BaseModel):
    """One item of a bulk update: the row's new ``value``; or, for a secret only, ``remove: true``,
    which empties it. A secret sent with an empty ``value`` keeps the value it has. ``set_here: true`` says a
    person chose the value on a screen: see ``_chosen_here``."""
    id: int
    value: str = ""
    remove: bool = False
    set_here: bool = Field(
        default=False,
        description="The person chose this value on the screen, even if it equals the value shown.",
    )


class ResetChange(BaseModel):
    """A row a reset would change: its value now and the default it returns to. Never a secret."""
    id: int
    category: str
    key: str
    value: Optional[str]
    default_value: Optional[str]

    model_config = ConfigDict(from_attributes=True)


class ResetPreview(BaseModel):
    """What ``POST /reset-to-defaults`` with the same ``category`` would change; nothing is changed."""
    changes: List[ResetChange]


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/system-settings", tags=["system-settings"])
STEP_UP = require_step_up(config.STEP_UP_MAX_AGE_MINUTES)


def _require_admin(ctx: RequestContext) -> None:
    """Require admin role for mutations; allow API key auth (service-to-service)."""
    if ctx.auth_type == "api_key":
        return
    if ctx.user and getattr(ctx.user, "system_role", "user") in ("admin", "super_admin"):
        return
    raise HTTPException(status_code=403, detail="Admin access required")


def _require_admin_dep(ctx: RequestContext = Depends(get_request_context_hybrid)) -> RequestContext:
    """Admin gate resolved before step-up on system settings mutations."""
    _require_admin(ctx)
    return ctx


# Categories only the install itself writes (PRD-277 US-601: what it last started as). This API never
# lists, reads, changes or resets one; a row in one is answered as a setting that does not exist.
RESERVED_CATEGORIES = RESERVED_SETTING_CATEGORIES

# The value a removed secret holds, and the answer when ``remove`` names a row that is not a secret.
EMPTIED = ""
REMOVE_NOT_A_SECRET = "Only a secret can be removed. Give this setting a value, or reset its section."
# What a change and a reset record for each row they change (core/workspaces/audit.py, read in Governance).
CHANGED_AUDIT_ACTION = "system_setting.changed"
RESET_AUDIT_ACTION = "system_setting.reset"
AUDIT_RESOURCE_TYPE = "system_setting"
AUDIT_ACTOR_PERSON = "user"
AUDIT_ACTOR_SERVICE = "system"
RESET_NOT_RECORDED = "The reset was not made: it could not be saved with its audit record. Nothing was changed."
HIDDEN = "****"  # what the server log shows for a secret's value
INTERNAL_ERROR = "Internal server error"
KEY_WITHOUT_CATEGORY = "Name the setting's category with its key."


def _settings(db: Session):
    """The settings this API shows and changes: every category but the reserved ones."""
    return db.query(SystemSetting).filter(SystemSetting.category.notin_(RESERVED_CATEGORIES))


def _shown_value(setting: SystemSetting) -> Optional[str]:
    """The value a screen shows for ``setting``: for a setting only the environment sets, the value this
    process runs with; the environment's where the value comes from there (never a secret's); else the
    stored one."""
    if setting.is_sensitive:
        return setting.value
    running = resolver.process_value(setting.category, setting.key)
    if running is not None:
        return running
    if resolver.source_of_row(setting.category, setting.key, setting.set_at) != resolver.SOURCE_ENVIRONMENT:
        return setting.value
    shown = resolver.environment_value(setting.category, setting.key)
    return setting.value if shown is None else shown


def _register_words(setting: SystemSetting) -> Dict[str, Optional[str]]:
    """The register's section, label and help for ``setting``; None each for a row the register lacks."""
    entry = entry_for(setting.category, setting.key)
    if entry is None:
        return {"section": None, "label": None, "help": None}
    return {"section": entry.section, "label": entry.label, "help": entry.help or None}


def _view(setting: SystemSetting, names: Dict[int, str]) -> SystemSettingResponse:
    """One row as every route answers it: its section, label and help, where its value comes from, whether
    it is locked, the person who last set it; a secret without its value."""
    update: Dict[str, Any] = {
        "set_by_name": names.get(setting.set_by),
        "source": resolver.source_of_row(setting.category, setting.key, setting.set_at),
        "locked": resolver.is_locked(setting.category, setting.key),
        **_register_words(setting),
    }
    if not setting.is_sensitive:
        update["value"] = _shown_value(setting)
    return SystemSettingResponse.model_validate(setting).model_copy(update=update)


def _views(db: Session, settings: List[SystemSetting]) -> List[SystemSettingResponse]:
    """``settings`` as every route answers them (``_view``), the names read for all of them at once."""
    names, _ = names_of(db, [s.set_by for s in settings if s.set_by is not None], [])
    return [_view(setting, names) for setting in settings]


def _refuse_write(category: str, key: str, value: Optional[str] = None) -> None:
    """Raise the refusal of a write of ``value`` to the setting (of a reset when ``value`` is None): a setting
    the environment holds (409), or a value its check refuses (422)."""
    refusal = resolver.write_refusal(category, key, value)
    if refusal is not None:
        raise HTTPException(status_code=refusal.status_code, detail=refusal.message)


def _held_and_unchanged(setting: SystemSetting, value: Optional[str]) -> bool:
    """True when ``setting`` is one only the environment may change and ``value`` is one a screen was given
    for it (the value it shows, the stored one, or its default when it shows none): a screen that sends back
    its snapshot changes nothing and is not refused."""
    if not resolver.is_locked(setting.category, setting.key):
        return False
    shown = _shown_value(setting)
    return value in (shown, setting.value) or (not shown and value == setting.default_value)


def _keeps_secret(setting: SystemSetting, value: Optional[str]) -> bool:
    """A secret sent an empty value keeps the value it has (D32): emptying one is ``remove``."""
    return bool(setting.is_sensitive) and not (value or "").strip()


def _shown(setting: SystemSetting, value: Optional[str]) -> Optional[str]:
    """``value`` as the server log may show it: never a secret's."""
    return HIDDEN if setting.is_sensitive else value


def _enforce_setting_policy(
    category: str,
    key: str,
    value: Optional[str],
) -> None:
    """Single PRD-284 write chokepoint: raise HTTP 422 on install-policy violation."""
    try:
        enforce_system_setting_write(category, key, value)
    except DisallowedModelError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


# The Auto restamp on a change of the platform default (core/llm/auto_model_sync):
# the keys it watches, and what the admin is told when the move fails.
ORCHESTRATOR_ROUTE_KEYS = auto_model_sync.ORCHESTRATOR_ROUTE_KEYS
RESTAMP_UNDONE = auto_model_sync.RESTAMP_UNDONE
RESTAMP_FAILED = auto_model_sync.RESTAMP_FAILED

Changed = auto_model_sync.Changed  # (setting, its value before)


def _moves_auto_default(setting: SystemSetting, old_value: Optional[str]) -> bool:
    """Did this update change the provider or model of the platform's default Auto model?"""
    return auto_model_sync.changes_platform_default(setting.category, setting.key, old_value, setting.value)


def _restamp_auto_models(db: Session, changed: Changed, stamps: List[auto_model_sync.SetStamp]) -> Dict[str, Any]:
    """Move the Auto rows still on the platform default to the one just saved, in
    this request (auto_model_sync.restamp_after_settings_change). If the move fails,
    the saved settings in ``changed`` are put back, with the ``(set_at, set_by)`` each had
    before (``stamps``), and the admin gets a 500 saying so."""
    try:
        return auto_model_sync.restamp_after_settings_change(db, changed, stamps)
    except auto_model_sync.AutoRestampError as exc:
        resolver.forget()  # the settings were put back
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/", response_model=List[SystemSettingResponse])
def list_system_settings(
    category: Optional[str] = None,
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid)
):
    """List all system settings, optionally filtered by category; a secret without its value."""
    _require_admin(ctx)
    try:
        query = _settings(db)
        if category:
            query = query.filter(SystemSetting.category == category)

        return _views(db, query.order_by(SystemSetting.category, SystemSetting.key).all())
    except Exception as exc:
        logger.exception("Failed to list system settings")
        raise HTTPException(status_code=500, detail=INTERNAL_ERROR) from exc


@router.get("/by-category", response_model=List[SystemSettingsByCategory])
def get_settings_by_category(db: Session = Depends(get_db), ctx: RequestContext = Depends(get_request_context_hybrid)):
    """Get all settings grouped by category; a secret without its value."""
    _require_admin(ctx)
    try:
        views = _views(db, _settings(db).order_by(SystemSetting.category, SystemSetting.key).all())
        categories: Dict[str, List[SystemSettingResponse]] = {}
        for view in views:
            categories.setdefault(view.category, []).append(view)
        return [
            SystemSettingsByCategory(category=category, settings=rows, total_count=len(rows))
            for category, rows in categories.items()
        ]
    except Exception as exc:
        logger.exception("Failed to get settings by category")
        raise HTTPException(status_code=500, detail=INTERNAL_ERROR) from exc


def _chosen_here(setting: SystemSetting, item: BulkUpdateItem) -> bool:
    """True when ``item`` is a change even at the value the row shows: the person chose the value on the
    screen (``set_here``), the row is not set here yet (``set_at`` is null) and the environment does not hold
    it (not locked). The save marks it set here, so it answers source ``here`` and wins over the environment
    (D24); a request limit then applies (D27). An item without the flag is a change only when its value
    differs from the one shown, so a client that sends back every row marks nothing; a row already set here
    is no change at the same value; a locked row is answered as without the flag."""
    return item.set_here and setting.set_at is None and not resolver.is_locked(setting.category, setting.key)


def _new_value(setting: SystemSetting, item: BulkUpdateItem) -> Optional[str]:
    """The value ``item`` writes to ``setting``, or None when it leaves the row as it is: a secret sent
    empty is kept, and the value the row shows (``_shown_value``: the environment's, where it comes from
    there) is no change, unless the person chose it here (``_chosen_here``). So the stored value sent to a
    row the environment sets is a change: it is set here. ``remove`` empties a secret; on any other row it is
    refused (422)."""
    if item.remove:
        if not setting.is_sensitive:
            raise HTTPException(status_code=422, detail=REMOVE_NOT_A_SECRET)
        new_value = EMPTIED
    elif _keeps_secret(setting, item.value):
        return None
    else:
        new_value = item.value
    if _chosen_here(setting, item):
        return new_value
    if new_value == _shown_value(setting) or _held_and_unchanged(setting, new_value):
        return None
    return new_value


def _brought_by_a_new_voice_key(
    db: Session, changes: List[Tuple[SystemSetting, str]], sent: Dict[int, BulkUpdateItem]
) -> List[Tuple[SystemSetting, str]]:
    """What a change of the voice provider's key in ``changes`` also changes: the provider signs its webhooks
    with that key, so a webhook secret that is empty or holds the old key takes the new one, and is emptied
    with a key that is removed (``webhook_secret_takes_new_key``). Nothing when the update sends a webhook
    secret of its own, or the environment holds it. Asked before any row is written: the key's row still
    holds the old key."""
    category, signing = live_settings.VOICE_SETTINGS_CATEGORY, live_settings.KEY_RETELL_WEBHOOK_SECRET
    key_change = next(((row, value) for row, value in changes
                       if (row.category, row.key) == (category, live_settings.KEY_RETELL_API_KEY)), None)
    if key_change is None or resolver.is_locked(category, signing):
        return []
    key_row, new_key = key_change
    row = _settings(db).filter(SystemSetting.category == category, SystemSetting.key == signing).first()
    if row is None or (row.value or "") == new_key:
        return []
    own = sent.get(row.id)
    if own is not None and (own.remove or not _keeps_secret(row, own.value)):
        return []
    return [(row, new_key)] if webhook_secret_takes_new_key(row.value, key_row.value) else []


def _resolve_bulk_changes(
    db: Session,
    updates: List[BulkUpdateItem],
) -> List[Tuple[SystemSetting, str]]:
    """Every row the bulk update changes, with its new value; the environment's hold, each setting's check
    and install policy are checked for each before any row is changed. A row that is missing (or the
    install's own) is skipped. A row listed more than once is changed once, by its last entry, so its
    change holds the value it had before the update. A new voice provider's key brings the webhook secret's
    change with it (``_brought_by_a_new_voice_key``)."""
    last_entry = {item.id: item for item in updates}
    changes: List[Tuple[SystemSetting, str]] = []
    for item in last_entry.values():
        setting = _settings(db).filter(SystemSetting.id == item.id).first()
        if setting is None:
            logger.warning("Setting %s not found", item.id)
            continue
        new_value = _new_value(setting, item)
        if new_value is not None:
            _refuse_write(setting.category, setting.key, new_value)
            _enforce_setting_policy(setting.category, setting.key, new_value)
            changes.append((setting, new_value))
    return [*changes, *_brought_by_a_new_voice_key(db, changes, last_entry)]


def _apply_bulk_changes(changes: List[Tuple[SystemSetting, str]], user_pk: Optional[int]) -> Changed:
    """Write each change in memory, recording when and by whom; ``(setting, value before)`` for each."""
    changed: Changed = []
    for setting, new_value in changes:
        old_value = setting.value
        setting.value = new_value
        setting.updated_at = datetime.utcnow()
        record_set(setting, user_pk)
        changed.append((setting, old_value))
        if old_value == new_value:  # chosen on the screen at the value it held: now set here
            logger.info("Set setting %s.%s here at the value it held, '%s'", setting.category, setting.key,
                        _shown(setting, new_value))
        else:
            logger.info("Updated setting %s.%s: '%s' -> '%s'", setting.category, setting.key,
                        _shown(setting, old_value), _shown(setting, new_value))
    return changed


@router.post("/bulk-update", dependencies=[
    Depends(require_workspace_permission("workspace:manage")), Depends(_require_admin_dep), Depends(STEP_UP)])
def bulk_update_settings(
    request: Request,
    updates: List[BulkUpdateItem] = None,
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid)
):
    """Bulk update settings: one row or many, the one way a setting is changed here. A plain ``def``
    (AGENTS.md: no sync session on the event loop): FastAPI runs it, and the Auto restamp it may trigger,
    in its threadpool.

    Only a row whose value changes is written, with when and by whom; an item with ``set_here: true`` for a
    row not set here and not locked is written at any value, and the row is then set here. A secret sent with an empty
    ``value`` keeps its value; ``{"id": <id>, "remove": true}`` empties a secret, and is refused for any
    other row. A new voice provider's key is also saved as the webhook secret when that one is empty or holds
    the old key. Answers ``{message, settings}``, ``settings`` being the rows changed as the list answers
    them, with ``auto_models`` when the platform default for Auto moved."""
    _require_admin(ctx)

    try:
        if updates is None:
            raise HTTPException(status_code=422, detail="No updates provided")

        logger.info(f"Received bulk update request with {len(updates)} items")
        changes = _resolve_bulk_changes(db, updates)
        stamps = [auto_model_sync.set_stamp(setting) for setting, _ in changes]  # before the save marks them
        changed = _apply_bulk_changes(changes, resolve_user_pk(db, ctx) if changes else None)
        if changed:
            if log_is_here(db):
                _audit_changes(db, ctx, changed, CHANGED_AUDIT_ACTION)
            db.commit()
            resolver.forget()
            for setting, _ in changed:
                db.refresh(setting)
        logger.info("Bulk updated %d system settings", len(changed))

        response: Dict[str, Any] = {"message": f"Updated {len(changed)} settings successfully"}
        if any(_moves_auto_default(setting, old_value) for setting, old_value in changed):
            response["auto_models"] = _restamp_auto_models(db, changed, stamps)
        queue_check_after_settings_write(changed)
        response["settings"] = _views(db, [setting for setting, _ in changed])
        return response
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Failed to bulk update settings")
        raise HTTPException(status_code=500, detail=INTERNAL_ERROR) from exc


def _resettable(setting: SystemSetting) -> bool:
    """A reset changes ``setting`` when it is not a secret, the environment does not hold it, and it is set
    here or off its default."""
    if setting.is_sensitive or resolver.write_refusal(setting.category, setting.key) is not None:
        return False
    return setting.set_at is not None or (setting.value or "") != setting.default_value


def _reset_targets(db: Session, category: Optional[str], key: Optional[str] = None) -> List[SystemSetting]:
    """The rows a reset changes, by category and key: of ``category`` (every category when None), or the
    one row ``key`` names in it. Each has a default and is ``_resettable``."""
    query = _settings(db)
    if category:
        query = query.filter(SystemSetting.category == category)
    if key:
        query = query.filter(SystemSetting.key == key)
    rows = query.filter(SystemSetting.default_value.isnot(None)).all()
    return sorted([s for s in rows if _resettable(s)], key=lambda s: (s.category, s.key))


def _reset_scope(category: Optional[str], key: Optional[str]) -> None:
    """A reset of one row names its category too, and is refused when the environment holds the row."""
    if key is None:
        return
    if not category:
        raise HTTPException(status_code=422, detail=KEY_WITHOUT_CATEGORY)
    _refuse_write(category, key)


def _audit_changes(db: Session, ctx: RequestContext, changed: Changed, action: str) -> None:
    """One audit record per row changed: who, which key, its value before and after, added to the change's
    transaction (uncommitted). A secret's record says only that it changed."""
    if not changed:
        return
    user_pk = resolve_user_pk(db, ctx)
    audit = AuditService(db)
    for setting, old_value in changed:
        audit.add(
            workspace_id=str(ctx.workspace_id),
            user_id=user_pk,
            action=action,
            resource_type=AUDIT_RESOURCE_TYPE,
            resource_id=str(setting.id),
            resource_name=f"{setting.category}.{setting.key}",
            details={"category": setting.category, "key": setting.key, **(
                {"secret": True} if setting.is_sensitive else {"old_value": old_value, "new_value": setting.value})},
            actor_type=AUDIT_ACTOR_PERSON if user_pk is not None else AUDIT_ACTOR_SERVICE,
        )


def _commit_reset(db: Session, ctx: RequestContext, changed: Changed) -> None:
    """The reset and its audit records in one commit: when either cannot be written, neither is, and the
    caller is told the reset was not made."""
    try:
        _audit_changes(db, ctx, changed, RESET_AUDIT_ACTION)
        db.commit()
    except Exception as exc:
        db.rollback()
        logger.exception("A reset of %d system settings was not made: it or its audit records failed", len(changed))
        raise HTTPException(status_code=500, detail=RESET_NOT_RECORDED) from exc


@router.get("/reset-preview", response_model=ResetPreview, dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def preview_reset(
    category: Optional[str] = None,
    key: Optional[str] = None,
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid)
):
    """The rows ``POST /reset-to-defaults`` with the same ``category`` (and ``key``) would change, each with
    its value now and its default; nothing is changed. A secret, a row the environment holds, and a row at
    its default and not set here, is never listed. Who may reset may ask (a plain ``def``, as
    bulk_update_settings)."""
    _require_admin(ctx)
    try:
        if key is not None and not category:
            raise HTTPException(status_code=422, detail=KEY_WITHOUT_CATEGORY)
        return ResetPreview(changes=[ResetChange.model_validate(s) for s in _reset_targets(db, category, key)])
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Failed to preview a reset of system settings")
        raise HTTPException(status_code=500, detail=INTERNAL_ERROR) from exc


@router.post("/reset-to-defaults", dependencies=[
    Depends(require_workspace_permission("workspace:manage")), Depends(_require_admin_dep), Depends(STEP_UP)])
def reset_settings_to_defaults(
    category: Optional[str] = None,
    key: Optional[str] = None,
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid)
):
    """Return the rows of ``category`` (every category when none is given), or the one row ``key`` names in
    ``category`` (the screen's per-row Reset), to their defaults: the rows ``GET /reset-preview`` lists. The
    setting then takes the environment's value where the environment sets it, else the default. A secret is
    never reset; a row the environment holds is skipped, and a reset of that one row is refused (409). Each
    row changed loses its ``set_at`` and ``set_by`` and gets one audit record. Answers
    ``{message, settings}``, ``settings`` being the rows changed as the list answers them. A reset that
    moves the platform default for Auto restamps the Auto rows on it, as an update does (a plain
    ``def``, as bulk_update_settings)."""
    _require_admin(ctx)

    try:
        _reset_scope(category, key)
        targets = _reset_targets(db, category, key)
        for setting in targets:
            _enforce_setting_policy(setting.category, setting.key, setting.default_value)

        changed: Changed = [(setting, setting.value) for setting in targets]
        stamps = [auto_model_sync.set_stamp(setting) for setting in targets]  # before the reset clears them
        for setting in targets:
            setting.value = setting.default_value
            clear_set(setting)
        _commit_reset(db, ctx, changed)
        resolver.forget()

        logger.info("Reset %d settings to defaults", len(targets))
        response: Dict[str, Any] = {"message": f"Reset {len(targets)} settings to default values"}
        if any(_moves_auto_default(setting, old_value) for setting, old_value in changed):
            response["auto_models"] = _restamp_auto_models(db, changed, stamps)
        queue_check_after_settings_write(changed)
        response["settings"] = _views(db, targets)
        return response
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Failed to reset settings to defaults")
        raise HTTPException(status_code=500, detail=INTERNAL_ERROR) from exc
