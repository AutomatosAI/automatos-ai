"""Which app a Composio trigger belongs to, and what follows from it (PRD-286 R5, D3).

One rule decides the app: a trigger is the app's when it is one of the app's triggers in
the catalogue cache (``composio_apps_cache.metadata["triggers"]``, each ``{"name": ...}``,
as ``GET /api/tools/{app}/triggers`` serves them); only an app the cache holds no
triggers for is matched by the name's ``{APP}_`` prefix, and among several prefix
matches the longest app name wins. Two uses follow:

- Disconnect switches off the workspace's subscriptions for the app, at Composio (best
  effort) and here (``is_active = False``): Composio ties a trigger to one connected
  account, and its docs do not say it removes the trigger with the account.
- A new trigger is created on the workspace's ACTIVE account for its app, so Composio
  never binds it to an abandoned sign-in, and recorded on the entity's one row for that
  trigger name (``uq_entity_trigger``): a row switched off by a Disconnect, or still active
  for the same agent and Playbook, is reused. One still active for another target is
  refused before anything is created at Composio (``subscribe_trigger``). Two requests that
  race on a new trigger name both find no row; the loser's insert fails on the unique index,
  its new instance is removed, and it is refused as ``TriggerTaken`` too (PRD-286 W2).

Only the given entity's rows are read, so another workspace's are never touched.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from core.composio.pending_connections import CONNECTED
from core.models.composio import ComposioConnection, TriggerSubscription
from core.models.composio_cache import ComposioAppCache

logger = logging.getLogger(__name__)

TRIGGER_TAKEN_MESSAGE = "This trigger is already routed to another agent or Playbook in this workspace."
UNIQUE_TRIGGER_INDEX = "uq_entity_trigger"  # TriggerSubscription: one row per entity and trigger name
TRIGGER_NAME_KEYS = ("name", "slug", "trigger_name")  # the keys a cached trigger names itself by
PREFIX_SEPARATOR = "_"


def _trigger_name(trigger: Any) -> str:
    """A cached trigger's name: the entry itself when it is a string, else its first name key."""
    if isinstance(trigger, str):
        return trigger
    if isinstance(trigger, dict):
        return str(next((trigger[k] for k in TRIGGER_NAME_KEYS if trigger.get(k)), ""))
    return ""


def _cached_names(app_metadata: Optional[Dict[str, Any]]) -> Set[str]:
    """The trigger names in one catalogue entry, upper-cased; empty when it lists none."""
    triggers = (app_metadata or {}).get("triggers")
    if not isinstance(triggers, list):
        return set()
    return {name.upper() for name in (_trigger_name(t) for t in triggers) if name}


def cached_triggers_by_app(db: Session, app_names: Iterable[str]) -> Dict[str, Set[str]]:
    """Each app's trigger names from the catalogue cache (empty for an app it has none for)."""
    names = {name.upper() for name in app_names}
    if not names:
        return {}
    rows = db.query(ComposioAppCache).filter(ComposioAppCache.app_name.in_(names)).all()
    found = {row.app_name.upper(): _cached_names(row.app_metadata) for row in rows}
    return {name: found.get(name, set()) for name in names}


def belongs_to_app(trigger_name: str, app_name: str, app_triggers: Set[str]) -> bool:
    """Whether a trigger can be the app's: one of its cached triggers, or, only when the
    cache has none, a name that starts with ``{APP}_`` (case-insensitively)."""
    name = (trigger_name or "").upper()
    if app_triggers:
        return name in app_triggers
    return name.startswith(f"{app_name.upper()}{PREFIX_SEPARATOR}")


def owning_app(trigger_name: str, apps: Dict[str, Set[str]]) -> Optional[str]:
    """The app among ``apps`` (name to cached triggers) the trigger belongs to: a catalogue
    match first, else the longest app name its prefix matches; None when none does."""
    matches = [app for app, triggers in apps.items() if belongs_to_app(trigger_name, app, triggers)]
    if not matches:
        return None
    return max(matches, key=lambda app: (bool(apps[app]), len(app)))


def _connections(db: Session, entity_pk: int, status: Optional[str] = None) -> List[ComposioConnection]:
    """The entity's connection rows, of one status when given."""
    query = db.query(ComposioConnection).filter(ComposioConnection.entity_id == entity_pk)
    if status is not None:
        query = query.filter(ComposioConnection.status == status)
    return query.all()


def live_account_for_trigger(db: Session, entity_pk: int, trigger_name: str) -> Optional[str]:
    """The Composio account id of the entity's safest ACTIVE connection for the trigger's app:
    prefers ``read_only`` then inheritable default/standard bindings over ``write_approved``."""
    active = _connections(db, entity_pk, CONNECTED)
    owner = owning_app(trigger_name, cached_triggers_by_app(db, (row.app_name for row in active)))
    if not owner:
        return None
    matches = [r for r in active if r.app_name.upper() == owner and r.connection_id]
    if not matches:
        return None
    matches.sort(
        key=lambda r: (
            0 if getattr(r, "scope_tier", "standard") == "read_only" else (1 if getattr(r, "inheritable", True) else 2),
            0 if getattr(r, "is_default", True) else 1,
        )
    )
    return matches[0].connection_id or None


def create_trigger(
    db: Session, client: Any, entity: Dict[str, Any], trigger_name: str,
    trigger_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Create the trigger at Composio for the workspace's entity (``{"id", "composio_entity_id"}``),
    on its live account for the trigger's app when there is one; answers the client's dict."""
    account_id = live_account_for_trigger(db, entity["id"], trigger_name)
    return client.subscribe_to_trigger(
        entity["composio_entity_id"], trigger_name, trigger_config, connected_account_id=account_id,
    )


class TriggerTaken(Exception):
    """The workspace's one subscription for the trigger name is active for another target."""

    def __init__(self) -> None:
        super().__init__(TRIGGER_TAKEN_MESSAGE)


@dataclass(frozen=True)
class NewSubscription:
    """A trigger instance Composio has just made, to record for the workspace's entity."""

    entity_pk: int
    trigger_name: str
    instance_id: Optional[str]
    callback_url: str
    agent_id: Optional[int] = None
    workflow_id: Optional[int] = None


def _remove_instance(client: Any, instance_id: Optional[str]) -> None:
    """Best effort: a trigger instance Composio cannot remove is logged, never raised."""
    if not instance_id:
        return
    try:
        if not client.unsubscribe_trigger(instance_id):
            logger.warning("[TRIGGERS] Composio did not remove trigger instance %s", instance_id)
    except Exception:
        logger.exception("[TRIGGERS] Composio could not remove trigger instance %s", instance_id)


def subscription_row(db: Session, entity_pk: int, trigger_name: str, *, lock: bool = False) -> Optional[TriggerSubscription]:
    """The entity's row for the trigger name, matched whatever its case (Composio treats
    ``GITHUB_COMMIT_EVENT`` and ``github_commit_event`` as one trigger); an active one first.
    The stored name keeps its case: the webhook routing matches events against it. ``lock``
    takes the row ``FOR UPDATE``, so a second save waits and then sees the first one's write."""
    query = (
        db.query(TriggerSubscription)
        .filter(TriggerSubscription.entity_id == entity_pk,
                func.upper(TriggerSubscription.trigger_name) == (trigger_name or "").upper())
        .order_by(TriggerSubscription.is_active.desc(), TriggerSubscription.id)
    )
    return (query.with_for_update() if lock else query).first()


def _refuse_if_taken(row: Optional[TriggerSubscription], agent_id: Optional[int], workflow_id: Optional[int]) -> None:
    """Raise ``TriggerTaken`` when the row is active for another agent or Playbook: taking it
    over would silently stop the first one's trigger."""
    if row is not None and row.is_active and (row.agent_id, row.workflow_id) != (agent_id, workflow_id):
        raise TriggerTaken()


def _remove_unsaved_instance(db: Session, client: Any, sub: NewSubscription) -> None:
    """After a failed save, remove the new instance at Composio so none is orphaned, unless
    the row still holds that same id (Composio's create can answer the instance a row
    already has): that one is working and stays. When the row cannot be read, nothing is
    removed: an orphan is cheaper than a deleted trigger that still routes."""
    try:
        row = subscription_row(db, sub.entity_pk, sub.trigger_name)
    except Exception:
        logger.exception("[TRIGGERS] Could not read the %s row; its new instance is left", sub.trigger_name)
        return
    if row is not None and row.composio_subscription_id == sub.instance_id:
        return
    _remove_instance(client, sub.instance_id)


def _reuse_or_add(db: Session, sub: NewSubscription) -> Tuple[TriggerSubscription, Optional[str]]:
    """The entity's one row for the trigger name, reused or added, now pointing at the new
    instance; also the instance id the row held while it was still active. Refuses a row
    another target took meanwhile."""
    row = subscription_row(db, sub.entity_pk, sub.trigger_name, lock=True)
    _refuse_if_taken(row, sub.agent_id, sub.workflow_id)
    replaced = row.composio_subscription_id if row is not None and row.is_active else None
    if row is None:
        row = TriggerSubscription(entity_id=sub.entity_pk, trigger_name=sub.trigger_name)
        db.add(row)
    row.callback_url = sub.callback_url
    row.composio_subscription_id = sub.instance_id
    row.agent_id = sub.agent_id
    row.workflow_id = sub.workflow_id
    row.is_active = True
    return row, replaced


def _lost_the_race(exc: IntegrityError) -> bool:
    """Whether a failed save broke the one-row-per-trigger-name index: another request saved
    the same new trigger name first."""
    diag = getattr(getattr(exc, "orig", None), "diag", None)
    return getattr(diag, "constraint_name", None) == UNIQUE_TRIGGER_INDEX or UNIQUE_TRIGGER_INDEX in str(exc.orig)


def save_subscription(db: Session, client: Any, sub: NewSubscription, *, commit: bool = True) -> TriggerSubscription:
    """Record a trigger instance Composio has just made. When the row cannot be saved, the
    instance is removed at Composio (best effort) so none is left orphaned, and the error is
    raised; a save that lost a race for a new trigger name raises ``TriggerTaken``. An instance
    the reused row held before is removed once the new one is saved. ``commit=False`` leaves
    the commit to the caller; the row is written in a savepoint."""
    try:
        with db.begin_nested():
            row, replaced = _reuse_or_add(db, sub)
        if commit:
            db.commit()
    except Exception as exc:
        if commit:
            db.rollback()
        logger.exception("[TRIGGERS] Could not save the %s subscription", sub.trigger_name)
        _remove_unsaved_instance(db, client, sub)
        if isinstance(exc, IntegrityError) and _lost_the_race(exc):
            raise TriggerTaken() from exc
        raise
    if replaced and replaced != sub.instance_id:
        _remove_instance(client, replaced)
    return row


def subscribe_trigger(
    db: Session, client: Any, entity: Dict[str, Any], trigger_name: str, callback_url: str, *,
    agent_id: Optional[int] = None, workflow_id: Optional[int] = None,
    trigger_config: Optional[Dict[str, Any]] = None, commit: bool = True,
) -> TriggerSubscription:
    """Subscribe the workspace to a trigger, the one way every caller does it: check, create at
    Composio, save. A subscription active for another agent or Playbook raises ``TriggerTaken``
    before anything is created, so nothing is left to clean up; a failed save removes the new
    instance (``save_subscription``). ``commit=False`` leaves the commit to the caller."""
    _refuse_if_taken(subscription_row(db, entity["id"], trigger_name), agent_id, workflow_id)
    created = create_trigger(db, client, entity, trigger_name, trigger_config)
    sub = NewSubscription(entity["id"], trigger_name, created.get("id"), callback_url, agent_id, workflow_id)
    return save_subscription(db, client, sub, commit=commit)


def switch_off_app_triggers(db: Session, client: Any, entity_pk: int, app_name: str) -> List[int]:
    """Switch off this entity's active trigger subscriptions for the app, at Composio and
    here; answer the ids switched off. Another app's, and another entity's, are untouched.
    Every app the entity has a row for competes for a trigger, so the longest prefix wins."""
    app = app_name.upper()
    apps = cached_triggers_by_app(db, {app, *(row.app_name for row in _connections(db, entity_pk))})
    active = (
        db.query(TriggerSubscription)
        .filter(TriggerSubscription.entity_id == entity_pk, TriggerSubscription.is_active.is_(True))
        .all()
    )
    theirs = [s for s in active if owning_app(s.trigger_name, apps) == app]
    for subscription in theirs:
        _remove_instance(client, subscription.composio_subscription_id)
        subscription.is_active = False
    if theirs:
        db.commit()
        logger.info("[DISCONNECT] Switched off %d %s trigger subscription(s)", len(theirs), app)
    return [s.id for s in theirs]


def switch_off_after_disconnect(db: Session, client: Any, entity_pk: int, app_name: str) -> None:
    """Disconnect's switch-off, best effort: Composio holds no account for the app any more
    and the row says so already, so a failure here is rolled back and logged, never raised."""
    try:
        switch_off_app_triggers(db, client, entity_pk, app_name)
    except Exception:
        db.rollback()
        logger.exception("[DISCONNECT] Could not switch off the %s trigger subscriptions", app_name.upper())
