"""PRD-287 Wave 4 (US-406, decision D11): a workspace's owners and admins are told once when a key in use
stops working or a model its agents are on is retired.

One notification type, ``model_stopped_working``, for two changes, each told once:

* **A key in use goes from ``works`` to ``refused``.** The writer of a key's state (Test, the daily check,
  the second check after a refused call) claims the change with one compare-and-set, ``claim_refusal``: it
  writes the refused state only where the row still holds ``works``, and the statement's row count says
  whether this writer made the change. Postgres locks the row for the UPDATE and applies the condition to
  the row as it is once the lock is held, so of two writers that see the same refusal at the same moment,
  the second finds ``refused`` and changes nothing. Only the writer that claimed it calls
  ``tell_key_refused``, after its commit. A Save never makes the change: it writes a new row. "In use": the
  key is active, its workspace's "use my key" switch for its provider is on, and the install reads a
  workspace's keys (``key_resolver.own_keys_readable``). A key not in use is told to nobody.
* **A model in use is retired.** Each retirement of a catalogue row writes ``deprecated`` only over a row
  that was not: the refresh locks the rows it is about to retire and retires only those
  (``ProviderCatalogSync._deprecate_unlisted``), and a refused model's UPDATE names
  ``status <> 'deprecated'`` (``model_refusals._retire_route``). The rows a writer retired are therefore
  exactly the ones it changed, and a second detection retires, and tells, nothing. ``tell_models_retired``
  tells each workspace with an agent saved on such a model (as the factory calls it,
  ``model_refusals.is_the_agents_model``; a session agent does not run on its model), with how many of its
  agents are on it; a workspace with none is not told.

What it says: the provider's label and, for a key, its display name, never the key and never the
provider's words (``check_message``, which only those who manage keys read); for a model, its name and how
many agents are on it. Both say where to fix it, Settings -> Models, and link there: ``link_type``
``model_key`` or ``model``, ``link_id`` the provider's slug.

Who: the workspace's owners and admins (``services.push.recipients.workspace_admins``), one dispatch each
with their own ``user_id``, so the bell row is theirs alone and the push reaches only them. The event is in
the ``needs_answer`` push type; with no switch of its own it follows the person's ``approval_pending``
switch (``services.push.payload.FOLLOWS_SWITCH``).

When: after the state is committed, on the writer's own session, then committed; one workspace's notice at
a time, so one that fails does not stop the others. A failure is logged and undoes nothing. Every writer
runs on a thread with no event loop, so the dispatch runs there; were one to run on a loop, the notice
would go to a thread of its own with a session of its own, never blocking the loop.
"""
from __future__ import annotations

import asyncio
import logging
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from sqlalchemy import bindparam, text

logger = logging.getLogger(__name__)

EVENT_TYPE = "model_stopped_working"
KEY_LINK = "model_key"
MODEL_LINK = "model"
STATUS = "action_required"
WHERE_TO_FIX = "Settings → Models"
# A name a person typed, or a model's, as the notice carries it.
NAME_CHARS = 80
KEY_TITLE = "Your {provider} key stopped working"
KEY_MESSAGE = "{provider} refused {key}. Replace it in " + WHERE_TO_FIX + " so your agents can use {provider} again."
NAMED_KEY = 'the key "{name}"'
UNNAMED_KEY = "your saved key"
MODEL_TITLE = "{model} is no longer offered by {provider}"
MODEL_MESSAGE = ("{agents} in this workspace {verb} on {model}, which {provider} no longer offers. "
                 "Choose another model for {them} in " + WHERE_TO_FIX + ".")
NOTICE_THREADS = 1

# The key's provider and name, only while it is in use: active, and its workspace's switch for its provider on
# (the switch read as ``key_daily_check`` reads it). Scoped to the key's own workspace.
_KEY_IN_USE = text(
    "SELECT k.provider, k.display_name FROM user_api_keys k JOIN workspaces w ON w.id = k.workspace_id "
    "WHERE k.id = :id AND k.workspace_id = CAST(:workspace_id AS uuid) AND k.is_active IS TRUE "
    "AND (w.settings -> CAST(:overrides AS text) ->> k.provider) = 'true'"
)
# The compare-and-set: a refused key's state, written only over ``works``.
_CLAIM_REFUSAL = text(
    "UPDATE user_api_keys SET check_status = :check_status, checked_at = :checked_at, "
    "check_message = :check_message WHERE id = :id AND workspace_id = CAST(:workspace_id AS uuid) "
    "AND check_status = :works"
)
# The agents of any workspace whose saved model may be one of ``models`` (the caller keeps those whose provider
# and model are a retired route's). Each row names its workspace; a notice goes to that workspace only.
_AGENTS_ON = text(
    "SELECT workspace_id, model_config ->> 'provider' AS provider, model_config ->> 'model_id' AS model_id, "
    "configuration FROM agents WHERE workspace_id IS NOT NULL AND model_config ->> 'model_id' IN :models"
).bindparams(bindparam("models", expanding=True))
# The install's names of the retired routes.
_ROUTE_NAMES = text(
    "SELECT serving_provider, model_id, display_name FROM llm_models "
    "WHERE workspace_id IS NULL AND model_id IN :models"
).bindparams(bindparam("models", expanding=True))

_lock = threading.Lock()
_executor: Optional[ThreadPoolExecutor] = None


@dataclass(frozen=True)
class Notice:
    """What one workspace is told."""

    title: str
    message: str
    link_type: str
    link_id: str


@dataclass(frozen=True)
class Delivery:
    """One workspace's notice, and the people (``users.id``) it goes to."""

    workspace_id: str
    people: Tuple[int, ...]
    notice: Notice


# ── the key ────────────────────────────────────────────────────────────────


def claim_refusal(db: Any, values: Mapping[str, Any]) -> bool:
    """Write a refused key's state (``values``: the three state columns, ``id`` and ``workspace_id``) only
    where the row still holds ``works``. True when this statement made the change: the caller, and no one
    else, tells the owners once its commit is done. Raised to the caller, whose write it is."""
    from core.models.model_catalog_columns import KEY_WORKS

    result = db.execute(_CLAIM_REFUSAL, {**values, "workspace_id": str(values["workspace_id"]), "works": KEY_WORKS})
    return result.rowcount == 1


def tell_key_refused(db: Any, key_id: int, workspace_id: Any) -> None:
    """Tell the owners and admins of ``workspace_id`` that its key ``key_id`` stopped working, when the key
    is in use. Call it once, after committing the change ``claim_refusal`` claimed. Never raises."""
    try:
        deliveries = _key_deliveries(db, key_id, str(workspace_id))
    except Exception:  # noqa: BLE001 — logged; the key's state stays as saved
        logger.exception("[model-notice] who to tell that key %s stopped working could not be read", key_id)
        _rollback(db)
        return
    _send(db, deliveries)


def _key_deliveries(db: Any, key_id: int, workspace_id: str) -> Tuple[Delivery, ...]:
    from core.llm.key_resolver import BYOK_OVERRIDES_KEY, own_keys_readable

    if not own_keys_readable():
        return ()
    row = db.execute(_KEY_IN_USE, {"id": key_id, "workspace_id": workspace_id,
                                   "overrides": BYOK_OVERRIDES_KEY}).first()
    if row is None:
        logger.info("[model-notice] key %s is not in use: nobody is told it stopped working", key_id)
        return ()
    return _for_admins(db, workspace_id, key_notice(row.provider, row.display_name))


def key_notice(provider: str, display_name: Optional[str]) -> Notice:
    """The words for a key in use that ``provider`` refused: its label and the key's name, nothing else."""
    label = provider_label(provider)
    name = _clamped(display_name)
    key = NAMED_KEY.format(name=name) if name else UNNAMED_KEY
    return Notice(title=KEY_TITLE.format(provider=label), message=KEY_MESSAGE.format(provider=label, key=key),
                  link_type=KEY_LINK, link_id=_slug(provider))


# ── the model ──────────────────────────────────────────────────────────────


def tell_models_retired(db: Any, routes: Iterable[Tuple[str, str]]) -> None:
    """Tell each workspace with an agent on one of ``routes`` (serving provider, model id), retired and
    committed by the caller, that it is retired: one notice for each model and workspace. Never raises."""
    retired = tuple(dict.fromkeys((_slug(provider), model_id) for provider, model_id in routes))
    if not retired:
        return
    try:
        deliveries = _model_deliveries(db, retired)
    except Exception:  # noqa: BLE001 — logged; the models stay retired
        logger.exception("[model-notice] who to tell that %d models were retired could not be read", len(retired))
        _rollback(db)
        return
    _send(db, deliveries)


def _model_deliveries(db: Any, retired: Sequence[Tuple[str, str]]) -> Tuple[Delivery, ...]:
    counts = agents_on(db, retired)
    if not counts:
        return ()
    names = _route_names(db, retired)
    deliveries: List[Delivery] = []
    for (workspace_id, provider, model_id), count in sorted(counts.items()):
        notice = model_notice(provider, names.get((provider, model_id)) or model_id, count)
        deliveries.extend(_for_admins(db, workspace_id, notice))
    return tuple(deliveries)


def agents_on(db: Any, retired: Sequence[Tuple[str, str]]) -> Counter:
    """How many agents of each workspace are saved on each retired route: ``(workspace, provider, model)``.
    An agent counts when its provider is the route's and the factory would call the route's model for it;
    a session agent never does (its model is set on its machine)."""
    candidates = sorted({name for _provider, model_id in retired for name in _saved_as(model_id)})
    counts: Counter = Counter()
    for row in db.execute(_AGENTS_ON, {"models": candidates}).fetchall():
        route = _route_of(row, retired)
        if route is not None:
            counts[(str(row.workspace_id), *route)] += 1
    return counts


def _saved_as(model_id: str) -> Tuple[str, ...]:
    """The ids an agent on ``model_id`` may be saved with: the id, or without the vendor prefix the
    factory adds (``model_refusals.is_the_agents_model``)."""
    _vendor, _slash, bare = model_id.partition("/")
    return (model_id, bare) if bare else (model_id,)


def _route_of(row: Any, retired: Sequence[Tuple[str, str]]) -> Optional[Tuple[str, str]]:
    from core.cli_runtime import is_cli_agent
    from core.llm.model_refusals import is_the_agents_model
    from core.llm.providers import normalize_slug

    if is_cli_agent(row.configuration if isinstance(row.configuration, Mapping) else None):
        return None
    provider = normalize_slug(row.provider)
    return next((route for route in retired
                 if route[0] == provider and is_the_agents_model(row.model_id, route[1])), None)


def _route_names(db: Any, retired: Sequence[Tuple[str, str]]) -> Dict[Tuple[str, str], str]:
    rows = db.execute(_ROUTE_NAMES, {"models": sorted({model_id for _p, model_id in retired})}).fetchall()
    return {(row.serving_provider, row.model_id): row.display_name for row in rows if row.display_name}


def model_notice(provider: str, model_name: str, count: int) -> Notice:
    """The words for a retired model ``count`` agents of one workspace are on."""
    label = provider_label(provider)
    name = _clamped(model_name) or model_name
    one = count == 1
    message = MODEL_MESSAGE.format(agents=f"{count} agent{'' if one else 's'}", verb="is" if one else "are",
                                   model=name, provider=label, them="it" if one else "them")
    return Notice(title=MODEL_TITLE.format(model=name, provider=label), message=message,
                  link_type=MODEL_LINK, link_id=_slug(provider))


# ── shared ─────────────────────────────────────────────────────────────────


def provider_label(provider: str) -> str:
    """The provider's label from the registry ("OpenAI"), else its name as given."""
    from core.llm.providers import get_spec

    spec = get_spec(provider)
    return spec.label if spec is not None else str(provider)


def _slug(provider: str) -> str:
    from core.llm.providers import normalize_slug

    return normalize_slug(provider) or str(provider)


def _clamped(value: Optional[str]) -> Optional[str]:
    from core.services.notification_columns import clamp

    cleaned = " ".join(str(value).split()) if value else ""
    return clamp(cleaned, NAME_CHARS) or None


def _for_admins(db: Any, workspace_id: str, notice: Notice) -> Tuple[Delivery, ...]:
    """The notice for ``workspace_id``'s owners and admins; nothing when it has none."""
    from services.push.recipients import workspace_admins

    people = tuple(workspace_admins(db, workspace_id))
    return (Delivery(workspace_id=workspace_id, people=people, notice=notice),) if people else ()


def _send(db: Any, deliveries: Sequence[Delivery]) -> None:
    """Send on the writer's session, inline; from an event loop, on a thread with a session of its own."""
    if not deliveries:
        return
    if _loop_running():
        _pool().submit(_send_on_own_session, tuple(deliveries))
        return
    send_on(db, deliveries)


def send_on(db: Any, deliveries: Sequence[Delivery]) -> None:
    """Dispatch each workspace's notice to each of its people, and commit it; one that fails is logged and
    rolled back, and the next is still sent. The dispatcher never commits: this does, once a workspace."""
    for delivery in deliveries:
        try:
            asyncio.run(_dispatch(db, delivery))
            db.commit()
        except Exception:  # noqa: BLE001 — logged; the state stays as saved
            logger.exception("[model-notice] the %s notice to workspace %s was not sent",
                             delivery.notice.link_type, delivery.workspace_id)
            _rollback(db)


async def _dispatch(db: Any, delivery: Delivery) -> None:
    from core.services.notification_dispatcher import NotificationDispatcher

    dispatcher = NotificationDispatcher(db, delivery.workspace_id)
    notice = delivery.notice
    for person in delivery.people:
        await dispatcher.dispatch(event_type=EVENT_TYPE, title=notice.title, message=notice.message,
                                  link_type=notice.link_type, link_id=notice.link_id, status=STATUS, user_id=person)


def _send_on_own_session(deliveries: Sequence[Delivery]) -> None:
    from core.database.database import SessionLocal

    try:
        db = SessionLocal()
    except Exception:  # noqa: BLE001 — logged; nothing else depends on the notice
        logger.exception("[model-notice] no session to send %d notices on", len(deliveries))
        return
    try:
        send_on(db, deliveries)
    finally:
        db.close()


def _rollback(db: Any) -> None:
    try:
        db.rollback()
    except Exception:  # noqa: BLE001 — logged; the caller's state was committed before the notice
        logger.exception("[model-notice] the session could not be rolled back after a notice failed")


def _loop_running() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _pool() -> ThreadPoolExecutor:
    global _executor
    with _lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(max_workers=NOTICE_THREADS, thread_name_prefix="model-notice")
        return _executor


__all__ = [
    "EVENT_TYPE", "KEY_LINK", "MODEL_LINK", "STATUS", "WHERE_TO_FIX", "Delivery", "Notice", "agents_on",
    "claim_refusal", "key_notice", "model_notice", "provider_label", "send_on", "tell_key_refused",
    "tell_models_retired",
]
