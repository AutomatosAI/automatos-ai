"""PRD-299 wave 3 (watches): a server key sets and cancels Watches (scope ``watches:write``).

Both run on the key's call; neither waits for a person.

**Setting** (``set_by_a_key`` on ``handlers_watches.create_watch``). A key's Watch reports and acts on nothing:

- **Its policy only reports**: one of ``services.rooms.watches.REPORT_ONLY`` (run_and_report, watch_change,
  persistent), the set a room's Watch keeps to. Any other policy, ``score_and_improve`` among them, is refused
  by name (``POLICY_REFUSED``). It has no action budget and names no allowed actions: either field set on the
  call is refused by name (``ACTION_BUDGET_REFUSED``, ``ALLOWED_ACTIONS_REFUSED``); the row is stored with a
  budget of 0 and an empty allowed-actions list.
- **What keeps it from acting** is its report-only policy (``services.watch_decider.POLICY_TABLE``: none of the
  three acts on a low score or a failure) and its action budget of 0 (``WatchService.record_action`` refuses an
  action once the actions taken reach the budget). The empty allowed-actions list adds nothing: the decision
  step reads an empty list as the target kind's default actions (``WatchDecider.allowed_actions``). A
  run_and_report or watch_change Watch still has its work's output scored by the judge model once, when the
  work reaches its final state, on the workspace's spend; a persistent one is not scored.
- **Its target is work the key reads**: the target kind's read scope (``watch_key_view.TARGET_SCOPE``) held, else
  ``TARGET_NOT_READ``; and in the key's workspace, which the handler's own lookup already holds.
- **It is the key's**: the key's principal (``sdk:<key id>``, ``server_key_principal``) is written into the row's
  ``created_by``, the text column a Watch records its maker in, from the server and never from a parameter
  (``SET_BY_THE_SERVER`` is taken out of every call). No agent owns it and it names no chat.
- **Where it reports**: a Watch's notices (``services.watch_notifications``) and its cancelled report
  (``watch_service._say_cancelled_in_chat``) resolve ``created_by`` to a person (``resolve_recorded_person``);
  a key's principal is no person's Clerk id or email, so it resolves to nobody. With no origin chat and no
  person, ``chat_messenger.post_background_message`` finds no chat and posts nothing: a key's Watch posts into
  no person's chat and opens no Auto thread. Its notices ring the workspace's bell, as a Watch nobody made does.
- **A cap**: at most ``LIVE_WATCHES_PER_KEY`` of the key's Watches live at once, counted from the rows its
  principal is recorded on while a lock named for the key is held to the end of the call's transaction
  (``ONE_KEYS_WATCHES``), so two calls at once cannot both pass the count.
- **One Watch per target**, as before: a target another Watch already follows is refused
  (``ALREADY_WATCHED``) and that Watch is not shown; the key's own is answered as it is.

**Cancelling** (``cancelled_by_its_key`` on ``handlers_watches.cancel_watch``): only a Watch this key set. Any
other Watch of the workspace is refused with ``NOT_THE_KEYS``; a room's, another workspace's or an id that names
no Watch answers as one not found, in the service's own words. Nothing else changes: the work it watched runs on.

The answers carry the Watch as a key reads it (``watch_key_view``). A failure the handler wrote from an
exception reads as one fixed sentence. Any other turn runs both handlers as before.
"""
from __future__ import annotations

import functools
import logging
import uuid
from typing import Any, Awaitable, Callable, Dict, Mapping, Optional

from starlette.concurrency import run_in_threadpool

from modules.tools.discovery.watch_key_view import TARGET_NOUN, TARGET_SCOPE, watch_answer_for_a_key

logger = logging.getLogger(__name__)

Handler = Callable[[Any, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

LIVE_WATCHES_PER_KEY = 5
NO_ACTION_BUDGET = 0
# One key's Watches, one call at a time: a transaction lock named for the key.
ONE_KEYS_WATCHES = "SELECT pg_advisory_xact_lock(hashtext(:key))"
WATCHES_LOCK_KEY = "key-watches:{principal}"
POLICY, ACTION_BUDGET, ALLOWED_ACTIONS = "policy", "action_budget", "allowed_actions"
TARGET_TYPE, WATCH_ID = "target_type", "watch_id"
# What the server sets on a key's Watch, never the call.
SET_BY_THE_SERVER = ("_created_by", "created_by", "_agent_id", "owner_agent_id", "_origin_chat_id",
                     "origin_chat_id")
CREATED_BY = "_created_by"

POLICY_REFUSED = ("A key's Watch only reports: its policy is run_and_report, watch_change or persistent. "
                  "score_and_improve, or any other policy, acts on the work and is a person's to set. Nothing "
                  "was set.")
ACTION_BUDGET_REFUSED = "A key's Watch takes no actions, so it has no action budget (action_budget). Nothing was set."
ALLOWED_ACTIONS_REFUSED = "A key's Watch takes no actions, so it names none (allowed_actions). Nothing was set."
TARGET_NOT_READ = "This key does not hold {scope}, so it does not watch {noun}. Nothing was set."
KEY_FULL = (f"This key already has {LIVE_WATCHES_PER_KEY} live Watches. Cancel one first. Nothing was set.")
ALREADY_WATCHED = "That work is already watched, so a second Watch was not set. Nothing was set."
NOT_SET = "The Watch could not be set just now. Nothing was set."
NOT_THE_KEYS = "A key cancels only a Watch it set. This Watch was set by someone else, so it was not cancelled."
NOT_CANCELLED = "The Watch could not be cancelled just now. Nothing was changed."
NO_KEY = "This key could not be read, so nothing was changed."
# The handlers' failures written from an exception, read by a key as one fixed sentence.
CREATE_FAILED_PREFIX = "Failed to create watch"
CANCEL_FAILED_PREFIX = "Failed to cancel watch"


def _refused(sentence: str, field: Optional[str] = None) -> Dict[str, Any]:
    refusal: Dict[str, Any] = {"success": False, "error": sentence}
    return {**refusal, "refused_field": field} if field else refusal


def _principal() -> Optional[str]:
    from core.security.surface import server_key_principal

    return server_key_principal()


def shape_refusal(params: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Why a key's Watch is not set as the call asks, read from the call alone (see the module); None when it
    may go on."""
    from services.rooms.watches import REPORT_ONLY

    if params.get(ALLOWED_ACTIONS) is not None:
        return _refused(ALLOWED_ACTIONS_REFUSED, ALLOWED_ACTIONS)
    if params.get(ACTION_BUDGET) is not None:
        return _refused(ACTION_BUDGET_REFUSED, ACTION_BUDGET)
    policy = params.get(POLICY)
    if policy is not None and (not isinstance(policy, str) or policy not in REPORT_ONLY):
        return _refused(POLICY_REFUSED, POLICY)
    return target_refusal(params.get(TARGET_TYPE))


def target_refusal(target_type: Any) -> Optional[Dict[str, Any]]:
    """A target kind whose read scope the key does not hold; None for one it holds, and for a kind the
    handler refuses itself."""
    from core.security.surface import key_reads

    scope = TARGET_SCOPE.get(str(target_type))
    if scope is None or key_reads(scope):
        return None
    return _refused(TARGET_NOT_READ.format(scope=scope, noun=TARGET_NOUN[str(target_type)]), TARGET_TYPE)


def live_watches_of(db: Any, workspace_id: Any, principal: str) -> int:
    """How many of the key's Watches in the workspace are live."""
    from sqlalchemy import func

    from core.models.watch_enums import LIVE_WATCH_STATUSES
    from core.models.watches import Watch

    live = [status.value for status in LIVE_WATCH_STATUSES]
    return int(db.query(func.count(Watch.id)).filter(
        Watch.workspace_id == str(workspace_id), Watch.created_by == principal, Watch.status.in_(live),
    ).scalar() or 0)


def _held_and_full(db: Any, workspace_id: Any, principal: str) -> bool:
    """The key's lock taken (to the end of the transaction), then whether its live Watches fill the cap."""
    from sqlalchemy import text

    db.execute(text(ONE_KEYS_WATCHES), {"key": WATCHES_LOCK_KEY.format(principal=principal)})
    return live_watches_of(db, workspace_id, principal) >= LIVE_WATCHES_PER_KEY


def as_the_key_sets_it(params: Mapping[str, Any], principal: str) -> Dict[str, Any]:
    """The call the handler is given: without what the server sets, the key as its maker, no action budget."""
    kept = {key: value for key, value in params.items() if key not in SET_BY_THE_SERVER and value is not None}
    return {**kept, CREATED_BY: principal, ACTION_BUDGET: NO_ACTION_BUDGET}


def kept_as_the_keys(db: Any, principal: str, result: Any) -> Dict[str, Any]:
    """The handler's answer as the key's: a new Watch stored with no allowed actions; the key's own Watch already
    on the target answered as it is; anyone else's refused; a failure from an exception as ``NOT_SET``."""
    from core.models.watches import Watch
    from services.rooms.ids import watch_id as parsed_watch_id

    if not (isinstance(result, dict) and result.get("success")):
        error = str((result or {}).get("error") or "") if isinstance(result, dict) else ""
        return _refused(NOT_SET) if not error or error.startswith(CREATE_FAILED_PREFIX) else dict(result)
    shown = result.get("watch") if isinstance(result.get("watch"), Mapping) else {}
    watch_id = parsed_watch_id(shown.get("id"))
    watch = db.get(Watch, uuid.UUID(str(watch_id))) if watch_id else None
    if watch is None or watch.created_by != principal:
        return _refused(ALREADY_WATCHED)
    if not result.get("existing"):
        watch.allowed_actions = []
        db.flush()
    return watch_answer_for_a_key(result, True)


async def _set_as_a_key(handler: Handler, db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    principal = _principal()
    if not principal:
        return _refused(NO_KEY)
    refusal = shape_refusal(params)
    if refusal is not None:
        logger.info("[watches] %s's Watch refused: %s", principal, refusal["error"])
        return refusal
    if await run_in_threadpool(_held_and_full, db, workspace_id, principal):
        return _refused(KEY_FULL)
    result = await handler(db, workspace_id, as_the_key_sets_it(params, principal))
    return await run_in_threadpool(kept_as_the_keys, db, principal, result)


def set_by_a_key(handler: Handler) -> Handler:
    """Wrap ``platform_create_watch``: on a server key's turn the Watch is set as the module says; on any other
    turn as before."""
    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        from core.security.surface import server_key_turn

        if not server_key_turn():
            return await handler(db, workspace_id, params)
        return await _set_as_a_key(handler, db, workspace_id, params)
    return wrapped


def whose_watch(db: Any, workspace_id: Any, raw: Any, principal: str) -> str:
    """``"none"`` for an id that names no Watch of the workspace, or a room's; ``"theirs"`` for a Watch someone
    else set; ``"mine"`` for one this key set."""
    from services.rooms.ids import watch_id as parsed_watch_id
    from services.rooms.later_work_changes import a_rooms_watch_id
    from services.watch_service import WatchService

    number = parsed_watch_id(raw)
    watch = WatchService.get_watch(db, workspace_id, number) if number else None
    if watch is None or a_rooms_watch_id(db, workspace_id, number):
        return "none"
    return "mine" if watch.created_by == principal else "theirs"


def _cancel_answered(result: Any) -> Dict[str, Any]:
    if isinstance(result, dict) and result.get("success"):
        return watch_answer_for_a_key(result, True)
    error = str((result or {}).get("error") or "") if isinstance(result, dict) else ""
    return _refused(NOT_CANCELLED) if not error or error.startswith(CANCEL_FAILED_PREFIX) else dict(result)


async def _cancel_as_a_key(handler: Handler, db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    from modules.tools.discovery.room_watches import not_found_elsewhere

    principal, raw = _principal(), params.get(WATCH_ID)
    if not principal:
        return _refused(NO_KEY)
    if not raw:
        return await handler(db, workspace_id, params)
    whose = await run_in_threadpool(whose_watch, db, workspace_id, raw, principal)
    if whose == "none":
        return not_found_elsewhere(workspace_id, raw)
    if whose == "theirs":
        return _refused(NOT_THE_KEYS)
    return _cancel_answered(await handler(db, workspace_id, params))


def cancelled_by_its_key(handler: Handler) -> Handler:
    """Wrap ``platform_cancel_watch``: on a server key's turn only a Watch this key set is cancelled; on any
    other turn as before."""
    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        from core.security.surface import server_key_turn

        if not server_key_turn():
            return await handler(db, workspace_id, params)
        return await _cancel_as_a_key(handler, db, workspace_id, params)
    return wrapped


__all__ = [
    "ACTION_BUDGET_REFUSED", "ALLOWED_ACTIONS_REFUSED", "ALREADY_WATCHED", "KEY_FULL", "LIVE_WATCHES_PER_KEY",
    "NOT_THE_KEYS", "POLICY_REFUSED", "TARGET_NOT_READ", "as_the_key_sets_it", "cancelled_by_its_key",
    "kept_as_the_keys", "live_watches_of", "set_by_a_key", "shape_refusal", "target_refusal", "whose_watch",
]
