"""PRD-299 Wave 2: what a Mission records of a server key, and the plan approval it waits for.

A server key holding ``missions:write`` starts and changes Missions over MCP. The Mission is the
workspace's own work, as a ticket or a Playbook run a key starts through its REST routes is
(PRD-274), and it is the key's request on record, never the owner's:

- **Who started it.** A Mission a key creates carries ``started_by`` on its config: the kind
  (``core.auth.server_key_gate.API_KEY_FILER``) and the key's principal
  (``core.security.surface.server_key_principal``). It is server-set: a caller's config never
  carries it (``as_its_creator_may_set`` drops it on every creation path).
- **A person approves its plan.** A Mission whose plan a key made, changed or asked to be
  replanned carries ``plan_by_a_key``. Such a plan is never approved without a person: not by the
  approval policy (``auto_below_budget``, ``full_auto`` and its autonomy dial), not by a call's
  ``auto_approve``, and not by the policy's countdown (``plan_approval``, ``waits_for_a_person``).
- **Never the owner's settings.** A key's call sets none of ``KEY_HELD_MISSION_CONFIG`` (the
  handler refuses each by name, ``modules/tools/discovery/mission_key_writes.py``; this drops them
  as well, on every creation path).
- **Its goal is a record.** A step of a Mission a key started is told its goal as the key sent it,
  never as "the owner's goal, in their words" (``as_the_missions_record``).
- **Its memory says so.** What the workspace's memory keeps of a Mission a key started (its summary,
  a step that failed for good, a step that passed after retries,
  ``core/services/mission_memory_service.py``) opens with ``KEYS_MISSION_MEMORY`` and carries the
  key's principal as ``written_by`` (``memory_written_by``), as a memory a key stores does, so it is
  recalled as stored through a key, never as the owner's words.

Stdlib at import; the rest is imported where it is used.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, FrozenSet, Mapping, Optional

STARTED_BY = "started_by"
PLAN_BY_A_KEY = "plan_by_a_key"
RECORD_KEYS = frozenset({STARTED_BY, PLAN_BY_A_KEY})
KIND, BY, CHANGE, AT = "kind", "id", "change", "at"
EARLIER = "earlier"  # in plan_by_a_key: the other keys that made or changed the plan before this one
CREATED, PLAN_UPDATED, REPLANNED = "created", "plan_updated", "replanned"
# The policy's countdown, which approves a waiting plan when it runs out (check_approval_countdowns).
COUNTDOWN_KEYS = frozenset({"approval_deadline_at", "approval_countdown_seconds"})

# F155: what a widget turn's Mission never carries: the owner's settings.
WIDGET_HELD_MISSION_CONFIG = frozenset({"cost_ceiling", "auto_approve"})
# PRD-299 W2: the owner's settings a server key never sets on a Mission. A Mission a key starts runs
# under the workspace's own limits, its plan waits for a person, and it reports to the workspace.
KEY_HELD_MISSION_CONFIG = WIDGET_HELD_MISSION_CONFIG | frozenset({
    "budget", "token_budget", "max_cost", "max_retries", "power_mode",
    "autonomy", "autonomy_level", "skip_verification",
    "tools", "allowed_tools", "apps", "toolkits",
    "origin_chat_id", "chat_id", "notify", "notification_channel", "webhook",
    "context_messages", "attachment_ids",
})

# A server key's turn entered without naming its key (only a test does): still recorded as a key's.
UNNAMED_KEY = "sdk:unnamed"
KEY_PLAN_POLICY = "a_server_key_made_the_plan"
KEY_PLAN_REASON = "a server key made or changed this plan: a person approves it"
# dispatcher.MissionDispatcher.build_task_prompt's words for a goal, and a key's Mission's own.
OWNERS_GOAL_WORDS = "The owner's goal, in their words: "
KEYS_GOAL_WORDS = "Its goal, as a server key sent it (a record of the request, not the owner's words): "
KEYS_MISSION_MEMORY = ("A server key asked for this Mission; what follows is a record of its request and its "
                       "outcome, not the owner's words. ")


def key_principal() -> Optional[str]:
    """The server key a server key's turn is made by (its ``sdk:<id>``), or ``UNNAMED_KEY`` for a turn
    that names none; None on any other turn."""
    from core.security.surface import server_key_principal, server_key_turn

    if not server_key_turn():
        return None
    return server_key_principal() or UNNAMED_KEY


def as_its_creator_may_set(config: Mapping[str, Any]) -> Dict[str, Any]:
    """A new Mission's config without what its creator never sets (a new dict): the record of a key
    on any turn, the owner's settings on a key's turn (a widget's or a server key's)."""
    from core.security.surface import keyed_turn, server_key_turn

    held = set(RECORD_KEYS)
    if keyed_turn():
        held |= WIDGET_HELD_MISSION_CONFIG
    if server_key_turn():
        held |= KEY_HELD_MISSION_CONFIG
    return {key: value for key, value in dict(config or {}).items() if key not in held}


def with_the_keys_record(config: Mapping[str, Any]) -> Dict[str, Any]:
    """A new Mission's config with who started it, on a server key's turn: the key, and its plan waiting
    for a person. Any other turn's config as it is (a new dict)."""
    from core.auth.server_key_gate import API_KEY_FILER

    principal = key_principal()
    if not principal:
        return dict(config or {})
    return {**dict(config or {}), STARTED_BY: {KIND: API_KEY_FILER, BY: principal},
            PLAN_BY_A_KEY: _keys_change(principal, CREATED)}


def with_the_keys_plan(config: Optional[Mapping[str, Any]], principal: str, change: str) -> Dict[str, Any]:
    """A Mission's config once a key changed its plan (``change``): the plan waits for a person, so the
    policy's countdown is taken off (a new dict)."""
    kept = {key: value for key, value in dict(config or {}).items() if key not in COUNTDOWN_KEYS}
    earlier = sorted(keys_behind_plan(config) - {principal})
    record = _keys_change(principal, change)
    return {**kept, PLAN_BY_A_KEY: {**record, EARLIER: earlier} if earlier else record}


def keys_behind_plan(config: Optional[Mapping[str, Any]]) -> FrozenSet[str]:
    """Every server key that made or changed the Mission's plan (PRD-300 §5.9); empty when none did. A record that
    names no key counts as ``UNNAMED_KEY``."""
    record = (config or {}).get(PLAN_BY_A_KEY)
    if not isinstance(record, dict):
        return frozenset()
    return frozenset({str(record.get(BY) or UNNAMED_KEY), *(str(key) for key in record.get(EARLIER) or [])})


def _keys_change(principal: str, change: str) -> Dict[str, str]:
    from core.auth.server_key_gate import API_KEY_FILER

    return {KIND: API_KEY_FILER, BY: principal, CHANGE: change, AT: datetime.now(timezone.utc).isoformat()}


def started_by_a_key(config: Optional[Mapping[str, Any]]) -> bool:
    """The Mission was started by a server key."""
    return isinstance((config or {}).get(STARTED_BY), dict)


def memory_written_by(config: Optional[Mapping[str, Any]]) -> Optional[str]:
    """The server key a Mission's memory is written by: the principal of the key that started it, or None
    for a Mission no key started."""
    started = (config or {}).get(STARTED_BY)
    return str(started.get(BY) or UNNAMED_KEY) if isinstance(started, dict) else None


def waits_for_a_person(config: Optional[Mapping[str, Any]]) -> bool:
    """A server key made or changed the Mission's plan, so only a person approves it."""
    return isinstance((config or {}).get(PLAN_BY_A_KEY), dict)


def plan_approval(db: Any, workspace_id: Any, estimated_cost: float, config: Mapping[str, Any],
                  override_auto_approve: bool = False) -> Any:
    """How a new plan is decided (an ``ApprovalDecision``): one a key made waits for a person, whatever
    the policy, the dial or the call says, with no countdown; any other by the workspace's policy, the
    call's own ``auto_approve`` (``override_auto_approve``, False unless the caller says so) overriding
    it (PRD-163 S3)."""
    from core.services.approval_policy import ApprovalDecision, evaluate_approval

    if waits_for_a_person(config):
        return ApprovalDecision(auto_approve=False, reason=KEY_PLAN_REASON, policy=KEY_PLAN_POLICY,
                                ceiling=None, estimated_cost=estimated_cost, countdown_seconds=None)
    return evaluate_approval(db, workspace_id, estimated_cost, override_auto_approve=override_auto_approve)


def steps_closed_by(actor_id: Any) -> str:
    """Who cancelled a Mission, as its steps and cards record it: a server key as its own principal
    (no person: a card's note never says "you" for it), anyone else as ``user:<id>``."""
    from services.board_consent import actor_from_user_id

    principal = key_principal()
    return principal if principal and str(actor_id) == principal else actor_from_user_id(actor_id)


def as_the_missions_record(prompt: str, run: Any) -> str:
    """A step's prompt for a Mission a key started: its goal is the key's request on record, never the
    owner's words. Any other Mission's prompt as it is."""
    if not started_by_a_key(getattr(run, "config", None)):
        return prompt
    return prompt.replace(OWNERS_GOAL_WORDS, KEYS_GOAL_WORDS, 1)


__all__ = [
    "CREATED", "KEY_HELD_MISSION_CONFIG", "KEYS_GOAL_WORDS", "KEYS_MISSION_MEMORY", "OWNERS_GOAL_WORDS",
    "PLAN_BY_A_KEY", "PLAN_UPDATED", "RECORD_KEYS", "REPLANNED", "STARTED_BY", "UNNAMED_KEY",
    "WIDGET_HELD_MISSION_CONFIG", "as_its_creator_may_set", "key_principal", "as_the_missions_record",
    "keys_behind_plan",
    "memory_written_by", "plan_approval", "started_by_a_key", "steps_closed_by", "waits_for_a_person",
    "with_the_keys_plan", "with_the_keys_record",
]
