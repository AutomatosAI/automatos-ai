"""PRD-299 wave 4: a server key makes a Mission from a plan it already has (``platform_import_mission_plan``).

The call does not wait: the Mission it makes lands in ``awaiting_approval`` and runs nothing until a person
approves its plan, and a plan a key made is approved only by a person (``services.mission_key_record``:
``plan_by_a_key`` keeps the approval policy, the dial and the countdown from approving it).

On a server key's turn (``missions:write``), ``a_keys_plan_import`` wraps the handler:

- **Before it runs.** What a key never sets on a Mission is refused by name, as for ``platform_create_mission``
  (``mission_key_writes.WHY_HELD``, ``HELD``): the owner's settings in ``config``; a step's ``required_tools``
  (``TOOLS``); the plan's ``token_estimate`` and ``max_concurrent`` (``LIMITS``). Any other key of the plan or of
  a step is refused by name. A call past its bounds is refused (the goal, the config as JSON, at most
  ``mission_key_writes.MAX_STEPS`` steps, each field's length). A second waiting Mission with much the same goal
  as one this key started is refused (``mission_create_checks``). The goal and each step's title and description
  keep no claim that the owner said them (``said_instructions``).
- **When it ran** (``as_the_keys_import``, called by the handler before its commit): the Mission is the key's
  request on record. Its ``created_by`` is the key's principal (``handlers_missions._actor``), its config says a
  key started it and made its plan (``with_the_keys_record``), and every event the call wrote is the key's
  (``actor_type`` ``api_key``).
- **A failure** answers a fixed sentence (``FAILED``), never what failed.

Every other turn runs the handler as it is.
"""
from __future__ import annotations

import functools
import json
import logging
from typing import Any, Awaitable, Callable, Dict, Mapping, Optional

from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from modules.tools.discovery.mission_key_writes import (
    EDIT_FIELD_CHARS, HELD, LIMITS, MAX_CONFIG_CHARS, MAX_GOAL_CHARS, MAX_STEPS, TOOLS, WHY_HELD,
)

logger = logging.getLogger(__name__)

Handler = Callable[[Session, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

PLAN_KEYS = frozenset({"tasks", "dependencies"})
PLAN_HELD = {"token_estimate": LIMITS, "max_concurrent": LIMITS}
STEP_HELD = {"required_tools": TOOLS}
# Each step key a key may send, and the most characters of its text (a list: of each entry).
STEP_CHARS: Dict[str, int] = {**EDIT_FIELD_CHARS, "temp_id": 60, "task_type": 40, "parallel_group": 60,
                              "definition_of_done": 2_000, "verification_criteria": 500, "dependencies": 60}
STEP_LISTS = frozenset({"verification_criteria", "dependencies"})
STEP_OTHERS = frozenset({"sequence_number", "complexity"})
COMPLEXITIES = ("simple", "moderate", "complex")
MAX_LIST_ENTRIES = 20
MAX_EDGES = 200
EDGE_CHARS = 60
EDGE_KEYS = frozenset({"from", "to"})
NOT_A_PLAN_KEY = ("{field} is not something a server key sends in a plan: a plan holds tasks and dependencies. "
                  "Nothing was made.")
NOT_A_STEP_KEY = ("{field} is not something a server key sends in a plan's step: a step holds temp_id, title, "
                  "description, agent_role, sequence_number, task_type, verification_criteria, dependencies, "
                  "complexity, parallel_group and definition_of_done. Nothing was made.")
NOT_A_PLAN = "plan is an object holding tasks (1 to {most} steps, each an object with a title). Nothing was made."
BAD_FIELD = "{field} of a plan's step is not what a server key may send ({rule}). Nothing was made."
BAD_EDGE = ("Each entry of the plan's dependencies is an object with from and to, each a step's temp_id of at "
            "most {chars} characters. Nothing was made.")
TOO_MANY_EDGES = "The plan's dependencies have more entries than a server key may send ({most}). Nothing was made."
FAILED = "The Mission could not be made from this plan just now. Try again later."
# What the handler answers when it caught an unexpected error (its text follows), and the key is told FAILED.
HANDLER_FAILED = "Failed to import mission plan: "
MAX_NAMED_CHARS = 60


def _too_long(field: str, value: Any, limit: int) -> Optional[str]:
    from modules.tools.discovery.mission_key_writes import TOO_LONG

    return TOO_LONG.format(field=field, limit=limit) if isinstance(value, str) and len(value) > limit else None


def _named(field: Any) -> str:
    return str(field)[:MAX_NAMED_CHARS]


def _config_refused(config: Any) -> Optional[str]:
    """An owner's setting in ``config``, by name; or a config past ``MAX_CONFIG_CHARS`` as JSON."""
    if config is None:
        return None
    if not isinstance(config, Mapping):
        return HELD.format(field="config", why="a server key's config is an object of the Mission's own settings")
    field = next((name for name in WHY_HELD if config.get(name) not in (None, "", [], {})), None)
    if field:
        return HELD.format(field=field, why=WHY_HELD[field])
    from modules.tools.discovery.mission_key_writes import TOO_LONG

    try:
        size = len(json.dumps(config, default=str))
    except (TypeError, ValueError, RecursionError):
        size = MAX_CONFIG_CHARS + 1
    return TOO_LONG.format(field="config", limit=MAX_CONFIG_CHARS) if size > MAX_CONFIG_CHARS else None


def _field_refused(field: str, value: Any) -> Optional[str]:
    """Why one step field is refused: past its length, a list past its bound, a number or word out of range."""
    if field == "sequence_number":
        ok = isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= MAX_STEPS
        return None if ok else BAD_FIELD.format(field=field, rule=f"a whole number from 1 to {MAX_STEPS}")
    if field == "complexity":
        return None if value in COMPLEXITIES else BAD_FIELD.format(field=field, rule=", ".join(COMPLEXITIES))
    limit = STEP_CHARS[field]
    if field in STEP_LISTS:
        entries = value if isinstance(value, list) else None
        if entries is None or len(entries) > MAX_LIST_ENTRIES or not all(isinstance(e, str) for e in entries):
            return BAD_FIELD.format(field=field, rule=f"a list of at most {MAX_LIST_ENTRIES} texts")
        return next((said for said in (_too_long(field, e, limit) for e in entries) if said), None)
    if value is not None and not isinstance(value, str):
        return BAD_FIELD.format(field=field, rule="a text")
    return _too_long(field, value, limit)


def _step_refused(step: Any) -> Optional[str]:
    """Why one step is refused: not an object, no title, a held key or another key by name, a field out of
    bounds."""
    if not isinstance(step, Mapping) or not str(step.get("title") or "").strip():
        return NOT_A_PLAN.format(most=MAX_STEPS)
    for field, value in step.items():
        if field in STEP_HELD:
            return HELD.format(field=field, why=STEP_HELD[field])
        if field not in STEP_CHARS and field not in STEP_OTHERS:
            return NOT_A_STEP_KEY.format(field=_named(field))
        said = _field_refused(field, value)
        if said:
            return said
    return None


def _edges_refused(edges: Any) -> Optional[str]:
    if edges is None:
        return None
    if not isinstance(edges, list):
        return BAD_EDGE.format(chars=EDGE_CHARS)
    if len(edges) > MAX_EDGES:
        return TOO_MANY_EDGES.format(most=MAX_EDGES)
    return None if all(_an_edge(edge) for edge in edges) else BAD_EDGE.format(chars=EDGE_CHARS)


def _an_edge(edge: Any) -> bool:
    """An object holding ``from`` and ``to`` alone, each a step's temp_id within ``EDGE_CHARS``."""
    if not isinstance(edge, Mapping) or set(edge) != EDGE_KEYS:
        return False
    return all(isinstance(edge[end], str) and 0 < len(edge[end]) <= EDGE_CHARS for end in EDGE_KEYS)


def _plan_refused(plan: Any) -> Optional[str]:
    """Why a key's plan is refused (see the module), or None."""
    if not isinstance(plan, Mapping):
        return NOT_A_PLAN.format(most=MAX_STEPS)
    for field in plan:
        if field in PLAN_HELD:
            return HELD.format(field=field, why=PLAN_HELD[field])
        if field not in PLAN_KEYS:
            return NOT_A_PLAN_KEY.format(field=_named(field))
    steps = plan.get("tasks")
    if not isinstance(steps, list) or not steps:
        return NOT_A_PLAN.format(most=MAX_STEPS)
    if len(steps) > MAX_STEPS:
        from modules.tools.discovery.mission_key_writes import TOO_MANY

        return TOO_MANY.format(field="plan.tasks", limit=MAX_STEPS)
    said = next((said for said in (_step_refused(step) for step in steps) if said), None)
    return said or _edges_refused(plan.get("dependencies"))


def refused(db: Session, workspace_id: Any, params: Mapping[str, Any]) -> Optional[str]:
    """Why a key's import is refused before anything runs, or None: the goal's bound, the config, the plan,
    then a copy of a Mission this key started that still waits."""
    from modules.tools.discovery.mission_create_checks import refusal_for_mission

    said = (_too_long("goal", params.get("goal"), MAX_GOAL_CHARS) or _config_refused(params.get("config"))
            or _plan_refused(params.get("plan")))
    return said or refusal_for_mission(db, workspace_id, {"goal": params.get("goal")}, [], clicked=True)


def as_the_keys_call(params: Mapping[str, Any]) -> Dict[str, Any]:
    """The key's call as it is written down (a new dict): no claim in the goal or a step's title or description
    that the owner said it."""
    from modules.tools.discovery.said_instructions import without_unsaid_attributions

    def plain(value: Any) -> Any:
        return without_unsaid_attributions(value, ()) if isinstance(value, str) else value

    plan = dict(params.get("plan") or {})
    steps = [{**step, **{f: plain(step[f]) for f in ("title", "description") if f in step}}
             for step in plan.get("tasks") or []]
    return {**params, "goal": plain(params.get("goal")), "plan": {**plan, "tasks": steps}}


def as_the_keys_import(db: Session, run: Any, principal: str) -> None:
    """The Mission a key's import made, recorded as the key's before it is committed: its config says a key
    started it and made its plan, and every event the call wrote as a person's is the key's."""
    from modules.tools.discovery.mission_key_writes import _events_as_the_keys
    from services.mission_key_record import with_the_keys_record

    run.config = with_the_keys_record(run.config)
    _events_as_the_keys(db, run.id, principal)


def a_keys_plan_import(handler: Handler) -> Handler:
    """Wrap the import's handler: on a server key's turn its call meets the rule first and is written down as
    the key's, and a failure is a fixed sentence; any other turn runs it as it is."""
    @functools.wraps(handler)
    async def wrapped(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        from services.mission_key_record import key_principal

        if key_principal() is None:
            return await handler(db, workspace_id, params)
        said = await run_in_threadpool(refused, db, workspace_id, dict(params or {}))
        if said:
            return {"success": False, "error": said}
        out = await handler(db, workspace_id, as_the_keys_call(params or {}))
        error = out.get("error") if isinstance(out, dict) else None
        if isinstance(error, str) and error.startswith(HANDLER_FAILED):
            logger.error("[Missions] a server key's plan import failed: %s", error)
            return {**out, "error": FAILED}
        return out
    return wrapped


__all__ = ["FAILED", "HANDLER_FAILED", "NOT_A_PLAN", "NOT_A_PLAN_KEY", "NOT_A_STEP_KEY", "a_keys_plan_import", "as_the_keys_call",
           "as_the_keys_import", "refused"]
