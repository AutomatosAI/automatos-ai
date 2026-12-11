"""PRD-299 Wave 4 (socials): what a server key holding socials:write does with the workspace's Socials plans.

A plan makes draft posts from its content bank on its days and researches on its own timer, so what starts or
changes that timed work waits for a person on a key's call (W3); everything else runs on the call.

- ``platform_create_social_plan`` waits on every call (``WAITS_FOR_A_PERSON``): the new plan starts posting and
  researching on its timers, and its first save may install the research Playbook.
- ``platform_update_social_plan`` waits when the call names a field of when or what the plan makes
  (``TIMER_FIELDS``: cadence, make, research, the dates, the timezone, late_policy), and when the workspace never
  had research (its save would install the research Playbook and set its weekly timer: ``sets_up_research``); a
  change of its name, goal, audience, notes or never-say list runs on the call otherwise (``key_waits``,
  ``WAITS_WHEN_ITS_CALL_SAYS``).
- ``platform_set_social_plan_status`` waits to resume a plan (its timers start again) and to end one (for good);
  a pause runs on the call: it stops work.
- ``platform_run_social_plan_research`` waits on every call: it spends on the workspace's model with nobody
  asking, and may first put the research Playbook back.
- ``platform_delete_social_plan`` asks for confirmation in the registry, so it waits on every lane.

Before anybody is asked, the call is put to ``key_rule`` (``modules.tools.execution.key_pre_ask``), and the handler
holds the same rule again on the run after the yes (``held_to_the_keys_rule``):

- the plan the call names is one of the workspace's (else not found, nobody asked), and Socials is on;
- what a person chooses is refused by name (W2): ``approval_mode`` (how a plan's posts are approved), sent with
  any value or null, and the four research switches ``sources.knowledge``, ``deliverables``, ``website`` and
  ``github`` (what research may read). A key's ``sources`` keep the plan's stored switches, notes and never-say
  list under what it sends;
- a null for ``sources``, ``make``, ``research``, ``cadence`` or ``late_policy`` is refused by name
  (``NOT_NULL_FIELDS``): the save would put the stored settings back to their defaults, or could not save them;
- a new plan or a change is checked as its save will check it, so an invalid one is refused and nobody is asked;
- an ended plan does not change and is not researched; a status move the plan cannot make is refused in the
  plan store's own words.

What a key makes is the key's (W1): a plan it creates records the key's ``sdk:<key id>`` as its maker, and a
research run it starts is recorded as a key's run (``triggered_by`` api_key, the key in its metadata), started as
the workspace's own work (``as_the_workspaces_own``). The card a person decides on names the plan and says what
will happen (``card_targets``). Every other turn runs each handler as it is.
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Tuple

from starlette.concurrency import run_in_threadpool

from modules.tools.discovery.social_plan_refs import failed, opened, plan_named

logger = logging.getLogger(__name__)

Handler = Callable[[Any, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]
Judged = Tuple[Optional[Dict[str, Any]], Dict[str, Any]]

CREATE, UPDATE = "platform_create_social_plan", "platform_update_social_plan"
STATUS, DELETE = "platform_set_social_plan_status", "platform_delete_social_plan"
RESEARCH, MOVE_SLOT = "platform_run_social_plan_research", "platform_move_social_plan_slot"
PLAN_ID, SOURCES, APPROVAL_MODE = "plan_id", "sources", "approval_mode"
RESEARCH_SWITCHES = ("knowledge", "deliverables", "website", "github")
# What a change waits for a person for: when or what the plan makes on its timers.
TIMER_FIELDS = ("cadence", "make", "research", "starts_on", "ends_on", "timezone", "late_policy")
ENDED_STATUS, PAUSED_STATUS = "ended", "paused"  # modules/socials/plans.py ENDED, PAUSED
NOT_FIELDS = (PLAN_ID,)
# What a key may not send as null: the save would reset the stored settings to their defaults, or not save them.
NOT_NULL_FIELDS = ("sources", "make", "research", "cadence", "late_policy")

NO_APPROVAL_MODE = ("approval_mode is not something a server key sets: how a plan's posts are approved is a "
                    "person's choice in Studio. Nothing was saved.")
NO_SWITCH = ("sources.{switch} is not something a server key sets: what research may read is a person's choice in "
             "Studio. Nothing was saved.")
NO_NULL = ("{field} cannot be null: leave it out to keep what the plan has, or send what changes. Nothing was "
           "saved.")
ENDED = "An ended plan cannot change: it stays readable and makes nothing more. Nothing was saved."
NOT_RESEARCHED = "An ended plan is not researched. Nothing was started."
NOTHING_TO_CHANGE = "Nothing to change: send the plan's fields to change."
STATUS_UNKNOWN = "status must be paused, active or ended."
COULD_NOT_CHECK = "This call could not be checked, so nothing was saved or asked. Try again."
INVALID = "Invalid plan, nothing saved. {problems}"


def the_keys_mark() -> Optional[str]:
    """The key a server key's turn is made by (``sdk:<key id>``); None on every other turn."""
    from core.security.surface import server_key_principal, server_key_turn

    return server_key_principal() if server_key_turn() else None


def plan_fields(params: Mapping[str, Any]) -> Dict[str, Any]:
    """The plan's own fields a call sends: no plan id and nothing the server sets (keys starting with "_")."""
    return {key: value for key, value in params.items() if key not in NOT_FIELDS and not key.startswith("_")}


def invalid(exc: Any) -> str:
    """A ``PlanFields`` ValidationError, read as one line (no ctx: it may hold the raised error)."""
    problems = "; ".join(f"{'.'.join(str(part) for part in error['loc']) or 'plan'}: {error['msg']}"
                         for error in exc.errors(include_context=False, include_url=False))
    return INVALID.format(problems=problems)


def checked_body(db: Any, workspace_id: Any, fields: Mapping[str, Any]) -> Tuple[Any, Optional[str]]:
    """``(the fields as plain data, checked as the plan routes check a body, None)``, else ``(None, why)``: the
    routes' own model (``PlanFields``) and each row's AI toolkit (``checked_fields``)."""
    from pydantic import ValidationError

    from api import socials_plans as plans_api
    from modules.socials import service

    try:
        body = plans_api.PlanFields.model_validate(dict(fields))
        return plans_api.checked_fields(db, workspace_id, body), None
    except ValidationError as exc:
        return None, invalid(exc)
    except service.SocialsError as exc:
        return None, str(exc)


def _what_a_person_chooses(fields: Mapping[str, Any]) -> Optional[str]:
    """Why a key's create or update is refused by name (W2), or None."""
    if APPROVAL_MODE in fields:
        return NO_APPROVAL_MODE
    sources = fields.get(SOURCES)
    switch = next((name for name in RESEARCH_SWITCHES if isinstance(sources, Mapping) and name in sources), None)
    return NO_SWITCH.format(switch=switch) if switch else None


def _nulled(fields: Mapping[str, Any]) -> Optional[str]:
    """Why a key's create or update that sends null for a stored setting is refused (``NOT_NULL_FIELDS``), or
    None."""
    field = next((name for name in NOT_NULL_FIELDS if name in fields and fields[name] is None), None)
    return NO_NULL.format(field=field) if field else None


def _merged(stored: Any, sent: Any) -> Any:
    return {**(stored if isinstance(stored, Mapping) else {}), **sent} if isinstance(sent, Mapping) else sent


def save_problem(db: Any, workspace_id: Any, fields: Mapping[str, Any], plan: Any = None) -> Optional[str]:
    """Why the plan store would refuse to save ``fields`` (checked data) as a new plan, or as a change of
    ``plan``; None when it would save them. Nothing is staged."""
    from modules.socials import campaigns, plan_store, plans, service

    try:
        if plan is None:
            missing = [key for key in ("name", "starts_on", "ends_on", "timezone", "cadence")
                       if fields.get(key) in (None, "", [])]
            if missing:
                raise plans.InvalidPlan(f"a plan needs {', '.join(missing)}")
        merged = {**fields, **{key: _merged(getattr(plan, key, None), fields[key]) for key in ("make", "research")
                               if key in fields}}
        plans.validate_fields(merged, plan_store.templates_of(db, workspace_id))
        if plan is None or "starts_on" in fields or "ends_on" in fields:
            plans.validate_dates(fields.get("starts_on", getattr(plan, "starts_on", None)),
                                 fields.get("ends_on", getattr(plan, "ends_on", None)))
        if "name" in fields:
            campaigns.validate_name(fields["name"])
    except service.SocialsError as exc:
        return str(exc)
    return None


def _with_the_plans_sources(plan: Any, fields: Dict[str, Any]) -> Dict[str, Any]:
    """A key's change (a new dict) whose ``sources`` keep what the plan has under what the key sends."""
    from modules.socials import plans

    if not isinstance(fields.get(SOURCES), Mapping):
        return fields
    try:
        stored = plans.validate_sources(getattr(plan, SOURCES, None))
    except plans.InvalidPlan:
        stored = plans.validate_sources(None)
    return {**fields, SOURCES: {**stored, **fields[SOURCES]}}


def _create(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Judged:
    fields = plan_fields(params)
    said = _what_a_person_chooses(fields) or _nulled(fields)
    if said:
        return failed(said), params
    checked, problem = checked_body(db, workspace_id, fields)
    problem = problem or save_problem(db, workspace_id, checked)
    return (failed(problem) if problem else None), params


def _update(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Judged:
    plan, problem = plan_named(db, workspace_id, params.get(PLAN_ID))
    if problem:
        return failed(problem), params
    fields = plan_fields(params)
    said = _what_a_person_chooses(fields) or _nulled(fields) or (ENDED if plan.status == ENDED_STATUS else None)
    said = said or (None if fields else NOTHING_TO_CHANGE)
    if said:
        return failed(said), params
    fields = _with_the_plans_sources(plan, fields)
    checked, problem = checked_body(db, workspace_id, fields)
    problem = problem or save_problem(db, workspace_id, checked, plan)
    return (failed(problem) if problem else None), {**params, **fields}


def _status(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Judged:
    from modules.socials import plan_store

    plan, problem = plan_named(db, workspace_id, params.get(PLAN_ID))
    status = params.get("status")
    if problem or status not in plan_store.STATUS_FROM:
        return failed(problem or STATUS_UNKNOWN), params
    if plan.status not in plan_store.STATUS_FROM[status]:
        return failed(f"a {plan.status} plan cannot become {status}"), params
    return None, params


def _plan_only(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Judged:
    plan, problem = plan_named(db, workspace_id, params.get(PLAN_ID))
    return (failed(problem) if problem else None), params


def _research(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Judged:
    plan, problem = plan_named(db, workspace_id, params.get(PLAN_ID))
    if problem or plan.status == ENDED_STATUS:
        return failed(problem or NOT_RESEARCHED), params
    return None, params


JUDGES: Mapping[str, Callable[[Any, Any, Dict[str, Any]], Judged]] = {
    CREATE: _create, UPDATE: _update, STATUS: _status, DELETE: _plan_only, RESEARCH: _research,
    MOVE_SLOT: _plan_only,
}


def judged(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Judged:
    """(the refusal or None, the call the handler is given) for a key's call of ``action``: Socials on, then the
    action's own rule (the module)."""
    _, refusal = opened(db, workspace_id)
    if refusal is not None:
        return refusal, params
    judge = JUDGES.get(action)
    return judge(db, workspace_id, params) if judge is not None else (None, params)


async def key_rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The rule for a key's call of ``action``, before anybody is asked: None when it may be asked about, or the
    refusal that is the call's answer. Fails closed: an error is logged and the call is refused."""
    try:
        return (await run_in_threadpool(judged, db, workspace_id, action, dict(params or {})))[0]
    except Exception:  # noqa: BLE001 — logged; a call that cannot be checked is refused
        logger.exception("[prd299-social-plans] could not check a key's %s", action)
        return failed(COULD_NOT_CHECK)


def sets_up_research(db: Any, workspace_id: Any) -> bool:
    """Whether a plan's save in this workspace sets research up (``socials_research_setup.after_plan_save``: a
    workspace that never had research gets the research Playbook and its weekly timer)."""
    from services.socials_research_setup import research_installed_at

    workspace, _ = opened(db, workspace_id)
    return workspace is not None and research_installed_at(workspace.settings) is None


def key_waits(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> bool:
    """Whether a key's call waits for a person (``key_waits.this_call_waits`` asks only on a key's turn): a change
    that names a field of when or what the plan makes, or whose save sets research up; a resume or an end. A call
    that cannot be judged waits."""
    if action == UPDATE:
        return any(field in params for field in TIMER_FIELDS) or sets_up_research(db, workspace_id)
    if action == STATUS:
        return params.get("status") != PAUSED_STATUS
    return True


def held_to_the_keys_rule(action: str) -> Callable[[Handler], Handler]:
    """Wrap ``action``'s handler: on a server key's turn the call meets the key's rule again (the world may have
    changed since the yes) and the handler is given the call the rule judged, with nothing the server sets taken
    from it; every other turn is the handler's."""
    def decorate(handler: Handler) -> Handler:
        @functools.wraps(handler)
        async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
            if the_keys_mark() is None:
                return await handler(db, workspace_id, params)
            sent = {key: value for key, value in (params or {}).items() if not str(key).startswith("_")}
            try:
                refusal, call = await run_in_threadpool(judged, db, workspace_id, action, sent)
            except Exception:  # noqa: BLE001 — logged; a call that cannot be checked is refused
                logger.exception("[prd299-social-plans] could not check a key's %s", action)
                return failed(COULD_NOT_CHECK)
            return refusal if refusal is not None else await handler(db, workspace_id, call)
        return wrapped
    return decorate


def card_targets(db: Any, workspace_id: Any, action: Optional[str], params: Any) -> Tuple[List[Any], List[Any]]:
    """``(found, missing)`` the card of a plan action's call names (``social_plan_cards``); ([], []) for every other
    action."""
    from modules.tools.discovery.social_plan_cards import plan_card_targets

    return plan_card_targets(db, workspace_id, action, params)


__all__ = ["APPROVAL_MODE", "COULD_NOT_CHECK", "CREATE", "DELETE", "ENDED", "MOVE_SLOT", "NOTHING_TO_CHANGE",
           "NOT_NULL_FIELDS", "NOT_RESEARCHED", "NO_APPROVAL_MODE", "NO_NULL", "NO_SWITCH", "RESEARCH",
           "RESEARCH_SWITCHES", "STATUS", "STATUS_UNKNOWN", "TIMER_FIELDS", "UPDATE", "card_targets", "checked_body",
           "held_to_the_keys_rule", "invalid", "judged", "key_rule", "key_waits", "plan_fields", "save_problem",
           "sets_up_research", "the_keys_mark"]
