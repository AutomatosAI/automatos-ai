"""PRD-299 wave 2: what a server key may set on a Playbook, field by field, and the bounds on what it sends.

A key holding playbooks:write makes and changes the workspace's Playbooks (W1): a Playbook's name,
description, tags and inputs; its steps, each step's prompt, its agent, its error handling, its output key and
where it runs in the order; and a review gate on a step that has none, or the owner's check on every run
(``wait_for_me: true``), since a key may always ask for more checking.

What is the owner's (W2), refused with a sentence that names the field, the same every time:

- ``execution_config`` on platform_update_playbook: how every run behaves (mode, retries, time limits, the
  quality bar) and the owner's check itself are the owner's settings;
- ``schedule_config`` on platform_update_playbook: a timer is platform_schedule_playbook's, which waits for a
  person's yes, so an update cannot set one around that wait;
- ``wait_for_me: false`` on any Playbook tool: it turns the owner's check off;
- ``review_gate: null`` on platform_update_playbook_step, and any change, move or delete of a step that is a
  review: a key adds a gate, it never weakens or removes one;
- a step that runs a command on a computer (``pre_exec``) or whose agent is a session agent: a key does not
  change one, and puts no session agent on a step (that would run a session on a person's computer);
- Auto, or any platform agent, on a step: a key puts only the workspace's own agents on its steps.

A step's tools and apps, a script, a webhook, a cost ceiling and the admin's fields are none of these tools'
parameters: the executor refuses a parameter an action does not declare (F182) before any handler runs.

The handlers bound none of what they store, so a key's call has bounds of its own (named below). A timer a key
sets fires at most once every ``KEY_TIMER_MIN_INTERVAL_MINUTES``, counted on the trigger the scheduler itself
fires on, so the bound and the timer read a cron the same way; a cron that trigger cannot read sets no timer.
A step is named by a whole number: the rules and the handler then read the same step.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Optional

KEY_MOST_STEPS = 30
KEY_PROMPT_CHARS = 20_000
KEY_NAME_CHARS = 255  # workflow_recipes.name is a VARCHAR(255)
KEY_DESCRIPTION_CHARS = 5_000
KEY_MOST_TAGS = 20
KEY_TAG_CHARS = 50
KEY_INPUTS_CHARS = 20_000
KEY_OUTPUT_KEY_CHARS = 100
KEY_TIMER_MIN_INTERVAL_MINUTES = 60
TIMER_FIRES_CHECKED = 64  # the fires a timer's shortest gap is read over, as a room's schedule is
TIMER_READ_IN = "UTC"  # the zone the gaps are counted in; the timer's own zone is the handler's to check
SAID_CHARS = 80  # how much of a value a key sent is said back

WAIT_FOR_ME = "wait_for_me"
REVIEW_GATE = "review_gate"
PRE_EXEC = "pre_exec"

NOT_A_KEYS = "A key does not set {field}: {why} Nothing changed."
WHY_NOT = {
    "execution_config": ("how every run of the Playbook behaves (its mode, retries, time limits, quality bar and "
                         "the owner's check) is the owner's setting."),
    "schedule_config": "a Playbook's timer is set with platform_schedule_playbook, which waits for a person's yes.",
    WAIT_FOR_ME: "a key may ask for the owner's check (true); it never turns the check off.",
    REVIEW_GATE: "a key may give a step that has none a review gate; it never changes or removes one.",
}
TOO_LONG = "{field} is longer than a key may send ({limit:,} characters). Nothing changed."
TAGS_REFUSED = "tags are at most {most} words of at most {chars} characters each. Nothing changed."
TOO_MANY_STEPS = "A Playbook a key builds has at most {most} steps, and this one has {count}. No step was added."
GATE_STEP = ("Step {index} is a review: what it checks, who does it and where it runs are the owner's, so a key "
             "does not change, move or delete it. Nothing changed.")
HOST_STEP = "Step {index} runs a command or a session on a computer, so a key does not change it. Nothing changed."
AGENT_REFUSED = ("agent {agent} is {what}: a key puts only the workspace's own agents on a step, never Auto or "
                 "another platform agent and never a session agent. Nothing changed.")
A_PLATFORM_AGENT = "a platform agent"
A_SESSION_AGENT = "a session agent, which runs on a person's computer"
TIMER_TOO_OFTEN = ("A timer a key sets runs at most once every {minutes} minutes, and '{cron}' runs more often. "
                   "Nothing changed.")
TIMER_UNREADABLE = ("'{cron}' is not a cron the scheduler can read (five fields: minute hour day month weekday), "
                    "so no timer was set. Nothing changed.")
STEP_NOT_A_NUMBER = ("step_index must be a whole number: the step's place in the Playbook, counted from 0. "
                     "Nothing changed.")
_BOUNDED_TEXT = (("name", KEY_NAME_CHARS), ("description", KEY_DESCRIPTION_CHARS),
                 ("prompt_template", KEY_PROMPT_CHARS), ("output_key", KEY_OUTPUT_KEY_CHARS))


def owners_field(params: Dict[str, Any], fields: Iterable[str]) -> Optional[str]:
    """The sentence refusing the first of ``fields`` the call sets that is the owner's, or None."""
    for field in fields:
        if field not in params:
            continue
        value = params[field]
        if _the_owners(field, value):
            return NOT_A_KEYS.format(field=field, why=WHY_NOT[field])
    return None


def _the_owners(field: str, value: Any) -> bool:
    """Whether this value of ``field`` is the owner's to set: wait_for_me only when off, a review gate only when
    removed, the run and timer settings whenever they are given at all."""
    if field == WAIT_FOR_ME:
        return value is False
    if field == REVIEW_GATE:
        return value is None
    return value is not None


def bounds_problem(params: Dict[str, Any]) -> Optional[str]:
    """Why a key's call sends more than a key may (see the module), or None."""
    for field, limit in _BOUNDED_TEXT:
        value = params.get(field)
        if isinstance(value, str) and len(value) > limit:
            return TOO_LONG.format(field=field, limit=limit)
    tags = params.get("tags")
    if tags is not None and not _tags_fit(tags):
        return TAGS_REFUSED.format(most=KEY_MOST_TAGS, chars=KEY_TAG_CHARS)
    inputs = params.get("inputs")
    if inputs is not None and len(json.dumps(inputs, default=str)) > KEY_INPUTS_CHARS:
        return TOO_LONG.format(field="inputs", limit=KEY_INPUTS_CHARS)
    return None


def _tags_fit(tags: Any) -> bool:
    return (isinstance(tags, list) and len(tags) <= KEY_MOST_TAGS
            and all(isinstance(tag, str) and len(tag) <= KEY_TAG_CHARS for tag in tags))


def edited_prompt_problem(current: str, params: Dict[str, Any]) -> Optional[str]:
    """Why a find/replace would leave a step's prompt longer than a key may make it, or None."""
    find, replace = params.get("find"), params.get("replace")
    if not isinstance(find, str) or not isinstance(replace, str) or find not in current:
        return None
    if len(current) - len(find) + len(replace) > KEY_PROMPT_CHARS:
        return TOO_LONG.format(field="prompt_template", limit=KEY_PROMPT_CHARS)
    return None


def too_many_steps(steps: List[Any]) -> Optional[str]:
    """Why one more step would pass the bound on a key's Playbook, or None."""
    if len(steps) >= KEY_MOST_STEPS:
        return TOO_MANY_STEPS.format(most=KEY_MOST_STEPS, count=len(steps))
    return None


def agent_problem(db: Any, workspace_id: Any, said: Any) -> Optional[str]:
    """Why the agent a key's call names may not do a step: a platform agent (Auto among them) or a session
    agent. None for any other, and for an agent the workspace does not have (the handler says so)."""
    from core.cli_runtime import RUNTIME_CLI, runtime_kind_of
    from core.models import Agent
    from modules.tools.discovery.agent_refs import agent_id_said

    agent_id = agent_id_said(said) if said not in (None, "") else None
    agent = (db.query(Agent).filter(Agent.id == agent_id, Agent.workspace_id == workspace_id).first()
             if agent_id is not None else None)
    if agent is None:
        return None
    if getattr(agent, "is_system_agent", False):
        return AGENT_REFUSED.format(agent=agent_id, what=A_PLATFORM_AGENT)
    if runtime_kind_of(getattr(agent, "configuration", None) or {}) == RUNTIME_CLI:
        return AGENT_REFUSED.format(agent=agent_id, what=A_SESSION_AGENT)
    return None


def step_index_problem(index: Any) -> Optional[str]:
    """Why a key's call names its step in a way the rules do not read (true, 1.0, "1"): the handler would
    read it its own way, so it is refused. None for a whole number, and for none (the handler asks for it)."""
    return None if index is None or type(index) is int else STEP_NOT_A_NUMBER


def kept_step_problem(db: Any, step: Any, index: int) -> Optional[str]:
    """Why a key may not change the stored ``step``: it is a review, or it runs on a computer. None otherwise."""
    if not isinstance(step, dict):
        return None
    if step.get(REVIEW_GATE):
        return GATE_STEP.format(index=index)
    if step.get(PRE_EXEC) or _a_session_agents(db, step.get("agent_id")):
        return HOST_STEP.format(index=index)
    return None


def _a_session_agents(db: Any, agent_id: Any) -> bool:
    from services.cli_ticket_lane import is_cli_agent

    return agent_id not in (None, "") and is_cli_agent(db, agent_id)


def timer_too_often(cron_expression: Any, now: Optional[datetime] = None) -> Optional[str]:
    """Why a key's timer is refused: it would fire twice within ``KEY_TIMER_MIN_INTERVAL_MINUTES`` (the shortest
    gap between its next ``TIMER_FIRES_CHECKED`` fires), or the scheduler cannot read its cron. The fires are
    the scheduler's own trigger's (``services.playbook_scheduler.cron_trigger``, which the handler registers),
    never a second reader's. None for a timer within the bound, and for a call that gives no cron (switching
    a timer off or on sets no new time)."""
    from services.playbook_scheduler import cron_trigger

    if cron_expression in (None, ""):
        return None
    said = str(cron_expression)[:SAID_CHARS]
    if not isinstance(cron_expression, str):
        return TIMER_UNREADABLE.format(cron=said)
    try:
        trigger = cron_trigger(cron_expression, TIMER_READ_IN)
    except ValueError:
        return TIMER_UNREADABLE.format(cron=said)
    least = timedelta(minutes=KEY_TIMER_MIN_INTERVAL_MINUTES)
    fire = trigger.get_next_fire_time(None, now or datetime.now(timezone.utc))
    for _ in range(TIMER_FIRES_CHECKED):
        following = trigger.get_next_fire_time(fire, fire) if fire is not None else None
        if following is None:  # it fires no more: nothing left to bound
            return None
        if following - fire < least:
            return TIMER_TOO_OFTEN.format(minutes=KEY_TIMER_MIN_INTERVAL_MINUTES, cron=said)
        fire = following
    return None


__all__ = ["KEY_MOST_STEPS", "KEY_PROMPT_CHARS", "KEY_TIMER_MIN_INTERVAL_MINUTES", "NOT_A_KEYS", "STEP_NOT_A_NUMBER",
           "TIMER_TOO_OFTEN", "TIMER_UNREADABLE", "WHY_NOT", "agent_problem", "bounds_problem",
           "edited_prompt_problem", "kept_step_problem", "owners_field", "step_index_problem", "timer_too_often",
           "too_many_steps"]
