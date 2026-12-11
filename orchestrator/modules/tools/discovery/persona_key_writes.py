"""PRD-299 wave 4 (agents): what the persona actions take, and what a server key holding ``agents:write`` may do.

On every turn:

- **The bounds.** A persona's ``name`` is 1 to 255 characters, ``description`` at most 2,000, ``system_prompt``
  at most 20,000 (the Playbook step prompt's bound), ``voice_description`` at most 500, ``category`` at most 100,
  and ``suggested_temperature`` a number from 0 to 2. A field the action does not take is refused by name
  (``fields_problem``). The listing's ``category`` is at most 100 characters, its ``scope`` one of three, its
  ``limit`` 1 to 200 and its ``offset`` 0 to 10,000 (``list_problem``).
- **A persona is named by its id** (a UUID): one that does not parse is refused before anything is read.
  A change or a delete names a persona of the workspace's own; a platform persona, another workspace's and
  one that is not there each answer ``NOT_A_WORKSPACE_PERSONA`` (``target_problem``).

On a server key's turn (``a_keys_persona_write``), besides:

- a field sent as null is not sent (``agent_key_writes.as_sent``);
- a persona that an agent no key changes speaks with (its row's ``persona_id``: Auto, an agent only a role sees,
  a row another owner holds, as ``server_key_agents.is_protected_agent`` says) is not the key's to change or
  delete: changing it changes that agent's words (``server_key_agents.PROTECTED_REFUSAL``);
- ``platform_delete_persona`` asks for confirmation, so a key's call waits for a person. Before anybody is
  asked it is put to ``key_rule`` (``modules.tools.execution.key_pre_ask``), the same rules the handler holds
  again on the run after the yes.

The delete's card (``delete_card``, on every turn) names the persona by its stored name and says how many of
the workspace's agents use it and lose it; a call that names no persona of the workspace's own is answered in
``NOT_A_WORKSPACE_PERSONA`` and nobody is asked. A persona row has no maker column: the tool log's row names
the key that made or changed it.
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Awaitable, Callable, Dict, FrozenSet, List, Mapping, Optional, Tuple
from uuid import UUID

from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)

Handler = Callable[[Any, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]
Targets = Tuple[List[Any], List[Any]]

LIST, GET = "platform_list_personas", "platform_get_persona"
CREATE, UPDATE, DELETE = "platform_create_persona", "platform_update_persona", "platform_delete_persona"
PERSONA_ID = "persona_id"
TEXT_BOUNDS: Mapping[str, int] = {"name": 255, "description": 2000, "system_prompt": 20000,
                                  "voice_description": 500, "category": 100}
TEMPERATURE = "suggested_temperature"
TEMPERATURE_MIN, TEMPERATURE_MAX = 0.0, 2.0
PERSONA_FIELDS: FrozenSet[str] = frozenset({*TEXT_BOUNDS, TEMPERATURE})
TAKES: Mapping[str, FrozenSet[str]] = {
    CREATE: PERSONA_FIELDS,
    UPDATE: PERSONA_FIELDS | {PERSONA_ID},
    DELETE: frozenset({PERSONA_ID}),
}
SCOPES = ("all", "global", "workspace")
CATEGORY_CHARS = 100
LIMIT_MIN, LIMIT_MAX, LIMIT_DEFAULT = 1, 200, 100
OFFSET_MAX = 10000

NOT_AN_ID = ("persona_id must be a persona's id (a UUID): platform_list_personas gives each persona's id. "
             "Nothing was read or changed.")
PERSONA_NOT_FOUND = "No persona with that id here: platform_list_personas lists the personas this workspace can use."
NOT_A_WORKSPACE_PERSONA = ("No persona of this workspace's own has that id. A platform persona cannot be changed or "
                           "deleted: platform_list_personas with scope 'workspace' lists the workspace's own.")
NOT_A_FIELD = ("A persona has no field '{field}': it takes name, description, system_prompt, voice_description, "
               "category and suggested_temperature. Nothing was changed.")
NOT_TEXT = "{field} must be text. Nothing was changed."
TOO_LONG = "{field} is at most {most} characters, and this one is {length}. Nothing was changed."
NAME_REQUIRED = "name is required: a persona needs a name of 1 to 255 characters. Nothing was made."
BAD_TEMPERATURE = "suggested_temperature must be a number from 0 to 2. Nothing was changed."
BAD_SCOPE = "scope is one of 'all', 'global' or 'workspace'."
BAD_CATEGORY = "category is text of at most 100 characters."
BAD_LIMIT = "limit is a whole number from 1 to 200."
BAD_OFFSET = "offset is a whole number from 0 to 10,000."
COULD_NOT_CHECK = "This call could not be checked, so nothing was asked or changed. Try again."
PERSONA, AGENTS = "persona", "agents"
NO_AGENT = "no agent uses it"
ONE_AGENT = "1 agent uses it and goes back to no persona"
AGENTS_LOSE_IT = "{count} agents use it and go back to no persona"
SHOWN = 80  # characters of a persona's name on a card (subject_targets.NAME_CHARS)


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def _server_key_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


def persona_uuid(value: Any) -> Optional[UUID]:
    """The persona id ``value`` spells (a UUID, or its text); None for anything else."""
    if isinstance(value, UUID):
        return value
    if not isinstance(value, str):
        return None
    try:
        return UUID(value.strip())
    except ValueError:
        return None


def _whole(value: Any, low: int, high: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and low <= value <= high


def list_problem(params: Mapping[str, Any]) -> Optional[str]:
    """Why the listing's call is refused (its bounds); None when it may run."""
    category, scope = params.get("category"), params.get("scope")
    if category is not None and (not isinstance(category, str) or len(category) > CATEGORY_CHARS):
        return BAD_CATEGORY
    if scope is not None and scope not in SCOPES:
        return BAD_SCOPE
    if params.get("limit") is not None and not _whole(params["limit"], LIMIT_MIN, LIMIT_MAX):
        return BAD_LIMIT
    if params.get("offset") is not None and not _whole(params["offset"], 0, OFFSET_MAX):
        return BAD_OFFSET
    return None


def _value_problem(field: str, value: Any) -> Optional[str]:
    """Why one persona field's value is refused; None when it is within its bounds."""
    if field == TEMPERATURE:
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        return None if number and TEMPERATURE_MIN <= value <= TEMPERATURE_MAX else BAD_TEMPERATURE
    if not isinstance(value, str):
        return NOT_TEXT.format(field=field)
    most = TEXT_BOUNDS[field]
    if len(value) > most:
        return TOO_LONG.format(field=field, most=most, length=len(value))
    return NAME_REQUIRED if field == "name" and not value.strip() else None


def fields_problem(action: str, params: Mapping[str, Any]) -> Optional[str]:
    """Why a create, change or delete is refused for what it sends (a field it does not take, a value past its
    bound, a make with no name); None when every field it sends is within bounds. A null is not a value."""
    from modules.tools.execution.server_params import SERVER_PARAMS

    takes = TAKES.get(action, frozenset())
    for field in sorted(params):
        if field in SERVER_PARAMS or params[field] is None:
            continue
        if field not in takes:
            return NOT_A_FIELD.format(field=field)
        problem = None if field == PERSONA_ID else _value_problem(field, params[field])
        if problem:
            return problem
    if action == CREATE and params.get("name") is None:
        return NAME_REQUIRED
    return None


def target_problem(db: Any, workspace_id: Any, params: Mapping[str, Any]) -> Tuple[Optional[str], Any]:
    """(why the call names no persona of the workspace's own, the persona it names). The refusal is
    ``NOT_AN_ID`` for an id that does not parse and ``NOT_A_WORKSPACE_PERSONA`` for any other miss."""
    from services.personas import workspace_persona

    wanted = persona_uuid(params.get(PERSONA_ID))
    if wanted is None:
        return NOT_AN_ID, None
    persona = workspace_persona(db, workspace_id, wanted)
    return (NOT_A_WORKSPACE_PERSONA, None) if persona is None else (None, persona)


def held_by_a_protected_agent(db: Any, workspace_id: Any, persona_id: Any) -> bool:
    """Whether an agent of the workspace that no key changes (``server_key_agents.is_protected_agent``: Auto, an
    agent only a role sees, a row another owner holds) speaks with the persona ``persona_id``."""
    from core.models.core import Agent
    from core.security.server_key_agents import is_protected_agent

    rows = (db.query(Agent.is_system_agent, Agent.agent_type, Agent.required_role, Agent.owner_type)
            .filter(Agent.workspace_id == workspace_id, Agent.persona_id == persona_id).all())
    return any(is_protected_agent(row) for row in rows)


def key_refusal(db: Any, workspace_id: Any, action: str, params: Mapping[str, Any]) -> Optional[str]:
    """Why a server key's create, change or delete is refused (see the module); None when it may run."""
    problem = fields_problem(action, params)
    if problem or action == CREATE:
        return problem
    problem, persona = target_problem(db, workspace_id, params)
    if problem:
        return problem
    if held_by_a_protected_agent(db, workspace_id, persona.id):
        from core.security.server_key_agents import PROTECTED_REFUSAL

        return PROTECTED_REFUSAL
    return None


async def key_rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The rule ``key_pre_ask`` puts a key's ``platform_delete_persona`` call to before anybody is asked: None
    when it may be asked about, else the refusal that is the call's answer. Fails closed."""
    from modules.tools.discovery.agent_key_writes import as_sent

    try:
        said = await run_in_threadpool(key_refusal, db, workspace_id, action, as_sent(params or {}))
    except Exception:  # noqa: BLE001 — logged; a call that cannot be checked asks nobody
        logger.exception("[personas] could not check a key's %s", action)
        return _failed(COULD_NOT_CHECK)
    return _failed(said) if said else None


def a_keys_persona_write(action: str) -> Callable[[Handler], Handler]:
    """Wrap ``action``'s handler: on a server key's turn the call (nulls not sent) is put to ``key_refusal``
    first, then given to the handler; every other turn is the handler's."""
    def wrap(handler: Handler) -> Handler:
        @functools.wraps(handler)
        async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
            if not _server_key_turn():
                return await handler(db, workspace_id, params)
            refusal = await key_rule(db, workspace_id, action, params)
            if refusal is not None:
                return refusal
            from modules.tools.discovery.agent_key_writes import as_sent

            return await handler(db, workspace_id, as_sent(params or {}))
        return wrapped
    return wrap


def _who_loses_it(count: int) -> str:
    if count == 0:
        return NO_AGENT
    return ONE_AGENT if count == 1 else AGENTS_LOSE_IT.format(count=count)


def delete_card(db: Any, workspace_id: Any, params: Mapping[str, Any], found: List[Any],
                missing: List[Any]) -> Targets:
    """``(found, missing)`` for a delete's card: the persona by its stored name, and how many of the workspace's
    agents lose it; a persona of the workspace's own that the call does not name is missing, in the handler's
    sentence."""
    from modules.tools.execution.subject_targets import Target
    from services.personas import agents_using

    problem, persona = target_problem(db, workspace_id, params)
    if persona is None:
        return found, [*missing, Target(PERSONA_ID, params.get(PERSONA_ID), PERSONA, why=problem)]
    using = agents_using(db, workspace_id, persona.id)
    return [*found, Target(PERSONA_ID, str(persona.id), PERSONA, str(persona.name)[:SHOWN]),
            Target(AGENTS, using, AGENTS, label=_who_loses_it(using))], missing


__all__ = ["BAD_LIMIT", "BAD_OFFSET", "BAD_SCOPE", "BAD_TEMPERATURE", "COULD_NOT_CHECK", "CREATE", "DELETE",
           "LIMIT_DEFAULT", "NAME_REQUIRED", "NOT_AN_ID", "NOT_A_FIELD", "NOT_A_WORKSPACE_PERSONA", "NOT_TEXT",
           "PERSONA_NOT_FOUND", "TOO_LONG", "UPDATE", "a_keys_persona_write", "delete_card", "fields_problem",
           "held_by_a_protected_agent", "key_refusal", "key_rule", "list_problem", "persona_uuid", "target_problem"]
