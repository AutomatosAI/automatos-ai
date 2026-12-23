"""PRD-299 wave 4 (agents): the bounds of the three agent-setting actions, on every turn. Pure.

- ``platform_set_agent_persona``: ``persona_id`` a UUID or null, ``custom_prompt`` text of at most 20,000
  characters or null, ``use_custom`` true or false;
- ``platform_set_agent_model_config``: ``provider`` (1 to 50 characters) and ``model_id`` (1 to 255), and
  ``temperature`` 0 to 2, ``max_tokens`` a whole number from 1 to 200,000, ``top_p`` 0 to 1, and
  ``frequency_penalty`` and ``presence_penalty`` -2 to 2. The model's own output limit is the handler's check;
- ``platform_set_agent_plugins``: ``plugin_ids`` a list of at most 50 plugin ids (UUIDs), each once.

Each names its agent by ``agent_id``, a whole number. A field the action does not take is refused by name. Each
function answers the refusal's sentence, or None when the call is within its bounds.
"""
from __future__ import annotations

from typing import Any, FrozenSet, Mapping, Optional, Tuple
from uuid import UUID

SET_PERSONA = "platform_set_agent_persona"
MODEL_CONFIG = "platform_set_agent_model_config"
SET_PLUGINS = "platform_set_agent_plugins"
AGENT_ID = "agent_id"
PROMPT_CHARS = 20000
PLUGINS_MOST = 50
# (field, low, high) for the numbers of a model configuration.
NUMBERS: Tuple[Tuple[str, float, float], ...] = (
    ("temperature", 0.0, 2.0), ("top_p", 0.0, 1.0), ("frequency_penalty", -2.0, 2.0),
    ("presence_penalty", -2.0, 2.0),
)
MAX_TOKENS, MAX_TOKENS_MOST = "max_tokens", 200000
TEXTS: Tuple[Tuple[str, int], ...] = (("provider", 50), ("model_id", 255))
MODEL_FIELDS: FrozenSet[str] = frozenset({*(name for name, _most in TEXTS), *(name for name, _l, _h in NUMBERS),
                                          MAX_TOKENS})
TAKES: Mapping[str, FrozenSet[str]] = {
    SET_PERSONA: frozenset({AGENT_ID, "persona_id", "custom_prompt", "use_custom"}),
    MODEL_CONFIG: MODEL_FIELDS | {AGENT_ID},
    SET_PLUGINS: frozenset({AGENT_ID, "plugin_ids"}),
}

NOT_A_FIELD = "{action} takes no field '{field}'. Nothing was changed."
NO_AGENT_ID = ("agent_id is required: a whole number, the agent's id as platform_list_agents gives it. Nothing was "
               "changed.")
NOT_A_PERSONA_ID = ("persona_id must be a persona's id (a UUID) or null: platform_list_personas gives each "
                    "persona's id. Nothing was changed.")
PROMPT_TOO_LONG = "custom_prompt is at most 20,000 characters, and this one is {length}. Nothing was changed."
NOT_TEXT = "{field} must be text. Nothing was changed."
NOT_TRUE_OR_FALSE = "use_custom is true or false. Nothing was changed."
TEXT_BOUND = "{field} is 1 to {most} characters. Nothing was changed."
NUMBER_BOUND = "{field} must be a number from {low:g} to {high:g}. Nothing was changed."
MAX_TOKENS_BOUND = "max_tokens must be a whole number from 1 to 200,000. Nothing was changed."
PLUGINS_NOT_A_LIST = ("plugin_ids is a list of plugin ids (UUIDs), at most 50, each once; an empty list takes every "
                      "plugin away. Nothing was changed.")
NOT_A_PLUGIN_ID = "plugin_ids holds {said!r}, which is not a plugin id (a UUID). Nothing was changed."
PLUGIN_TWICE = "plugin_ids names {said!r} twice: give each plugin once, in the order it is used. Nothing was changed."


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def as_uuid(value: Any) -> Optional[UUID]:
    """The UUID ``value`` spells; None for anything else."""
    if isinstance(value, UUID):
        return value
    try:
        return UUID(value.strip()) if isinstance(value, str) else None
    except ValueError:
        return None


def agent_number(value: Any) -> Optional[int]:
    """The agent id ``value`` names: a whole number above 0 (never a bool), or its digits as text."""
    from modules.tools.discovery.agent_refs import agent_id_said

    return agent_id_said(value)


def unknown_field(action: str, params: Mapping[str, Any]) -> Optional[str]:
    """The refusal of the first field ``action`` does not take, by name (the executor's own fields aside)."""
    from modules.tools.execution.server_params import SERVER_PARAMS

    takes = TAKES.get(action, frozenset())
    for field in sorted(params):
        if field not in takes and field not in SERVER_PARAMS:
            return NOT_A_FIELD.format(action=action, field=field)
    return None


def persona_problem(params: Mapping[str, Any]) -> Optional[str]:
    """Why a ``platform_set_agent_persona`` call is refused for what it sends; None within bounds."""
    persona_id, prompt = params.get("persona_id"), params.get("custom_prompt")
    if persona_id is not None and as_uuid(persona_id) is None:
        return NOT_A_PERSONA_ID
    if prompt is not None and not isinstance(prompt, str):
        return NOT_TEXT.format(field="custom_prompt")
    if prompt is not None and len(prompt) > PROMPT_CHARS:
        return PROMPT_TOO_LONG.format(length=len(prompt))
    use_custom = params.get("use_custom")
    return NOT_TRUE_OR_FALSE if use_custom is not None and not isinstance(use_custom, bool) else None


def model_config_problem(params: Mapping[str, Any]) -> Optional[str]:
    """Why a ``platform_set_agent_model_config`` call is refused for what it sends; None within bounds."""
    for field, most in TEXTS:
        value = params.get(field)
        if not isinstance(value, str) or not value.strip() or len(value) > most:
            return TEXT_BOUND.format(field=field, most=most)
    for field, low, high in NUMBERS:
        value = params.get(field)
        if value is not None and not (_number(value) and low <= value <= high):
            return NUMBER_BOUND.format(field=field, low=low, high=high)
    tokens = params.get(MAX_TOKENS)
    if tokens is not None and not (isinstance(tokens, int) and not isinstance(tokens, bool)
                                   and 1 <= tokens <= MAX_TOKENS_MOST):
        return MAX_TOKENS_BOUND
    return None


def plugins_problem(params: Mapping[str, Any]) -> Optional[str]:
    """Why a ``platform_set_agent_plugins`` call is refused for its list; None within bounds."""
    said = params.get("plugin_ids")
    if not isinstance(said, list) or len(said) > PLUGINS_MOST:
        return PLUGINS_NOT_A_LIST
    seen = set()
    for one in said:
        wanted = as_uuid(one)
        if wanted is None:
            return NOT_A_PLUGIN_ID.format(said=one)
        if wanted in seen:
            return PLUGIN_TWICE.format(said=one)
        seen.add(wanted)
    return None


CHECKS = {SET_PERSONA: persona_problem, MODEL_CONFIG: model_config_problem, SET_PLUGINS: plugins_problem}


def call_problem(action: str, params: Mapping[str, Any]) -> Optional[str]:
    """Why a call of one of the three actions is refused before anything is read; None within bounds."""
    if agent_number(params.get(AGENT_ID)) is None:
        return NO_AGENT_ID
    return unknown_field(action, params) or CHECKS[action](params)


def plugin_ids(params: Mapping[str, Any]) -> list:
    """The call's plugin ids as UUIDs, in order (a call ``plugins_problem`` passed)."""
    return [as_uuid(one) for one in params.get("plugin_ids") or []]


__all__ = ["AGENT_ID", "MODEL_CONFIG", "MODEL_FIELDS", "NOT_A_PERSONA_ID", "NO_AGENT_ID", "SET_PERSONA",
           "SET_PLUGINS", "agent_number", "as_uuid", "call_problem", "model_config_problem", "persona_problem",
           "plugin_ids", "plugins_problem", "unknown_field"]
