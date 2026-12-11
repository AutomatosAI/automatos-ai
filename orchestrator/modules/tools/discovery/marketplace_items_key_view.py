"""PRD-299 wave 4 (marketplace): what ``platform_browse_marketplace_items`` and ``platform_get_marketplace_item``
take, and what a server key holding ``marketplace:read`` reads of a listing.

Both read the Marketplace's approved listings only, on every turn (``services.marketplace_items``): a listing
that waits for review, or was rejected, answers as one that is not there. Their calls are checked here before any
query, on every turn: a listing's type is ``agent`` or ``playbook`` (``recipe``, the REST list's word, is taken as
``playbook``), an id is a whole number of at least 1 (never a bool or a fraction), and ``limit``, ``offset``,
``search`` and ``category`` keep their bounds. An id above ``MAX_ROW_ID`` (a Postgres integer's largest) names no
listing, so it answers as not found before any query.

Every caller of the two actions reads a listing (``listing_on_every_turn``):

- with the type word the actions' schemas take: ``playbook``, never ``recipe`` (the REST routes keep theirs);
- without what an agent's ``configuration`` keeps of the computer and the workspace it was made in
  (``NEVER_IN_CONFIGURATION``: a session runtime's folder, the partner packs and the MCP servers it was given);
- without a Playbook trigger's webhook id and secret (``NEVER_IN_SCHEDULE``).

On a server key's turn besides (``answer_as_a_key_reads``):

- a listing is read without ``creator_name``, the name or email of the person who made it (R3);
- each stored blob is read by its documented names only (R5, ``KEY_SHAPES``): an agent's configuration by the
  runtime, provider and model, the model settings and capabilities the Marketplace page shows; its model settings
  by the names ``platform_set_agent_model_config`` takes; a Playbook's run and timer settings, inputs, outputs and
  steps by theirs;
- the text another workspace wrote (each listing's name and description, each step's name, agent name and prompt)
  is given in one block inside the outside-text mark (``LISTING_WORDS``, ``modules.tools.untrusted_output``), never
  beside the fields the platform keeps; the block lists each listing's id and type with its words, in the order of
  the listings, and each step's words in the order of its steps.

Pure: each function returns a new dict. Every other turn reads a listing as ``listing_on_every_turn`` gives it.
"""
from __future__ import annotations

import json
from functools import partial
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from core.cli_runtime import CONFIG_MODEL_KEY, CONFIG_PROVIDER_KEY, CONFIG_RUNTIME_KEY, CONFIG_WORKING_DIRECTORY_KEY
from modules.tools.discovery.agent_config_fields import MODEL_FIELDS
from modules.tools.discovery.catalogue_key_lookups import whole_number
from modules.tools.discovery.read_bounds import MAX_ROW_ID

AGENT_WORD, PLAYBOOK_WORD, RECIPE_WORD = "agent", "playbook", "recipe"
# The word a call names a type by -> the type the listings' service reads.
TYPES: Mapping[str, str] = {AGENT_WORD: "agent", PLAYBOOK_WORD: "recipe", RECIPE_WORD: "recipe"}
DEFAULT_LIMIT, MAX_LIMIT, MAX_OFFSET = 50, 100, 10_000
MAX_SEARCH, MAX_CATEGORY = 200, 100
PERSON_FIELDS = ("creator_name",)
BROWSE_ACTION, GET_ACTION = "platform_browse_marketplace_items", "platform_get_marketplace_item"
CONFIGURATION, SCHEDULE_CONFIG, STEPS = "configuration", "schedule_config", "steps"
LLM_CONFIG, CAPABILITIES = "llm_config", "capabilities"
# Every caller of the two actions: what a listing never carries out of the workspace it was made in.
NEVER_IN_CONFIGURATION = (CONFIG_WORKING_DIRECTORY_KEY, "partner_packs", "mcp_servers")
NEVER_IN_SCHEDULE = ("webhook_id", "webhook_secret")
NEVER_IN: Mapping[str, Sequence[str]] = {CONFIGURATION: NEVER_IN_CONFIGURATION, SCHEDULE_CONFIG: NEVER_IN_SCHEDULE}
# A server key's turn: each stored blob's documented names (R5).
CONFIGURATION_NAMES = (CONFIG_RUNTIME_KEY, CONFIG_PROVIDER_KEY, CONFIG_MODEL_KEY, LLM_CONFIG, CAPABILITIES)
LLM_CONFIG_NAMES = ("provider", "model", "temperature", "max_tokens", "context_window")
MODEL_CONFIG_NAMES = tuple(sorted(MODEL_FIELDS))
EXECUTION_NAMES = ("mode", "max_retries", "timeout_per_step", "quality_threshold")
SCHEDULE_NAMES = ("type", "cron_expression", "timezone", "enabled")
FIELD_SPEC_NAMES = ("type", "required")  # each of a Playbook's inputs and outputs
STEP_NAMES = ("step_id", "step_number", "order", "type", "agent_id")
# A server key's turn: the text another workspace wrote, given only inside the outside-text mark.
LISTING_TEXT = ("name", "description")
STEP_TEXT = ("name", "agent_name", "prompt_template")
LISTING_WORDS = "listing_words"
LISTINGS_SOURCE = "marketplace_listings"
LISTING_WORDS_CHARS = 20_000  # the route answers at most 40,000 characters; the block takes at most half

UNKNOWN_TYPE = "type is 'agent' or 'playbook'."
NOT_A_WHOLE_NUMBER = "{field} is a whole number from {least} to {most}."
TOO_LONG = "{field} is text of at most {most} characters."
NOT_TRUE_OR_FALSE = "featured is true or false."
ITEM_ID_REQUIRED = "item_id is a whole number of at least 1: platform_browse_marketplace_items gives each listing's id."
TYPE_REQUIRED = ("type is 'agent' or 'playbook', as platform_browse_marketplace_items gives each listing's type: "
                 "an agent and a Playbook may share an id.")
LISTING_NOT_FOUND = ("No approved Marketplace listing of that type has that id. platform_browse_marketplace_items "
                     "lists them.")
LISTINGS_UNREAD = "The Marketplace's listings could not be read just now. Try again later."


def listing_type(value: Any) -> Optional[str]:
    """The listings' service's type for the word a call sends (None when it sends none); raises ``ValueError``
    for any other word."""
    if value is None:
        return None
    if not isinstance(value, str) or value.strip().lower() not in TYPES:
        raise ValueError(UNKNOWN_TYPE)
    return TYPES[value.strip().lower()]


def _bounded_number(params: Mapping[str, Any], field: str, least: int, most: int) -> Optional[str]:
    value = params.get(field)
    if value is None:
        return None
    number = whole_number(value)
    if number is None or not least <= number <= most:
        return NOT_A_WHOLE_NUMBER.format(field=field, least=least, most=most)
    return None


def _bounded_text(params: Mapping[str, Any], field: str, most: int) -> Optional[str]:
    value = params.get(field)
    if value is None or (isinstance(value, str) and len(value) <= most):
        return None
    return TOO_LONG.format(field=field, most=most)


def browse_refusal(params: Mapping[str, Any]) -> Optional[str]:
    """Why a browse call is refused before any query (a type no listing has, a bound passed); None when it may
    run."""
    try:
        listing_type(params.get("type"))
    except ValueError as unknown:
        return str(unknown)
    featured = params.get("featured")
    if featured is not None and not isinstance(featured, bool):
        return NOT_TRUE_OR_FALSE
    return (_bounded_number(params, "limit", 1, MAX_LIMIT) or _bounded_number(params, "offset", 0, MAX_OFFSET)
            or _bounded_text(params, "search", MAX_SEARCH) or _bounded_text(params, "category", MAX_CATEGORY))


def get_refusal(params: Mapping[str, Any]) -> Optional[str]:
    """Why a call for one listing is refused before any query; None when it may run."""
    item_id = whole_number(params.get("item_id"))
    if item_id is None or item_id < 1:
        return ITEM_ID_REQUIRED
    if item_id > MAX_ROW_ID:
        return LISTING_NOT_FOUND
    if params.get("type") is None:
        return TYPE_REQUIRED
    try:
        listing_type(params.get("type"))
    except ValueError as unknown:
        return str(unknown)
    return None


def _without(blob: Any, names: Sequence[str]) -> Any:
    if not isinstance(blob, Mapping):
        return blob
    return {key: value for key, value in blob.items() if key not in names}


def listing_on_every_turn(listing: Mapping[str, Any]) -> Dict[str, Any]:
    """One listing as every caller of the two actions reads it (module docstring), in a new dict."""
    shown = {key: _without(value, NEVER_IN[key]) if key in NEVER_IN else value for key, value in listing.items()}
    return {**shown, "type": PLAYBOOK_WORD} if listing.get("type") == RECIPE_WORD else shown


def _named(blob: Any, names: Sequence[str]) -> Optional[Dict[str, Any]]:
    """``blob``'s documented ``names`` alone, in a new dict; None for a blob that is no mapping."""
    if not isinstance(blob, Mapping):
        return None
    return {name: blob[name] for name in names if name in blob}


def _configuration(blob: Any) -> Optional[Dict[str, Any]]:
    shown = _named(blob, CONFIGURATION_NAMES)
    if shown is None:
        return None
    capabilities = shown.get(CAPABILITIES)
    nested = {LLM_CONFIG: _named(shown.get(LLM_CONFIG), LLM_CONFIG_NAMES),
              CAPABILITIES: [each for each in capabilities if isinstance(each, str)]
              if isinstance(capabilities, list) else None}
    return {**shown, **{name: value for name, value in nested.items() if name in shown}}


def _field_specs(blob: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(blob, Mapping):
        return None
    return {str(name): _named(spec, FIELD_SPEC_NAMES) for name, spec in blob.items()}


def _steps(steps: Any) -> Optional[List[Any]]:
    return [_named(step, STEP_NAMES) for step in steps] if isinstance(steps, list) else None


# Each blob a listing may carry -> what a server key reads of it (R5).
KEY_SHAPES: Mapping[str, Callable[[Any], Any]] = {
    CONFIGURATION: _configuration,
    "model_config": partial(_named, names=MODEL_CONFIG_NAMES),
    "execution_config": partial(_named, names=EXECUTION_NAMES),
    SCHEDULE_CONFIG: partial(_named, names=SCHEDULE_NAMES),
    "inputs": _field_specs,
    "outputs": _field_specs,
    STEPS: _steps,
}


def listing_as_a_key_reads(listing: Mapping[str, Any]) -> Dict[str, Any]:
    """One listing as a server key reads it, less its words (module docstring), in a new dict."""
    kept = {key: value for key, value in listing.items() if key not in PERSON_FIELDS + LISTING_TEXT}
    return {key: KEY_SHAPES[key](value) if key in KEY_SHAPES else value for key, value in kept.items()}


def _step_words(step: Any) -> Dict[str, Any]:
    if not isinstance(step, Mapping):
        return {}
    return {name: step[name] for name in STEP_TEXT if step.get(name) is not None}


def listing_words(listing: Mapping[str, Any]) -> Dict[str, Any]:
    """The text another workspace wrote in one listing, named by the listing's id and type."""
    words = {"id": listing.get("id"), "type": listing.get("type"),
             **{name: listing.get(name) for name in LISTING_TEXT}}
    steps = listing.get(STEPS)
    return {**words, STEPS: [_step_words(step) for step in steps]} if isinstance(steps, list) else words


def answer_as_a_key_reads(answer: Mapping[str, Any], field: str, action: str) -> Dict[str, Any]:
    """An action's answer as a server key reads it: each listing in ``answer[field]`` (a list, or one listing)
    as ``listing_as_a_key_reads`` gives it, and their words in one block inside the outside-text mark, first."""
    from modules.tools.untrusted_output import EXTERNAL_SOURCE_KEY, fence_external_tool_output

    given = answer.get(field)
    listings = [each for each in (given if isinstance(given, list) else [given]) if isinstance(each, Mapping)]
    words = json.dumps([listing_words(each) for each in listings], ensure_ascii=False, default=str)
    block = fence_external_tool_output(words, source=LISTINGS_SOURCE, tool_name=action, max_chars=LISTING_WORDS_CHARS)
    shown = [listing_as_a_key_reads(each) for each in listings]
    one = shown[0] if shown else given
    return {LISTING_WORDS: block, **answer, field: shown if isinstance(given, list) else one,
            EXTERNAL_SOURCE_KEY: LISTINGS_SOURCE}


def answer_this_turn_reads(answer: Mapping[str, Any], field: str, action: str) -> Dict[str, Any]:
    """An action's answer as this turn reads it: a server key's as ``answer_as_a_key_reads``, any other as it
    is."""
    from core.security.surface import server_key_turn

    return answer_as_a_key_reads(answer, field, action) if server_key_turn() else dict(answer)


__all__ = ["BROWSE_ACTION", "DEFAULT_LIMIT", "GET_ACTION", "ITEM_ID_REQUIRED", "KEY_SHAPES", "LISTINGS_SOURCE",
           "LISTINGS_UNREAD", "LISTING_NOT_FOUND", "LISTING_WORDS", "LISTING_WORDS_CHARS", "MAX_CATEGORY",
           "MAX_LIMIT", "MAX_OFFSET", "MAX_SEARCH", "NEVER_IN_CONFIGURATION", "NEVER_IN_SCHEDULE",
           "NOT_A_WHOLE_NUMBER", "NOT_TRUE_OR_FALSE", "PERSON_FIELDS", "TOO_LONG", "TYPES", "TYPE_REQUIRED",
           "UNKNOWN_TYPE", "answer_as_a_key_reads", "answer_this_turn_reads", "browse_refusal", "get_refusal",
           "listing_as_a_key_reads", "listing_on_every_turn", "listing_type", "listing_words"]
