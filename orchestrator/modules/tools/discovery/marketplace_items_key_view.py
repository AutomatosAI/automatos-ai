"""PRD-299 wave 4 (marketplace): what ``platform_browse_marketplace_items`` and ``platform_get_marketplace_item``
take, and what a server key holding ``marketplace:read`` reads of a listing.

Both read the Marketplace's approved listings only, on every turn (``services.marketplace_items``): a listing
that waits for review, or was rejected, answers as one that is not there. Their calls are checked here before any
query, on every turn: a listing's type is ``agent`` or ``playbook`` (``recipe``, the REST list's word, is taken as
``playbook``), an id is a whole number of at least 1 (never a bool or a fraction), and ``limit``, ``offset``,
``search`` and ``category`` keep their bounds. An id above ``MAX_ROW_ID`` (a Postgres integer's largest) names no
listing, so it answers as not found before any query.

On a server key's turn a listing is read without:

- ``creator_name``, the name or email of the person who made it (R3);
- a session runtime's ``configuration.working_directory``, a folder on the computer its CLI host runs on, as
  ``platform_list_agents`` leaves it out for a key.

Pure: each function returns a new dict. Every other turn reads a listing as the handler gives it.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

from modules.tools.discovery.catalogue_key_lookups import whole_number
from modules.tools.discovery.read_bounds import MAX_ROW_ID

AGENT_WORD, PLAYBOOK_WORD, RECIPE_WORD = "agent", "playbook", "recipe"
# The word a call names a type by -> the type the listings' service reads.
TYPES: Mapping[str, str] = {AGENT_WORD: "agent", PLAYBOOK_WORD: "recipe", RECIPE_WORD: "recipe"}
DEFAULT_LIMIT, MAX_LIMIT, MAX_OFFSET = 50, 100, 10_000
MAX_SEARCH, MAX_CATEGORY = 200, 100
PERSON_FIELDS = ("creator_name",)
CONFIGURATION, WORKING_DIRECTORY = "configuration", "working_directory"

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


def _without_working_directory(configuration: Any) -> Any:
    if not isinstance(configuration, Mapping):
        return configuration
    return {key: value for key, value in configuration.items() if key != WORKING_DIRECTORY}


def listing_as_a_key_reads(listing: Mapping[str, Any]) -> Dict[str, Any]:
    """One listing as a server key reads it (module docstring), in a new dict."""
    seen = {key: value for key, value in listing.items() if key not in PERSON_FIELDS}
    if CONFIGURATION in seen:
        seen[CONFIGURATION] = _without_working_directory(seen[CONFIGURATION])
    return seen


def listing_this_turn_reads(listing: Mapping[str, Any]) -> Dict[str, Any]:
    """One listing as this turn reads it: a server key's as ``listing_as_a_key_reads``, any other as it is."""
    from core.security.surface import server_key_turn

    return listing_as_a_key_reads(listing) if server_key_turn() else dict(listing)


__all__ = ["DEFAULT_LIMIT", "ITEM_ID_REQUIRED", "LISTINGS_UNREAD", "LISTING_NOT_FOUND", "MAX_CATEGORY", "MAX_LIMIT",
           "MAX_OFFSET", "MAX_SEARCH", "NOT_A_WHOLE_NUMBER", "NOT_TRUE_OR_FALSE", "PERSON_FIELDS", "TOO_LONG",
           "TYPES", "TYPE_REQUIRED", "UNKNOWN_TYPE", "browse_refusal", "get_refusal", "listing_as_a_key_reads",
           "listing_this_turn_reads", "listing_type"]
