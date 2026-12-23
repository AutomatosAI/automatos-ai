"""PRD-299 wave 4 (memory): what an end-user action's call may say, on every turn.

The end-user actions (``actions_end_users``) take the bounds the REST routes take
(``api.end_user_memory``): an ``end_user_id`` of 1 to ``END_USER_ID_MAX`` letters, digits and ``. _ : @ -``;
a fact of 1 to ``MEMORY_TEXT_MAX`` characters (``memory_key_writes``' bound, the one ``MemoryCreate.content`` sets)
with at most ``TAGS_MAX`` tags; a retention of 1 to ``RETENTION_MAX_DAYS`` days (the service's); a list of at most
``LIST_LIMIT_MAX`` facts and a search of at most ``SEARCH_LIMIT_MAX``. A value out of its bounds is refused
with a sentence that says what it may be, never clamped. Over MCP a field sent as null is a field not sent
(PRD-299 §5.4), so "kept until erased" is its own flag, ``keep_until_erased``.

Pure: each function reads the call's parameters and answers a sentence (or None when the call may go on).
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional, Tuple

from core.models.end_users import END_USER_ID_MAX, END_USER_ID_PATTERN
from modules.tools.discovery.memory_key_writes import MEMORY_TEXT_MAX
from services.end_user_memory import RETENTION_MAX_DAYS

END_USER_ID, QUERY, LIMIT, CONTENT, TAGS, METADATA = "end_user_id", "query", "limit", "content", "tags", "metadata"
MEMORY_ID, CONSENT, RETENTION_DAYS, KEEP_UNTIL_ERASED = "memory_id", "consent", "retention_days", "keep_until_erased"

QUERY_MAX = 1_000
LIST_LIMIT_DEFAULT, LIST_LIMIT_MAX = 50, 200
SEARCH_LIMIT_DEFAULT, SEARCH_LIMIT_MAX = 20, 100
TAGS_MAX, TAG_MAX = 20, 64
METADATA_JSON_MAX = 4_000
MEMORY_ID_MAX = 64

_END_USER_ID = re.compile(END_USER_ID_PATTERN)

NO_END_USER_ID = "end_user_id is required: the product's own id for the person."
BAD_END_USER_ID = f"end_user_id is 1 to {END_USER_ID_MAX} letters, digits or . _ : @ - (the product's own id)."
BAD_QUERY = f"query is a text of 1 to {QUERY_MAX:,} characters. Leave it out to list the end user's own facts."
BAD_LIMIT = "limit is a whole number from 1 to {most} {when}."
NO_CONTENT = f"content is required: the fact itself, 1 to {MEMORY_TEXT_MAX:,} characters."
BAD_TAGS = f"tags is a list of at most {TAGS_MAX} texts of 1 to {TAG_MAX} characters each."
BAD_METADATA = f"metadata is an object of at most {METADATA_JSON_MAX:,} characters as JSON."
NO_MEMORY_ID = f"memory_id is required: a fact's id (at most {MEMORY_ID_MAX} characters), as " \
               "platform_browse_end_user_memories shows it."
CONSENT_TRUE = ("consent must be true: record it only when the product has the person's consent. To forget the "
                "person, use platform_erase_end_user.")
BAD_RETENTION = f"retention_days is a whole number of days from 1 to {RETENTION_MAX_DAYS:,}."
BAD_KEEP = "keep_until_erased is true or false."
RETENTION_OR_KEEP = ("Send retention_days or keep_until_erased true, not both: one says how many days their "
                     "memories are kept, the other that they are kept until erased.")


def whole_number(value: Any) -> Optional[int]:
    """``value`` as a whole number: an int (never a bool); None for anything else."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _text_within(value: Any, most: int) -> bool:
    return isinstance(value, str) and bool(value.strip()) and len(value) <= most


def end_user_id_refusal(params: Dict[str, Any]) -> Optional[str]:
    """Why the call's ``end_user_id`` is refused, or None."""
    said = params.get(END_USER_ID)
    if said is None or said == "":
        return NO_END_USER_ID
    return None if isinstance(said, str) and _END_USER_ID.match(said) else BAD_END_USER_ID


def limit_of(params: Dict[str, Any]) -> int:
    """The call's limit (checked by ``browse_refusal``), else the default for a list or a search."""
    limit = whole_number(params.get(LIMIT))
    if limit is not None:
        return limit
    return LIST_LIMIT_DEFAULT if params.get(QUERY) is None else SEARCH_LIMIT_DEFAULT


def browse_refusal(params: Dict[str, Any]) -> Optional[str]:
    """Why a browse is refused: its end user, a query that is no text of 1 to ``QUERY_MAX`` characters, or a
    limit that is no whole number within the list's (or with a query, the search's) bounds."""
    refusal = end_user_id_refusal(params)
    if refusal:
        return refusal
    query = params.get(QUERY)
    if query is not None and not _text_within(query, QUERY_MAX):
        return BAD_QUERY
    most, when = (LIST_LIMIT_MAX, "without a query") if query is None else (SEARCH_LIMIT_MAX, "with a query")
    said = params.get(LIMIT)
    if said is None:
        return None
    limit = whole_number(said)
    return None if limit is not None and 1 <= limit <= most else BAD_LIMIT.format(most=most, when=when)


def _tags_refusal(tags: Any) -> Optional[str]:
    if tags is None:
        return None
    if not isinstance(tags, list) or len(tags) > TAGS_MAX:
        return BAD_TAGS
    return None if all(_text_within(tag, TAG_MAX) for tag in tags) else BAD_TAGS


def _metadata_refusal(metadata: Any) -> Optional[str]:
    from core.security.memory_audience import AUDIENCE_KEY, audience_errors

    if metadata is None:
        return None
    if not isinstance(metadata, dict):
        return BAD_METADATA
    try:
        size = len(json.dumps(metadata, default=str))
    except (TypeError, ValueError):
        return BAD_METADATA
    if size > METADATA_JSON_MAX:
        return BAD_METADATA
    errors = audience_errors(metadata.get(AUDIENCE_KEY), f"metadata.{AUDIENCE_KEY}")
    return errors[0] if errors else None


def store_refusal(params: Dict[str, Any]) -> Optional[str]:
    """Why a store is refused: its end user, a fact that is no text of 1 to ``MEMORY_TEXT_MAX`` characters,
    tags past their bounds, or metadata that is no object within its bound or names an audience wrongly."""
    refusal = end_user_id_refusal(params)
    if refusal:
        return refusal
    if not _text_within(params.get(CONTENT), MEMORY_TEXT_MAX):
        return NO_CONTENT
    return _tags_refusal(params.get(TAGS)) or _metadata_refusal(params.get(METADATA))


def consent_refusal(params: Dict[str, Any]) -> Optional[str]:
    """Why a consent record is refused: its end user, a consent that is not true, a retention that is no whole
    number of days within its bounds, or both a retention and "kept until erased"."""
    refusal = end_user_id_refusal(params)
    if refusal:
        return refusal
    if params.get(CONSENT) is not True:
        return CONSENT_TRUE
    days, keep = params.get(RETENTION_DAYS), params.get(KEEP_UNTIL_ERASED)
    if keep is not None and not isinstance(keep, bool):
        return BAD_KEEP
    if days is None:
        return None
    number = whole_number(days)
    if number is None or not 1 <= number <= RETENTION_MAX_DAYS:
        return BAD_RETENTION
    return RETENTION_OR_KEEP if keep is True else None


def retention_of(params: Dict[str, Any]) -> Tuple[bool, Optional[int]]:
    """(whether the call says how long the memories are kept, the days: None for "until erased"), read from a
    call ``consent_refusal`` let through."""
    days = whole_number(params.get(RETENTION_DAYS))
    if days is not None:
        return True, days
    return params.get(KEEP_UNTIL_ERASED) is True, None


def memory_id_refusal(params: Dict[str, Any]) -> Optional[str]:
    """Why a delete is refused: its end user, or a ``memory_id`` that is no text of 1 to ``MEMORY_ID_MAX``
    characters. Whether it names a fact is the service's to say."""
    refusal = end_user_id_refusal(params)
    if refusal:
        return refusal
    return None if _text_within(params.get(MEMORY_ID), MEMORY_ID_MAX) else NO_MEMORY_ID


__all__ = ["BAD_END_USER_ID", "BAD_KEEP", "BAD_LIMIT", "BAD_METADATA", "BAD_QUERY", "BAD_RETENTION", "BAD_TAGS",
           "CONSENT_TRUE", "LIST_LIMIT_DEFAULT", "LIST_LIMIT_MAX", "MEMORY_ID_MAX", "MEMORY_TEXT_MAX",
           "METADATA_JSON_MAX", "NO_CONTENT", "NO_END_USER_ID", "NO_MEMORY_ID", "QUERY_MAX", "RETENTION_MAX_DAYS",
           "RETENTION_OR_KEEP", "SEARCH_LIMIT_DEFAULT", "SEARCH_LIMIT_MAX", "TAGS_MAX", "TAG_MAX",
           "browse_refusal", "consent_refusal", "end_user_id_refusal", "limit_of", "memory_id_refusal",
           "retention_of", "store_refusal", "whole_number"]
