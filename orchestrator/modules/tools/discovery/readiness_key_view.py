"""PRD-299 Wave 4 (workspace): what ``platform_get_readiness`` gives a server key holding ``workspace:read``.

The read answers ``Readiness@1`` (``services.readiness``): when the check ran, and per item its id, label,
sentence, state, the fix's label and app link when it needs setting up, and what it is needed by. On the local
edition each sentence also says where its probe reached and how long it took (a host and port, a provider
and a model). On a server key's turn:

- the report is rendered with no such place or time (``show_where_on_this_turn`` is False), as SaaS always
  renders it;
- the answer is read through ``REPORT_FIELDS`` and ``ITEM_FIELDS``, allowlists of the contract's documented
  names, so a field a later change adds to the report is not given;
- a read that fails reads as ``READINESS_UNREAD`` (the detail is in the log).

Every other turn's report follows the edition, as ``GET /api/readiness`` does, and reads as the handler gives
it. Pure: new dicts, built from the answer given.
"""
from __future__ import annotations

import functools
from typing import Any, Awaitable, Callable, Dict, Mapping, Optional

Handler = Callable[[Any, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

REPORT_FIELDS = ("v", "checked_at", "items")
ITEM_FIELDS = ("id", "label", "detail", "state", "fix", "needed_by")
FIX_FIELDS = ("label", "href")
ITEMS = "items"
FIX = "fix"
READINESS_UNREAD = "The readiness check could not be read just now. Try again later."
# The handler's own refusals (handlers_readiness), which every turn reads as they are.
CHECK_NOW_NOT_A_FLAG = "check_now is true or false."
LANGUAGE_UNKNOWN = "language is 'en' or 'pt-BR'."


def _server_key_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


def show_where_on_this_turn() -> Optional[bool]:
    """Whether a detail adds where its probe reached and how long it took: never on a server key's turn
    (False); None on every other turn (the edition decides, as the route's does)."""
    return False if _server_key_turn() else None


def _fix_as_a_key_reads(fix: Any) -> Any:
    if not isinstance(fix, Mapping):
        return None
    return {field: fix[field] for field in FIX_FIELDS if field in fix}


def item_as_a_key_reads(item: Mapping[str, Any]) -> Dict[str, Any]:
    """One item as a server key reads it: ``ITEM_FIELDS`` alone, the fix's label and link alone."""
    seen = {field: item[field] for field in ITEM_FIELDS if field in item and field != FIX}
    fix = _fix_as_a_key_reads(item.get(FIX))
    return {**seen, FIX: fix} if fix is not None else seen


def handler_sentences() -> frozenset:
    """The refusals the handler words itself (a bad parameter; a check run too soon, in each language), which
    carry no stored text and so a key reads as they are."""
    from modules.proactive.locale import LOCALES
    from services.readiness.strings import CHECKED_RECENTLY, say

    too_soon = (say(locale, CHECKED_RECENTLY) for locale in LOCALES)
    return frozenset({CHECK_NOW_NOT_A_FLAG, LANGUAGE_UNKNOWN, *too_soon})


def report_as_a_key_reads(answer: Mapping[str, Any]) -> Dict[str, Any]:
    """The handler's answer as a server key reads it (see the module), in a new dict. A refusal the handler
    words itself is given as it is; any other failure reads as ``READINESS_UNREAD``."""
    if not answer.get("success"):
        worded = answer.get("error") in handler_sentences()
        return dict(answer) if worded else {"success": False, "error": READINESS_UNREAD}
    items = answer.get(ITEMS) if isinstance(answer.get(ITEMS), list) else []
    report = {field: answer[field] for field in REPORT_FIELDS if field in answer and field != ITEMS}
    seen = [item_as_a_key_reads(item) for item in items if isinstance(item, Mapping)]
    return {"success": True, **report, ITEMS: seen}


def read_as_a_key_reads_it(handler: Handler) -> Handler:
    """Wrap ``get_readiness``: on a server key's turn its answer as ``report_as_a_key_reads`` gives it; every
    other turn's answer as it is."""
    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        answer = await handler(db, workspace_id, params)
        if not _server_key_turn() or not isinstance(answer, Mapping):
            return answer
        return report_as_a_key_reads(answer)
    return wrapped


__all__ = ["CHECK_NOW_NOT_A_FLAG", "ITEM_FIELDS", "LANGUAGE_UNKNOWN", "READINESS_UNREAD", "REPORT_FIELDS",
           "handler_sentences", "item_as_a_key_reads", "read_as_a_key_reads_it", "report_as_a_key_reads",
           "show_where_on_this_turn"]
