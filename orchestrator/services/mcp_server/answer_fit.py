"""PRD-299: a server key's answer is one the route can write whole.

``POST /api/v1/mcp`` writes at most ``MAX_TOOL_RESULT_CHARS`` characters of an answer and cuts a
longer text wherever that falls (``services/session_tools_rpc.py``). A ticket session's model reads
the cut text and carries on. A key's client parses its answer, and JSON cut part-way is a text no
client can read, written as a success. So a key's answer that is too long is made to fit before it
is written (``runner.run_tool``):

- its lists are shortened from the end, the longest first, until the text fits. A list is answered
  newest or best first, so the rows left out are the oldest or the weakest. ``shortened`` in the
  answer says, list by list, how many rows are listed and of how many, and how to read the rest (a
  smaller limit would only answer fewer of the same rows);
- an answer no shortening fits (one long text, a bare list, or one that already holds a ``shortened``
  of its own) is not shown. The call is answered as a failure that says how long its answer was, and
  that the call itself ran.

The length measured is the text the route writes (``session_tools_rpc.written_text``), so nothing
here guesses at its rendering. ``find_action`` fits its own answer, with a note about its matches
(``runner._fitted``), and the approval reads bound theirs (``approval_views``): both are under the
bound when they get here, and are returned as they are.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, Mapping, Optional

from services.session_tools import MAX_TOOL_RESULT_CHARS
from services.session_tools_rpc import written_text

logger = logging.getLogger(__name__)

BODY = "result"  # where the route finds the body of an answer that carries one (``written_text``)
SHORTENED = "shortened"
SHORTENED_NOTE = ("This answer was too long for one reply, so each list named here ends early. To read the "
                  "rest, ask again with a narrower filter or for the next page (an offset), or call an action "
                  "that lists those records a page at a time.")
TOO_LONG = ("The call ran, and its answer is too long for one reply: {chars:,} characters, "
            "and a reply holds {bound:,}.")
TOO_LONG_HINT = ("Ask a read again for less: a smaller limit, a narrower filter, or one record at a time. "
                 "Do not repeat a call that changes something: read what it made.")


def fits(result: Dict[str, Any]) -> bool:
    """Whether the route writes ``result`` whole. A failure's text is the route's own to bound."""
    return not result.get("success") or len(written_text(result)) <= MAX_TOOL_RESULT_CHARS


def fitted(result: Dict[str, Any]) -> Dict[str, Any]:
    """``result`` as the route can write it whole: itself when it fits, else with its lists shortened
    (``shortened`` says by how much), else a failure that says how long the answer was."""
    if fits(result):
        return result
    body = _body(result)
    shortened = _shortened(result, body) if body is not None else None
    if shortened is not None:
        return shortened
    chars = len(written_text(result))
    logger.warning("[mcp-server] %s answered %d characters and no list of it could be shortened to fit",
                   result.get("tool") or "a call", chars)
    return {"success": False, "error": TOO_LONG.format(chars=chars, bound=MAX_TOOL_RESULT_CHARS),
            "hint": TOO_LONG_HINT, **({"tool": result["tool"]} if "tool" in result else {})}


def _body(result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """What the route writes of ``result`` when that is an object: its ``result`` where it carries one,
    else itself. None when the route writes a bare list or a text, which can hold no note."""
    if BODY not in result:
        return result
    return result[BODY] if isinstance(result[BODY], dict) else None


def _shortened(result: Dict[str, Any], body: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """``result`` with ``body``'s lists ending early enough for the text to fit, or None when none does.
    The longest list is shortened first; one that cannot be made short enough keeps its first row, and
    the next longest is shortened as well. A body that holds a ``shortened`` of its own is left alone:
    the note would replace it, or be replaced by it."""
    if SHORTENED in body:
        return None
    by_length = sorted((key for key, value in body.items() if isinstance(value, list) and len(value) > 1),
                       key=lambda key: len(json.dumps(body[key], default=str)), reverse=True)
    kept: Dict[str, int] = {}
    for key in by_length:
        most = _most_rows_that_fit(result, body, kept, key)
        kept = {**kept, key: max(most, 1)}
        if most:
            return _with(result, _ending_early(body, kept))
    return None


def _most_rows_that_fit(result: Dict[str, Any], body: Dict[str, Any], kept: Mapping[str, int], key: str) -> int:
    """The most first rows of ``body[key]`` the answer can hold and still fit, the lists in ``kept``
    ending where they do; 0 when it does not fit with one. Fewer rows are never a longer text."""
    none, most = 0, len(body[key]) - 1
    while none < most:
        rows = (none + most + 1) // 2
        if fits(_with(result, _ending_early(body, {**kept, key: rows}))):
            none = rows
        else:
            most = rows - 1
    return none


def _ending_early(body: Dict[str, Any], kept: Mapping[str, int]) -> Dict[str, Any]:
    """``body`` with each list in ``kept`` holding its first rows only, and ``shortened`` saying so first."""
    lists = {key: {"listed": rows, "of": len(body[key])} for key, rows in kept.items()}
    return {SHORTENED: {"note": SHORTENED_NOTE, "lists": lists}, **body,
            **{key: body[key][:rows] for key, rows in kept.items()}}


def _with(result: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    """``result`` carrying ``body`` where it carried its own."""
    return {**result, BODY: body} if BODY in result else body


__all__ = ["SHORTENED", "SHORTENED_NOTE", "TOO_LONG", "TOO_LONG_HINT", "fits", "fitted"]
