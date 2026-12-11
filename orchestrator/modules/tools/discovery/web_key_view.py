"""PRD-299 Wave 3 (the web): what a server key holding ``web:read`` reads through ``platform_web_fetch`` and
``platform_web_search``.

A key searches the web and reads a public page through this install, inside its requests a minute, as an agent
does: the call is made for no person and no agent, and a fetch goes through ``core.security.web_access`` on every
hop, so a local, private or denied address is refused before any request is sent. What the page or the search
engine wrote is outside text. The platform's fence for outside text (``modules.tools.untrusted_output``) marks
it for a model as data and never as instructions; neither tool's answer carries that mark today, on any turn.

On a server key's turn, then, the answer is marked as outside text:

- the answer names its source, ``external_untrusted_source: web`` (``EXTERNAL_SOURCE_KEY``);
- a fetch's ``title``, ``content`` and ``brand`` are each given inside the fence, as text; a search's ``results``
  are given inside one fence, as JSON text. Each fenced value is cut, inside its fence, to fit its share of what
  the route answers (``FENCE_BUDGETS``), so a closing mark is never cut off;
- a search that fails reads ``SEARCH_FAILED`` (the engine's own failure text is not given), naming the engine.

Every other turn reads both answers exactly as before. Pure: a new dict, built from the one given.
"""
from __future__ import annotations

import functools
import json
from typing import Any, Awaitable, Callable, Dict, Mapping, Tuple

Handler = Callable[..., Awaitable[Dict[str, Any]]]

WEB_SOURCE = "web"
FETCH, SEARCH = "platform_web_fetch", "platform_web_search"
DATA = "data"
RESULTS = "results"
TRUNCATED = "truncated"
QUERY_REQUIRED = "query is required"  # handlers_web.web_search's own words for a call with no query
SEARCH_FAILED = "The web search did not succeed. The search engine's reason is not given to a server key."
# The route answers at most 40,000 characters of JSON (services/session_tools.MAX_TOOL_RESULT_CHARS): each fenced
# value takes at most this many of them, as JSON text, so the whole answer fits with its other fields.
FENCE_BUDGETS: Mapping[str, int] = {"content": 28_000, "title": 1_000, "brand": 6_000, RESULTS: 30_000}
FETCH_FIELDS = ("title", "content", "brand")
# JSON escapes widen a text, so a fenced value is fitted again, a little shorter, at most this many times.
FIT_ATTEMPTS = 4
FIT_MARGIN = 0.95


def _on_a_keys_turn() -> bool:
    """The turn is a server key's (PRD-299)."""
    from core.security.surface import server_key_turn

    return server_key_turn()


def _encoded_length(text: str) -> int:
    """How long ``text`` is once the route writes it as a JSON string."""
    return len(json.dumps(text))


def fenced(text: str, tool: str, budget: int) -> str:
    """``text`` inside the platform's fence for outside text, cut inside the fence so that, written as a JSON
    string, it is at most ``budget`` characters long."""
    from modules.tools.untrusted_output import fence_external_tool_output

    marked = fence_external_tool_output(text, source=WEB_SOURCE, tool_name=tool, max_chars=budget)
    for _ in range(FIT_ATTEMPTS):
        encoded = _encoded_length(marked)
        if encoded <= budget:
            return marked
        shorter = int(len(marked) * budget * FIT_MARGIN / encoded)
        marked = fence_external_tool_output(text, source=WEB_SOURCE, tool_name=tool, max_chars=shorter)
    return marked


def _as_text(value: Any) -> str:
    """A field's value as the text the fence holds: a string as it is, anything else as JSON."""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)


def _fenced_field(value: Any, tool: str, field: str) -> Tuple[str, bool]:
    """(the field's value in its fence, whether the fence cut it)."""
    from modules.tools.untrusted_output import fence_external_tool_output

    text = _as_text(value)
    marked = fenced(text, tool, FENCE_BUDGETS[field])
    return marked, marked != fence_external_tool_output(text, source=WEB_SOURCE, tool_name=tool)


def _marked_data(data: Mapping[str, Any], tool: str, fields: tuple) -> Dict[str, Any]:
    """``data`` with each of ``fields`` it holds in the fence; ``truncated`` says so when a fence cut one."""
    marked: Dict[str, Any] = dict(data)
    cut = False
    for field in fields:
        if field in data and data[field] not in (None, ""):
            marked[field], was_cut = _fenced_field(data[field], tool, field)
            cut = cut or was_cut
    if cut and TRUNCATED in data:
        marked[TRUNCATED] = True
    return marked


def web_answer_as_a_key_reads_it(answer: Any, tool: str) -> Any:
    """``answer`` (``tool``'s) as this turn reads it: on a server key's turn, marked as outside text (see the
    module); on any other turn, ``answer`` itself."""
    if not _on_a_keys_turn() or not isinstance(answer, Mapping):
        return answer
    from modules.tools.untrusted_output import EXTERNAL_SOURCE_KEY

    if answer.get("success") is not True:
        if tool == SEARCH and answer.get("error") not in (None, QUERY_REQUIRED):
            return {**answer, "error": SEARCH_FAILED}
        return answer
    data = answer.get(DATA)
    if not isinstance(data, Mapping) or data.get("available") is False:
        return answer
    fields = FETCH_FIELDS if tool == FETCH else (RESULTS,)
    return {**answer, DATA: _marked_data(data, tool, fields), EXTERNAL_SOURCE_KEY: WEB_SOURCE}


def marked_as_outside_text(tool: str) -> Callable[[Handler], Handler]:
    """Wrap ``tool``'s handler so its answer is read by ``web_answer_as_a_key_reads_it``."""
    def wrap(handler: Handler) -> Handler:
        @functools.wraps(handler)
        async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
            return web_answer_as_a_key_reads_it(await handler(db, workspace_id, params), tool)
        return wrapped
    return wrap


__all__ = ["FENCE_BUDGETS", "SEARCH_FAILED", "WEB_SOURCE", "fenced", "marked_as_outside_text",
           "web_answer_as_a_key_reads_it"]
