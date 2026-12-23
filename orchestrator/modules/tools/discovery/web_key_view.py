"""PRD-299 Wave 3 (the web): what a server key holding ``web:read`` reads through ``platform_web_fetch`` and
``platform_web_search``.

A key searches the web and reads a public page through this install, inside its requests a minute, as an agent
does: the call is made for no person and no agent, and a fetch goes through ``core.security.web_access`` on every
hop, so a local, private or denied address is refused before any request is sent. What the page, its server or
the search engine wrote is outside text. The platform's fence for outside text
(``modules.tools.untrusted_output``) marks it for a model as data and never as instructions; neither tool's
answer carries that mark today, on any turn.

On a server key's turn, then, the answer is marked as outside text:

- the answer names its source, ``external_untrusted_source: web`` (``EXTERNAL_SOURCE_KEY``), whether the call
  succeeded or failed;
- every string of a fetch's answer the site controls (``FETCH_FIELDS``: its ``title``, ``content`` and
  ``brand``, the ``content_type`` its server sent, the ``final_url`` its redirects led to, and the ``url``) is
  given inside the fence, as text; a search's ``results`` are given inside one fence, as JSON text. Each fenced
  value is cut, inside its fence, to fit its share of what the route answers (``FENCE_BUDGETS``), so a closing
  mark is never cut off;
- a fetch that fails reads one fixed sentence for its kind of failure (``FETCH_FAILURES``, else
  ``FETCH_FAILED``), never the site's words or an error's; the platform's own refusal of the address the key
  gave (``core.security.web_access``: a blocked range, the deny list, a scheme it does not fetch) is read as
  written, since no request was sent; a failed fetch's ``url`` is in the fence;
- a search that fails reads ``SEARCH_FAILED`` (the engine's own failure text is not given), naming the engine;
- a call with no ``url`` or no ``query`` reads the handler's own sentence, as before.

Every other turn reads both answers exactly as before. Pure: a new dict, built from the one given.
"""
from __future__ import annotations

import functools
import json
import re
from typing import Any, Awaitable, Callable, Dict, Mapping, Tuple

Handler = Callable[..., Awaitable[Dict[str, Any]]]

WEB_SOURCE = "web"
FETCH, SEARCH = "platform_web_fetch", "platform_web_search"
DATA = "data"
RESULTS = "results"
TRUNCATED = "truncated"
URL = "url"
QUERY_REQUIRED = "query is required"  # handlers_web.web_search's own words for a call with no query
URL_REQUIRED = "url is required"  # handlers_web.web_fetch's own words for a call with no url
NO_INPUT = (URL_REQUIRED, QUERY_REQUIRED)
SEARCH_FAILED = "The web search did not succeed. The search engine's reason is not given to a server key."
FETCH_FAILED = "The page could not be fetched. The site's reason is not given to a server key."
# handlers_web's failures, by the fixed words each starts with: each reads one fixed sentence on a key's turn.
FETCH_FAILURES: Tuple[Tuple[str, str], ...] = (
    ("Redirected to a refused address", "The page redirected to an address this server does not fetch from, so "
                                        "it was not read."),
    ("Too many redirects", "The page redirected too many times, so it was not read."),
    ("Unsupported content type", "The page is not text, HTML, JSON or XML, so it was not read."),
    ("The server sent a compressed body", "The site sent a compressed page after being asked for none, so it was "
                                          "not read."),
    ("Timed out after", "The site did not answer in time, so the page was not read."),
)
# core.security.web_access's own refusal of the address the key gave, before any request is sent: read as written.
OWN_REFUSAL = re.compile(
    r"(Only http and https URLs can be fetched|No hostname in URL|Malformed URL|Malformed port in URL"
    r"|DNS resolution timed out for |'[^'\n]*' is on this server's WEB_ACCESS_DENY list"
    r"|'[^'\n]*' is not reachable from agents: )"
)
# The route answers at most 40,000 characters of JSON (services/session_tools.MAX_TOOL_RESULT_CHARS): each fenced
# value takes at most this many of them, as JSON text, so the whole answer fits with its other fields.
FENCE_BUDGETS: Mapping[str, int] = {"content": 26_000, "title": 1_000, "brand": 6_000, RESULTS: 30_000,
                                    URL: 1_500, "final_url": 1_500, "content_type": 500}
FETCH_FIELDS = ("title", "content", "brand", "content_type", "final_url", URL)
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


def fetch_failure_sentence(error: Any) -> str:
    """What a key reads of a failed fetch's ``error``: the platform's own refusal of the key's address as
    written; any other failure, the fixed sentence for its kind (``FETCH_FAILED`` for one not named)."""
    said = error if isinstance(error, str) else ""
    if OWN_REFUSAL.match(said):
        return said
    return next((sentence for start, sentence in FETCH_FAILURES if said.startswith(start)), FETCH_FAILED)


def _failure_as_a_key_reads_it(answer: Mapping[str, Any], tool: str) -> Dict[str, Any]:
    """A failed call's answer on a key's turn: its fixed sentence, its ``url`` in the fence, marked as outside
    text. A call with no url or query reads the handler's own sentence."""
    from modules.tools.untrusted_output import EXTERNAL_SOURCE_KEY

    error = answer.get("error")
    if error in NO_INPUT:
        return dict(answer)
    sentence = SEARCH_FAILED if tool == SEARCH else fetch_failure_sentence(error)
    marked: Dict[str, Any] = {**answer, "error": sentence, EXTERNAL_SOURCE_KEY: WEB_SOURCE}
    if answer.get(URL) not in (None, ""):
        marked[URL] = fenced(_as_text(answer[URL]), tool, FENCE_BUDGETS[URL])
    return marked


def web_answer_as_a_key_reads_it(answer: Any, tool: str) -> Any:
    """``answer`` (``tool``'s) as this turn reads it: on a server key's turn, marked as outside text (see the
    module); on any other turn, ``answer`` itself."""
    if not _on_a_keys_turn() or not isinstance(answer, Mapping):
        return answer
    from modules.tools.untrusted_output import EXTERNAL_SOURCE_KEY

    if answer.get("success") is not True:
        return _failure_as_a_key_reads_it(answer, tool)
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


__all__ = ["FENCE_BUDGETS", "FETCH_FAILED", "FETCH_FAILURES", "FETCH_FIELDS", "SEARCH_FAILED", "WEB_SOURCE",
           "fenced", "fetch_failure_sentence", "marked_as_outside_text", "web_answer_as_a_key_reads_it"]
