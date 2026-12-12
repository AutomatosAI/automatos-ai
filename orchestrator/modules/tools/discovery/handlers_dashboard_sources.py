"""platform_list_dashboard_sources for PlatformActionExecutor (PRD-300 §5.9, US-113): what a feed can read.

A manager's tool; the dashboards service refuses anyone else (``trial.dashboard_sources``, ``access.check_manager``),
and the caller is the person the server says the call is made for (``handlers_dashboards.driving_caller``).

* With no ``app``: the service's listing: core's named reads the person may use (with their outlines), the record
  types of the modules on in the workspace, the connected apps and whether tool feeds can run here, as many whole
  entries as fit what a chat turn keeps of one answer, with the ``offset`` that reads on
  (``dashboard_sources_overview``).
* With ``app``: that app's read actions only, each with its input and output schema from the action cache. An app
  can have hundreds of actions with large schemas, so the answer is kept to a size a model can hold: ``search``
  keeps the actions whose names (after the app's own name) hold every word it gives, or the one action it names
  whole; at most ``ACTIONS_PER_CALL`` are listed from ``offset``, and a schema over ``SCHEMA_MAX_CHARS`` characters
  is given as its outline (``outline_of_core_structure``: names and types; a schema is the provider's catalogue,
  never an answer). The answer says in a sentence what was cut and how to narrow it.
* That answer reaches the model whole (12 Dec 2026: an app's listing was cut from 5,597 tokens to the 2,000 a chat
  turn keeps of one answer, part-way through an action). When it would not fit (``fitted_answers.fits``), the
  actions are listed without their schemas, as many whole entries (name, label, what it does) as fit, with the
  offset that reads on and a sentence that says how to see one action's schemas: ``search`` with its name. One
  action that does not fit with its schemas gets its output schema as an outline, then both as outlines, or, if
  even those do not fit, is listed without them, with a sentence that says so.

Nothing here asks the app: the names and schemas come from the action cache.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from modules.tools.discovery.dashboard_sources_overview import fitted_sources
from modules.tools.discovery.fitted_answers import BAD_OFFSET, Answer, Window, fitted_page, offset_of
from modules.tools.discovery.handlers_dashboards import answered_off_loop, driving_caller, refusal, switched_off
from services.dashboards.access import check_manager
from services.dashboards.feeds.connected import app_labels, connected_apps, read_action_names
from services.dashboards.feeds.errors import FeedRefused
from services.dashboards.feeds.read_rule import own_words
from services.dashboards.feeds.sources import app_actions
from services.dashboards.shapes.outline import outline_of_core_structure
from services.dashboards.trial import dashboard_sources
from services.module_host.module_pages import UNFIT, PageProblem

ACTIONS_PER_CALL = 25        # the most actions of one app answered in one call
SCHEMA_MAX_CHARS = 4000      # a schema longer than this, as JSON, is given as its outline
SCHEMA_KEYS = ("input", "output")
OUTPUT_KEY = "output"
BRIEF_KEYS = ("action", "label", "what")
OUTLINE_KEY = "outline"
SEARCH_SPLIT = re.compile(r"[\s_\-]+")

NOT_LISTED = "The sources could not be listed just now. Try again in a moment."
SCHEMAS_LEFT_OUT = ("The actions are listed without their input and output schemas, so that the list fits in one "
                    "answer. To see one action's schemas, call again with this app and search set to that action's "
                    "whole name, such as \"{example}\".")
ONE_OUTPUT_OUTLINED = ("The output schema of {action} is given as its outline, names and types without descriptions, so "
                       "that the answer fits in one answer.")
ONE_OUTLINED = ("The schemas of {action} are given as their outlines, names and types without descriptions, so that "
                "they fit in one answer.")
ONE_LEFT_OUT = ("The schemas of {action} are too long to show in one answer, even as outlines. Try a feed with "
                "platform_try_dashboard_feed to see the outline of what the action really answers.")
ACTION_TOO_LONG = "This action's entry is too long to show in one answer, so it is left out."
READ_ACTIONS_ON = ("More read actions of this app match: call platform_list_dashboard_sources again with this app, the "
                   "same search and offset {next_offset} for the next ones, or give search with words of the "
                   "action's name, such as \"list orders\", to narrow them.")
NO_READ_ACTIONS = ("{label} has no action a feed may run: none of its cached actions begins with a read word and "
                   "is not marked as one that changes something, or each one is held back from agents on this "
                   "install.")
NONE_MATCH = ("None of the read actions of {label} has every word of the search in its name. Search with fewer or "
              "other words, or leave search out to list them.")
SCHEMAS_CUT = ("{count} schemas were over {most} characters, so each is given as its outline: names and types, "
               "without descriptions. Try a feed with platform_try_dashboard_feed to see the outline of what the "
               "action really answers.")


def search_words(search: Optional[str]) -> Tuple[str, ...]:
    """The words of ``search``, upper-cased as action names are, split at spaces, underscores and hyphens."""
    if not search:
        return ()
    return tuple(word for word in SEARCH_SPLIT.split(search.upper()) if word)


def own_part(name: str, app: str) -> str:
    """An action's name without its app's name in front (``SHOP_LIST_ORDERS`` of ``SHOP``: ``LIST_ORDERS``), so a
    search reads the action's own words. The app is taken off as the read rule takes it off (``own_words``)."""
    return "_".join(own_words(name, app)).upper()


def matching(names: Sequence[str], words: Sequence[str], app: str = "") -> List[str]:
    """The names whose own part (``own_part``) holds every word, in their order; all of them when there is no
    word."""
    return [name for name in names if all(word in own_part(name, app) for word in words)]


def _schema_size(schema: Any) -> int:
    """How many characters ``schema`` takes as JSON."""
    return len(json.dumps(schema, default=str))


def fitted(actions: Sequence[Mapping[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    """The actions with each schema over ``SCHEMA_MAX_CHARS`` given as ``{"outline": ...}``, and how many were cut.
    New dicts; the listing given is left as it was."""
    cut = 0
    listed: List[Dict[str, Any]] = []
    for action in actions:
        entry = dict(action)
        for key in SCHEMA_KEYS:
            if _schema_size(entry.get(key)) > SCHEMA_MAX_CHARS:
                entry[key] = {OUTLINE_KEY: outline_of_core_structure(entry.get(key))}
                cut += 1
        listed.append(entry)
    return listed, cut


def _cut_sentences(label: str, searched: bool, matched: int, schemas_cut: int) -> List[str]:
    """What was cut from the answer and how to narrow it, as sentences (none when nothing was cut). Which offset
    reads the next actions is the answer's ``read_on`` (``fitted_listing``)."""
    said = []
    if matched == 0:
        said.append((NONE_MATCH if searched else NO_READ_ACTIONS).format(label=label))
    if schemas_cut:
        said.append(SCHEMAS_CUT.format(count=schemas_cut, most=SCHEMA_MAX_CHARS))
    return said


def matched_names(names: Sequence[str], search: Optional[str], app: str) -> List[str]:
    """The one action ``search`` names whole (``SHOP_LIST_ORDERS``), else the names that hold every word of it."""
    whole = (search or "").strip().upper()
    if whole in names:
        return [whole]
    return matching(names, search_words(search), app)


def app_listing(db: Session, workspace_id: UUID, app: str, search: Optional[str], offset: int = 0) -> Dict[str, Any]:
    """One connected app's read actions that match ``search``, at most ``ACTIONS_PER_CALL`` from ``offset``, each
    schema fitted. ``FeedRefused`` for an app the workspace has not connected."""
    connected = connected_apps(db, workspace_id)
    readable = read_action_names(db, (app,) if app in connected else ())
    matched = matched_names(readable.get(app, []), search, app)
    window = matched[offset:offset + ACTIONS_PER_CALL]
    listing = app_actions(db, app, {app: window} if app in readable else {}, app_labels(db, (app,)))
    actions, schemas_cut = fitted(listing["actions"])
    return {"app": listing["app"], "label": listing["label"], "actions": actions, "matching": len(matched),
            "cut": _cut_sentences(listing["label"], bool(search_words(search)), len(matched), schemas_cut)}


def _outlined(schema: Any) -> Dict[str, Any]:
    """A schema as its outline; one already given as its outline stays as it is."""
    if isinstance(schema, Mapping) and set(schema) == {OUTLINE_KEY}:
        return dict(schema)
    return {OUTLINE_KEY: outline_of_core_structure(schema)}


def _brief(action: Mapping[str, Any]) -> Dict[str, Any]:
    """An action's entry without its schemas: its name, label and what it does."""
    return {key: action[key] for key in BRIEF_KEYS if key in action}


def _too_long(entry: Any) -> Dict[str, Any]:
    return {"action": entry.get("action") if isinstance(entry, Mapping) else None, "too_long": ACTION_TOO_LONG}


def _paged(listing: Mapping[str, Any], entries: List[Dict[str, Any]], cut: List[str], offset: int) -> Answer:
    """The listing with ``entries``, as many whole ones as fit from ``offset`` of all that match."""
    def build(shown: List[Any], paging: Answer) -> Answer:
        return {"success": True, "app": {**listing, "actions": shown, "cut": cut}, **paging}

    return fitted_page(build, Window(entries, offset, listing["matching"]), READ_ACTIONS_ON, _too_long)


def _one_action(listing: Mapping[str, Any], offset: int) -> Answer:
    """One action that does not fit with its schemas: its output as an outline, else both as outlines, else neither
    (the first that fits); each says so."""
    action = listing["actions"][0]
    output_outlined = {**action, OUTPUT_KEY: _outlined(action.get(OUTPUT_KEY))}
    outlined = {**action, **{key: _outlined(action.get(key)) for key in SCHEMA_KEYS}}
    forms = ((output_outlined, ONE_OUTPUT_OUTLINED), (outlined, ONE_OUTLINED), (_brief(action), ONE_LEFT_OUT))
    answer: Answer = {}
    for entry, said in forms:
        answer = _paged(listing, [entry], [*listing["cut"], said.format(action=action.get("action"))], offset)
        if answer["app"]["actions"] == [entry]:
            break
    return answer


def fitted_listing(listing: Mapping[str, Any], offset: int) -> Answer:
    """The app's listing as it reaches the model whole (module docstring): every action of the window with its
    schemas when they all fit, else one action's schemas outlined, else the actions without their schemas."""
    actions = list(listing["actions"])
    whole = _paged(listing, actions, list(listing["cut"]), offset)
    if whole["app"]["actions"] == actions:
        return whole
    if len(actions) == 1:
        return _one_action(listing, offset)
    cut = [SCHEMAS_LEFT_OUT.format(example=actions[0].get("action"))]
    return _paged(listing, [_brief(action) for action in actions], cut, offset)


def _text(params: Mapping[str, Any], name: str) -> Optional[str]:
    value = params.get(name)
    return value.strip() if isinstance(value, str) and value.strip() else None


def _sources(db: Session, workspace_id: UUID, params: Mapping[str, Any]) -> Dict[str, Any]:
    """The listing, synchronously (module docstring). Raises ``PageProblem`` for a refusal."""
    caller = driving_caller(db, workspace_id, params)
    check_manager(caller)
    offset = offset_of(params)
    if offset is None:
        return refusal(BAD_OFFSET)
    app = _text(params, "app")
    if app is None:
        return fitted_sources(dashboard_sources(db, caller, None), offset)
    try:
        listing = app_listing(db, workspace_id, app.upper(), _text(params, "search"), offset)
    except FeedRefused as refused:
        raise PageProblem(UNFIT, refused.message) from None
    return fitted_listing(listing, offset)


async def list_dashboard_sources_tool(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """platform_list_dashboard_sources: what a dashboard's feeds can read (module docstring)."""
    return switched_off() or await answered_off_loop(_sources, NOT_LISTED, db, workspace_id, params)


__all__ = [
    "ACTIONS_PER_CALL", "SCHEMA_MAX_CHARS", "app_listing", "fitted", "fitted_listing", "list_dashboard_sources_tool",
    "matched_names", "matching", "own_part", "search_words",
]
