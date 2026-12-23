"""platform_list_dashboard_sources for PlatformActionExecutor (PRD-300 §5.9, US-113): what a feed can read.

A manager's tool; the dashboards service refuses anyone else (``trial.dashboard_sources``, ``access.check_manager``),
and the caller is the person the server says the call is made for (``handlers_dashboards.driving_caller``).

* With no ``app``: the service's listing: core's named reads the person may use (with their outlines), the record
  types of the modules on in the workspace, the connected apps and whether tool feeds can run here, as many whole
  entries as fit what a chat turn keeps of one answer, with the ``offset`` that reads on
  (``dashboard_sources_overview``).
* With ``app``: that app's read actions only, each with the parameters it takes (``input``) and what it answers as
  the paths a shape takes (``output``, ``feeds.action_fields``), from the action cache. An app
  can have hundreds of actions, so the answer is kept to a size a model can hold: ``search``
  names one action whole, or finds actions by the words of their names, display names and descriptions, singular or
  plural, those that match every word first (``dashboard_source_search``, 14 Dec 2026); a search that matches
  nothing answers every read action with a sentence that says so (``about_search``, on every page), never an
  empty list. At most
  ``ACTIONS_PER_CALL`` are listed from ``offset``, each with its description as one short line (``short_what``;
  the action a search names whole keeps its own). The answer says in a sentence what was cut and how to narrow
  it, and how ``output``'s paths go into a shape (``ABOUT_FIELDS``).
* That answer reaches the model whole (12 Dec 2026: an app's listing was cut from 5,597 tokens to the 2,000 a chat
  turn keeps of one answer, part-way through an action). When it would not fit (``fitted_answers.fits``), the
  actions are listed without ``input`` and ``output``, as many whole entries (name, label, what it does) as fit,
  with the offset that reads on and a sentence that says how to see one action's: ``search`` with its name. One
  action that does not fit has its descriptions shortened and its furthest paths left out, step by step
  (``action_fields.LIMITS``), or, if even that does not fit, is listed without them; each says so.
* With ``datasource`` (while live telemetry is on): that telemetry datasource's outline, how to write and bind its
  feed first, then its metric names as many whole as fit, with the offset that reads on
  (``dashboard_source_datasource``, 15 Dec 2026). No label value is ever in it. Since 23 Dec 2026 reading it asks
  the datasource as a trial does: it counts against the hour's trials with its audit row, and a server key needs
  ``dashboards:write``.

The names and schemas come from the action cache. The one call to the app is a parameter's choices: when the search
names one action whole and it takes a parameter with declared choices (a GA4 property), the app's own listing is read
once, as a trial, and its things' ids and names join the listing (``dashboard_source_choices``, 22 Dec 2026).
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence
from uuid import UUID

from sqlalchemy.orm import Session

from modules.tools.discovery.dashboard_source_choices import fewer_choices, may_read_choices, with_choices
from modules.tools.discovery.dashboard_source_datasource import datasource_answer
from modules.tools.discovery.dashboard_source_search import ActionText, Found, found, search_words, short_what
from modules.tools.discovery.dashboard_sources_overview import fitted_sources
from modules.tools.discovery.fitted_answers import BAD_OFFSET, Answer, Window, fitted_page, offset_of
from modules.tools.discovery.handlers_dashboards import answered_off_loop, driving_caller, refusal, switched_off
from services.dashboards.access import check_manager
from services.dashboards.feeds.action_fields import LIMITS, tightened
from services.dashboards.feeds.connected import app_labels, connected_apps, described_read_actions
from services.dashboards.feeds.errors import FeedRefused
from services.dashboards.feeds.sources import app_actions
from services.dashboards.trial import OUTLINE_NEEDS_WRITE, dashboard_sources, datasource_id_of, outline_read_admitted
from services.module_host.module_pages import UNFIT, PageCaller, PageProblem

ACTIONS_PER_CALL = 25        # the most actions of one app answered in one call
BRIEF_KEYS = ("action", "label", "what")
WHAT_KEY = "what"
ABOUT_SEARCH_KEY, ABOUT_FIELDS_KEY = "about_search", "about_fields"
LISTED_KEY, OFFSET_KEY, CALLER_KEY = "_listed", "_offset", "_caller"

NOT_LISTED = "The sources could not be listed just now. Try again in a moment."
ABOUT_FIELDS = ("input is what the action takes as a feed's params. output is what it answers, ready for a shape: a key "
                "of output.rows is the shape's rows, and the paths under it are its fields, read from one row (/0/ is "
                "the first item of a list inside the row). output.fields are outside any list, for a value shape.")
SCHEMAS_LEFT_OUT = ("The actions are listed without what each takes and answers, so that the list fits in one answer. To "
                    "see one action's parameters and fields, call again with this app and search set to that action's "
                    "whole name, such as \"{example}\".")
ONE_TIGHTENED = ("The parameters and fields of {action} are shortened to fit in one answer: some descriptions are cut, "
                 "and output.fields_left_out counts the paths not shown. A trial's answer_outline shows what the "
                 "action really answers.")
ONE_LEFT_OUT = ("The parameters and fields of {action} are too long to show in one answer. Try a feed with "
                "platform_try_dashboard_feed to see the outline of what the action really answers.")
ACTION_TOO_LONG = "This action's entry is too long to show in one answer, so it is left out."
READ_ACTIONS_ON = ("More read actions of this app match: call platform_list_dashboard_sources again with this app, the "
                   "same search and offset {next_offset} for the next ones, or give search with words of the "
                   "action's name, such as \"list orders\", to narrow them.")
NO_READ_ACTIONS = ("{label} has no action a feed may run: none of its cached actions both reads (its name begins "
                   "with a read word, or the provider marks it read-only) and is not marked as one that changes "
                   "something, or each one is held back from agents on this install.")
NOTHING_MATCHED = ("Nothing in the names, display names or descriptions of {label}'s read actions matched the search, "
                   "so these are all of its read actions: read what each one does to choose. A search that matches "
                   "nothing never means the app cannot read it.")
SOME_MATCH = "The first {every} of these match every word of the search; the rest match some of its words."
NONE_MATCH_EVERY = "None of these matches every word of the search; each matches some of its words, most first."


def about_search(label: str, hits: Found) -> Dict[str, str]:
    """``{"about_search": sentence}`` when the answer must say what the search found: nothing matched, so these are
    all the read actions; or only some of them match every word. Empty otherwise. It rides on every page, beside
    the actions in whichever form they fit."""
    if not hits.names or hits.every == len(hits.names):
        return {}
    if hits.everything:
        return {ABOUT_SEARCH_KEY: NOTHING_MATCHED.format(label=label)}
    return {ABOUT_SEARCH_KEY: SOME_MATCH.format(every=hits.every) if hits.every else NONE_MATCH_EVERY}


def named_whole(texts: Sequence[ActionText], search: Optional[str]) -> Optional[str]:
    """The one action ``search`` names whole (``SHOP_LIST_ORDERS``), or None."""
    whole = (search or "").strip().upper()
    return whole if whole in {text.name for text in texts} else None


def searched(texts: Sequence[ActionText], search: Optional[str], app: str) -> Found:
    """The one action ``search`` names whole, else what its words find (``dashboard_source_search.found``)."""
    whole = named_whole(texts, search)
    if whole is not None:
        return Found(names=(whole,), every=1)
    return found(texts, search_words(search), app)


def _short(action: Mapping[str, Any]) -> Dict[str, Any]:
    """An action's entry with its description as one short line (``short_what``); a new dict."""
    return {**action, WHAT_KEY: short_what(action[WHAT_KEY])} if WHAT_KEY in action else dict(action)


def in_window_order(actions: Sequence[Mapping[str, Any]], window: Sequence[str]) -> List[Mapping[str, Any]]:
    """``actions`` (as the action cache gives them, in name order) put back in the ``window``'s order, the search's
    rank, so what is shown and paged is in the order the page counts. A name with no row is left out."""
    by_name = {action.get("action"): action for action in actions}
    return [by_name[name] for name in window if name in by_name]


def app_listing(db: Session, workspace_id: UUID, app: str, search: Optional[str], offset: int = 0) -> Dict[str, Any]:
    """One connected app's read actions that ``search`` finds, at most ``ACTIONS_PER_CALL`` from ``offset``,
    each, unless the search names it whole, with its description as one short line. ``FeedRefused`` for an app
    the workspace has not connected."""
    is_connected = app in connected_apps(db, workspace_id)
    texts = [ActionText(*row) for row in described_read_actions(db, app)] if is_connected else []
    hits = searched(texts, search, app)
    window = list(hits.names[offset:offset + ACTIONS_PER_CALL])
    listing = app_actions(db, app, {app: window} if is_connected else {}, app_labels(db, (app,)))
    actions = [dict(action) for action in in_window_order(listing["actions"], window)]
    if named_whole(texts, search) is None:
        actions = [_short(action) for action in actions]
    return {"app": listing["app"], "label": listing["label"], "actions": actions, "matching": len(hits.names),
            **about_search(listing["label"], hits),
            "cut": [] if hits.names else [NO_READ_ACTIONS.format(label=listing["label"])]}


def _brief(action: Mapping[str, Any]) -> Dict[str, Any]:
    """An action's entry alone: its name, label and what it does."""
    return {key: action[key] for key in BRIEF_KEYS if key in action}


def _too_long(entry: Any) -> Dict[str, Any]:
    return {"action": entry.get("action") if isinstance(entry, Mapping) else None, "too_long": ACTION_TOO_LONG}


def _paged(listing: Mapping[str, Any], entries: List[Dict[str, Any]], cut: List[str], offset: int) -> Answer:
    """The listing with ``entries``, as many whole ones as fit from ``offset`` of all that match, and how their
    paths go into a shape when they have any."""
    about = {ABOUT_FIELDS_KEY: ABOUT_FIELDS} if any("output" in entry for entry in entries) else {}

    def build(shown: List[Any], paging: Answer) -> Answer:
        return {"success": True, "app": {**listing, "actions": shown, "cut": cut, **about}, **paging}

    return fitted_page(build, Window(entries, offset, listing["matching"]), READ_ACTIONS_ON, _too_long)


def _one_action(listing: Mapping[str, Any], offset: int) -> Answer:
    """One action that does not fit as it is: shortened a step at a time, else its name and description alone (the
    first that fits); each says so."""
    action = listing["actions"][0]
    forms = (*((tightened(action, limits), ONE_TIGHTENED) for limits in LIMITS[1:]), (_brief(action), ONE_LEFT_OUT))
    answer: Answer = {}
    for entry, said in forms:
        answer = _paged(listing, [entry], [*listing["cut"], said.format(action=action.get("action"))], offset)
        if answer["app"]["actions"] == [entry]:
            break
    return answer


def fitted_listing(listing: Mapping[str, Any], offset: int) -> Answer:
    """The app's listing as it reaches the model whole (module docstring): every action of the window with what it
    takes and answers when they all fit, else one action shortened, else the actions without them."""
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


def _datasource_outline(db: Session, workspace_id: UUID, caller: PageCaller, datasource: str,
                        offset: int) -> Dict[str, Any]:
    """A datasource's outline, read now as a trial (``trial.outline_read_admitted``, committed before the datasource
    is asked): refused while live telemetry is off, to an agent not granted the datasource, and to a server key
    whose scopes do not let it try a feed (``trial.OUTLINE_NEEDS_WRITE``)."""
    from config import config
    from services.dashboards.telemetry.agent_datasources import (
        AGENT_DATASOURCE_DENIED_GENERIC,
        agent_id_can_use_datasource,
        calling_agent_id_of,
    )
    from services.dashboards.telemetry.datasources import TELEMETRY_OFF, datasource_metadata_sync

    if not config.DASHBOARD_TELEMETRY_ENABLED:
        raise PageProblem(UNFIT, TELEMETRY_OFF)
    if not may_read_choices():
        raise PageProblem(UNFIT, OUTLINE_NEEDS_WRITE)
    datasource = datasource_id_of(datasource)
    agent_id = calling_agent_id_of(caller)
    if not agent_id_can_use_datasource(db, workspace_id, agent_id, datasource):
        raise PageProblem(UNFIT, AGENT_DATASOURCE_DENIED_GENERIC)
    outline_read_admitted(db, caller, datasource)
    return datasource_answer(datasource_metadata_sync(db, workspace_id, datasource), offset)


def _sources(db: Session, workspace_id: UUID, params: Mapping[str, Any]) -> Dict[str, Any]:
    """The listing, synchronously (module docstring). Raises ``PageProblem`` for a refusal. An app's listing is
    answered before it is fitted, under ``LISTED_KEY`` with its offset and caller, so its choices can be read."""
    caller = driving_caller(db, workspace_id, params)
    check_manager(caller)
    offset = offset_of(params)
    if offset is None:
        return refusal(BAD_OFFSET)
    app = _text(params, "app")
    datasource = _text(params, "datasource")
    if datasource is not None:
        return _datasource_outline(db, workspace_id, caller, datasource, offset)
    if app is None:
        return fitted_sources(dashboard_sources(db, caller, None), offset)
    try:
        listing = app_listing(db, workspace_id, app.upper(), _text(params, "search"), offset)
    except FeedRefused as refused:
        raise PageProblem(UNFIT, refused.message) from None
    return {LISTED_KEY: listing, OFFSET_KEY: offset, CALLER_KEY: caller}


def _keeps_its_input(answer: Mapping[str, Any]) -> bool:
    """Whether a fitted answer of one action still holds what the action takes."""
    actions = (answer.get("app") or {}).get("actions") or []
    return len(actions) != 1 or "input" in actions[0]


def fitted_with_choices(listing: Mapping[str, Any], offset: int) -> Answer:
    """``fitted_listing``, with the choices made fewer, then left out, while they push the action's parameters out
    of the answer (``dashboard_source_choices.fewer_choices``)."""
    answer = fitted_listing(listing, offset)
    for fewer in fewer_choices(listing):
        if _keeps_its_input(answer):
            break
        answer = fitted_listing(fewer, offset)
    return answer


async def list_dashboard_sources_tool(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """platform_list_dashboard_sources: what a dashboard's feeds can read (module docstring)."""
    off = switched_off()
    if off is not None:
        return off
    answer = await answered_off_loop(_sources, NOT_LISTED, db, workspace_id, params)
    if LISTED_KEY not in answer:
        return answer
    listing = await with_choices(answer[LISTED_KEY], answer[CALLER_KEY], db)
    return await answered_off_loop(fitted_with_choices, NOT_LISTED, listing, answer[OFFSET_KEY])


__all__ = [
    "ACTIONS_PER_CALL", "app_listing", "fitted_listing", "fitted_with_choices", "list_dashboard_sources_tool",
    "about_search", "in_window_order", "named_whole", "searched",
]
