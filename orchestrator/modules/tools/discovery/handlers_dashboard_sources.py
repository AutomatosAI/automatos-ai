"""platform_list_dashboard_sources for PlatformActionExecutor (PRD-300 §5.9, US-113): what a feed can read.

A manager's tool; the dashboards service refuses anyone else (``trial.dashboard_sources``, ``access.check_manager``),
and the caller is the person the server says the call is made for (``handlers_dashboards.driving_caller``).

* With no ``app``: the service's listing as it is: core's named reads the person may use (with their outlines), the
  record types of the modules on in the workspace, the connected apps and whether tool feeds can run here.
* With ``app``: that app's read actions only, each with its input and output schema from the action cache. An app
  can have hundreds of actions with large schemas, so the answer is kept to a size a model can hold: ``search``
  keeps the actions whose names (after the app's own name) hold every word it gives, at most ``ACTIONS_PER_CALL`` are listed, and a schema
  over ``SCHEMA_MAX_CHARS`` characters is given as its outline (``outline_of_core_structure``: names and types; a schema is the provider's
  catalogue, never an answer). The answer says
  in a sentence what was cut and how to narrow it.

Nothing here asks the app: the names and schemas come from the action cache.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from modules.tools.discovery.handlers_dashboards import answered_off_loop, driving_caller, switched_off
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
OUTLINE_KEY = "outline"
SEARCH_SPLIT = re.compile(r"[\s_\-]+")

NOT_LISTED = "The sources could not be listed just now. Try again in a moment."
ACTIONS_CUT = ("Only the first {listed} of the {matching} read actions of {label} that match are listed. Give search "
               "with words of the action's name, such as \"list orders\", to narrow them.")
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


def _cut_sentences(label: str, searched: bool, matched: int, listed: int, schemas_cut: int) -> List[str]:
    """What was cut from the answer and how to narrow it, as sentences (none when nothing was cut)."""
    said = []
    if matched == 0:
        said.append((NONE_MATCH if searched else NO_READ_ACTIONS).format(label=label))
    if listed < matched:
        said.append(ACTIONS_CUT.format(listed=listed, matching=matched, label=label))
    if schemas_cut:
        said.append(SCHEMAS_CUT.format(count=schemas_cut, most=SCHEMA_MAX_CHARS))
    return said


def app_listing(db: Session, workspace_id: UUID, app: str, search: Optional[str]) -> Dict[str, Any]:
    """One connected app's read actions that match ``search``, at most ``ACTIONS_PER_CALL``, each schema fitted.
    ``FeedRefused`` for an app the workspace has not connected."""
    connected = connected_apps(db, workspace_id)
    readable = read_action_names(db, (app,) if app in connected else ())
    words = search_words(search)
    matched = matching(readable.get(app, []), words, app)
    listing = app_actions(db, app, {app: matched[:ACTIONS_PER_CALL]} if app in readable else {},
                          app_labels(db, (app,)))
    actions, schemas_cut = fitted(listing["actions"])
    return {"app": listing["app"], "label": listing["label"], "actions": actions, "matching": len(matched),
            "cut": _cut_sentences(listing["label"], bool(words), len(matched), len(actions), schemas_cut)}


def _text(params: Mapping[str, Any], name: str) -> Optional[str]:
    value = params.get(name)
    return value.strip() if isinstance(value, str) and value.strip() else None


def _sources(db: Session, workspace_id: UUID, params: Mapping[str, Any]) -> Dict[str, Any]:
    """The listing, synchronously (module docstring). Raises ``PageProblem`` for a refusal."""
    caller = driving_caller(db, workspace_id, params)
    app = _text(params, "app")
    if app is None:
        return {"success": True, **dashboard_sources(db, caller, None)}
    check_manager(caller)
    try:
        return {"success": True, "app": app_listing(db, workspace_id, app.upper(), _text(params, "search"))}
    except FeedRefused as refused:
        raise PageProblem(UNFIT, refused.message) from None


async def list_dashboard_sources_tool(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """platform_list_dashboard_sources: what a dashboard's feeds can read (module docstring)."""
    return switched_off() or await answered_off_loop(_sources, NOT_LISTED, db, workspace_id, params)


__all__ = [
    "ACTIONS_PER_CALL", "SCHEMA_MAX_CHARS", "app_listing", "fitted", "list_dashboard_sources_tool", "matching",
    "own_part", "search_words",
]
