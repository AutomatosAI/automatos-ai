"""platform_list_dashboard_sources (22 Dec 2026, the maintainer's decision): a parameter's choices in an app's listing.

When the sources tool names one action whole and that action takes a parameter with declared choices
(``services.dashboards.feeds.choices``), the listing gains ``choices``: for each such parameter the workspace's own
things the app lists now, each an id and a name (``choices_read.read_choices``, admitted and audited as a trial).
So Auto, a server key and an agent fill in a GA4 property without asking a person for its number. A listing that
names several actions, or an action with no such parameter, asks the app nothing. A read that fails adds its
sentence to ``cut``; the listing answers on without it.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence

from sqlalchemy.orm import Session

from services.dashboards.choices_read import ERROR_KEY, PARAM_KEY, read_choices
from services.dashboards.feeds.choices import CHOICES_KEY, ChoiceSource, sources_for
from services.module_host.module_pages import PageCaller

INPUT_KEY, CUT_KEY, ABOUT_CHOICES_KEY = "input", "cut", "about_choices"
ABOUT_CHOICES = ("choices is, for a parameter that names one of the workspace's own things, each one's id and name as "
                 "the app lists them now: put the id in the feed's params, never ask a person for it. With one choice, "
                 "use it; with several, take the one the request names, or ask which.")


def choice_sources(listing: Mapping[str, Any]) -> Sequence[ChoiceSource]:
    """The sources for the parameters of the one action ``listing`` names whole; none for any other listing."""
    actions = listing.get("actions") or []
    if len(actions) != 1 or not isinstance(actions[0].get(INPUT_KEY), Mapping):
        return ()
    return sources_for(str(listing.get("app")), actions[0][INPUT_KEY])


def joined(listing: Mapping[str, Any], read: List[Mapping[str, Any]]) -> Dict[str, Any]:
    """``listing`` with the choices read, and each failed read's sentence in ``cut``; a new dict."""
    choices = {said[PARAM_KEY]: said[CHOICES_KEY] for said in read if CHOICES_KEY in said}
    failed = [said[ERROR_KEY] for said in read if ERROR_KEY in said]
    added = {CHOICES_KEY: choices, ABOUT_CHOICES_KEY: ABOUT_CHOICES} if choices else {}
    return {**listing, **added, CUT_KEY: [*listing.get(CUT_KEY, []), *failed]}


async def with_choices(listing: Mapping[str, Any], caller: PageCaller, db: Session) -> Dict[str, Any]:
    """``listing`` with its parameters' choices (module docstring); as it was when none apply."""
    sources = choice_sources(listing)
    if not sources:
        return dict(listing)
    from api.dashboards_common import committing_work

    work = committing_work(db)
    read = [await read_choices(caller, source, db_work=work) for source in sources]
    return joined(listing, read)


__all__ = ["ABOUT_CHOICES", "choice_sources", "joined", "with_choices"]
