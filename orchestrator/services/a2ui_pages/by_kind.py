"""PRD-300 §5.3 step 4, what needs no database: what a page names fits its kind, refused with
``PageRefused('name')``.

Run on a message that passed steps 1 to 3. In this order:

* a dashboard (``DASHBOARD``):
  1. uses only layout and feed components (no record component);
  2. declares at most ``FEEDS_MAX`` feeds, each under a key on ``FEED_KEY_PATTERN``;
  3. binds only under ``/feeds/<a feed it declares>/``, with at least one more segment after the key;
  4. names in every ``feed`` property a feed it declares.
* a module's page (``MODULE_PAGE``): binds nothing and names no feed. The check of a module's own types, fields,
  actions and pages needs the module's declarations, so it is the module host's (``module_host.page_meaning``, run
  by ``module_host.page_format.checked_module_page``).

What a feed definition holds is not checked here: that is the feeds' own check (``services.dashboards.feeds``).
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from services.a2ui_pages.catalogue import (
    CATALOGUE, COMPONENT_KEY, DASHBOARD, FEED_KEY, FEED_KEY_FORM, FEED_KEY_PATTERN, FEEDS_MAX, FEEDS_ROOT,
    LAYOUT_COMPONENTS, FEED_COMPONENTS,
)
from services.a2ui_pages.errors import NAME, PageRefused, component_label
from services.a2ui_pages.kinds import binding_paths
from services.module_host.errors import shown

DASHBOARD_COMPONENTS = LAYOUT_COMPONENTS + FEED_COMPONENTS
POINTER_SEPARATOR = "/"

NOT_ON_A_DASHBOARD = ("{where}: the component {label} is a {name}, which only a module's page uses: a dashboard uses "
                      "only " + ", ".join(DASHBOARD_COMPONENTS) + ".")
TOO_MANY_FEEDS = "{where}: the dashboard declares {count} feeds: a dashboard has at most " + str(FEEDS_MAX) + "."
FEED_KEY_OFF = "{where}: the dashboard declares the feed {key}, a key that is not " + FEED_KEY_FORM + "."
BINDS_ON_A_MODULE_PAGE = ("{where}: {subject} of the component {label} binds to {path}: a module's page binds "
                          "nothing, so it gives the value itself.")
BINDS_OUTSIDE_FEEDS = ("{where}: {subject} of the component {label} binds to {path}, which is not under /" + FEEDS_ROOT
                       + "/: a dashboard binds only to its own feeds' data, such as /" + FEEDS_ROOT
                       + "/<feed>/data/value.")
BINDS_TO_UNDECLARED = ("{where}: {subject} of the component {label} binds to the feed {key}, which the dashboard does "
                       "not declare: {declared}.")
BINDS_TO_A_WHOLE_FEED = ("{where}: {subject} of the component {label} binds to {path}, which names no value inside the "
                         "feed: a binding goes on to a value, such as /" + FEEDS_ROOT + "/{key}/data/value.")
FEED_UNDECLARED = ("{where}: the feed of the component {label} is {key}, which the {page} does not declare: "
                   "{declared}.")


def check_by_kind(components: Sequence[Mapping[str, Any]], feeds: Mapping[str, Any], *, kind: str,
                  where: str) -> None:
    """``components`` and ``feeds`` (the page's declared feed definitions by key, ``{}`` for none) fit ``kind``
    (module docstring); ``PageRefused('name')`` naming ``where`` and the component otherwise."""
    if kind == DASHBOARD:
        _check_dashboard_components(components, where)
        _check_feed_keys(feeds, where)
    for index, item in enumerate(components):
        label = component_label(item, index)
        for subject, path in _bindings(item):
            _check_binding(subject, path, label, feeds, kind=kind, where=where)
        if FEED_KEY in item and item[FEED_KEY] not in feeds:
            raise PageRefused(NAME, FEED_UNDECLARED.format(
                where=where, label=label, key=shown(item[FEED_KEY]), page=_page_words(kind),
                declared=_declared(feeds, kind)))


def _check_dashboard_components(components: Sequence[Mapping[str, Any]], where: str) -> None:
    """A dashboard uses only layout and feed components."""
    for index, item in enumerate(components):
        if item[COMPONENT_KEY] not in DASHBOARD_COMPONENTS:
            raise PageRefused(NAME, NOT_ON_A_DASHBOARD.format(
                where=where, label=component_label(item, index), name=item[COMPONENT_KEY]))


def _check_feed_keys(feeds: Mapping[str, Any], where: str) -> None:
    """At most ``FEEDS_MAX`` feeds, each key on the pattern."""
    if len(feeds) > FEEDS_MAX:
        raise PageRefused(NAME, TOO_MANY_FEEDS.format(where=where, count=len(feeds)))
    off = next((key for key in feeds if re.fullmatch(FEED_KEY_PATTERN, key) is None), None)
    if off is not None:
        raise PageRefused(NAME, FEED_KEY_OFF.format(where=where, key=shown(off)))


def _bindings(item: Mapping[str, Any]) -> List[Tuple[str, str]]:
    """Every binding of a component: ``(the property and the place inside it, its @path)``, in the catalogue's
    order of the properties."""
    entry = CATALOGUE[item[COMPONENT_KEY]]
    return [found for prop in entry.props if prop.name in item for found in binding_paths(item[prop.name], prop.name)]


def _check_binding(subject: str, path: str, label: str, feeds: Mapping[str, Any], *, kind: str, where: str) -> None:
    """A binding on a module's page is refused; on a dashboard it points into a declared feed's data."""
    words: Dict[str, Any] = {"where": where, "subject": subject, "label": label, "path": shown(path)}
    if kind != DASHBOARD:
        raise PageRefused(NAME, BINDS_ON_A_MODULE_PAGE.format(**words))
    tokens = [_unescaped(token) for token in path.split(POINTER_SEPARATOR)[1:]]
    if len(tokens) < 2 or tokens[0] != FEEDS_ROOT:
        raise PageRefused(NAME, BINDS_OUTSIDE_FEEDS.format(**words))
    if tokens[1] not in feeds:
        raise PageRefused(NAME, BINDS_TO_UNDECLARED.format(
            **words, key=shown(tokens[1]), declared=_declared(feeds, kind)))
    if len(tokens) < 3 or not all(tokens[2:]):
        raise PageRefused(NAME, BINDS_TO_A_WHOLE_FEED.format(**words, key=tokens[1]))


def _unescaped(token: str) -> str:
    """A JSON Pointer token as the key it names (RFC 6901: ``~1`` is ``/``, then ``~0`` is ``~``)."""
    return token.replace("~1", "/").replace("~0", "~")


def _page_words(kind: str) -> str:
    return "dashboard" if kind == DASHBOARD else "module's page"


def _declared(feeds: Mapping[str, Any], kind: str) -> str:
    """What the page declares, in words."""
    if kind != DASHBOARD:
        return "a module's page declares no feed"
    if not feeds:
        return "it declares none"
    return "it declares " + ", ".join(shown(key) for key in feeds)


__all__ = ["check_by_kind"]
