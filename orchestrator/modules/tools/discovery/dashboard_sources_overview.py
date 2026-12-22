"""platform_list_dashboard_sources with no ``app``: what a feed can read, fitted to what a chat turn keeps of it.

The listing (``feeds.sources.list_sources``) holds core's named reads with their outlines, the record types of the
modules on in the workspace with their fields, and the connected apps. On the local install with ten connected apps
and no module it measured 1,716 tokens as the model reads it (12 Dec 2026): under the 2,000 a chat turn keeps of one
answer, and over it with a few more apps or one module of several types.

Now it is one list of entries in its order (each named read, each record type of a module, each app), paged by
``fitted_answers.fitted_page``: as many whole entries as fit, put back under ``automatos``, ``modules`` and ``apps``
(a module's types shown together under it), with the ``offset`` that reads on. ``tools`` and anything else the
listing says ride on every page. An entry too long to show alone is named and left out.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Tuple

from modules.tools.discovery.fitted_answers import Answer, fitted_page, window_from

READS, MODULES, APPS = "automatos", "modules", "apps"
SECTIONS = (READS, MODULES, APPS)
TYPES = "types"
NAME_OF = {READS: "read", MODULES: "module", APPS: "app"}
READ_SOURCES_ON = ("More sources than fit in one answer: call platform_list_dashboard_sources again with no app and "
                   "offset {next_offset} for the rest.")
ENTRY_TOO_LONG = "This one is too long to show in one answer, so it is left out."

Entry = Tuple[str, Dict[str, Any]]


def entries_of(listing: Mapping[str, Any]) -> List[Entry]:
    """The listing as one list of ``(section, entry)`` in its order; a module is one entry per record type."""
    reads = [(READS, dict(read)) for read in listing.get(READS) or []]
    types = [(MODULES, {**{key: value for key, value in module.items() if key != TYPES}, TYPES: [record_type]})
             for module in listing.get(MODULES) or [] for record_type in module.get(TYPES) or []]
    apps = [(APPS, dict(app)) for app in listing.get(APPS) or []]
    return [*reads, *types, *apps]


def _joined(modules: List[Dict[str, Any]], entry: Dict[str, Any]) -> List[Dict[str, Any]]:
    """``modules`` with ``entry``'s type put under the module before it when it is the same module; a new list."""
    if modules and modules[-1].get("module") == entry.get("module"):
        last = modules[-1]
        return [*modules[:-1], {**last, TYPES: [*last[TYPES], *entry[TYPES]]}]
    return [*modules, entry]


def grouped(shown: List[Entry]) -> Dict[str, List[Dict[str, Any]]]:
    """The entries shown, back under their sections, a module's types together."""
    sections: Dict[str, List[Dict[str, Any]]] = {section: [] for section in SECTIONS}
    for section, entry in shown:
        sections[section] = (_joined(sections[section], entry) if section == MODULES
                             else [*sections[section], entry])
    return sections


def _too_long(item: Entry) -> Entry:
    """An entry too long to show alone: what names it (a read, an app, a module and its type), and the sentence."""
    section, entry = item
    named = {NAME_OF[section]: entry.get(NAME_OF[section]), "too_long": ENTRY_TOO_LONG}
    if section == MODULES:
        named[TYPES] = [{"type": record_type.get("type")} for record_type in entry.get(TYPES) or []]
    return section, named


def fitted_sources(listing: Mapping[str, Any], offset: int) -> Answer:
    """The listing from ``offset``, as many whole entries as fit (module docstring)."""
    rest = {key: value for key, value in listing.items() if key not in SECTIONS}

    def build(shown: List[Entry], paging: Answer) -> Answer:
        return {"success": True, **rest, **grouped(shown), **paging}

    return fitted_page(build, window_from(entries_of(listing), offset), READ_SOURCES_ON, _too_long)


__all__ = ["ENTRY_TOO_LONG", "READ_SOURCES_ON", "SECTIONS", "entries_of", "fitted_sources", "grouped"]
