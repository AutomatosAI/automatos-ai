"""Shared helpers for the PRD-300 Wave 2 tests of a module's pages in A2UI (US-220).

* ``example_page()`` and ``every_component()`` are PRD-288's two example pages (``helpers_prd288_w3_pages``) written
  in A2UI with the one converter: §11.4's example, and a page with the ten components a module's page had, each
  with every property it takes (it passes against ``WIDE`` and ``PAGE_IDS``);
* ``checked`` and ``refused`` run the one check of a module's page (``page_format.checked_module_page``);
* ``set_prop``, ``drop_prop``, ``set_top``, ``set_create`` and ``set_event`` are the edits a table of refusals makes,
  each a function of the document;
* ``v1_list_page`` and ``v1_one_page`` are the two pages of ``helpers_prd288_w3_page_versions``'s module in the old
  format, for a package that still ships it.
"""
from __future__ import annotations

import copy
from typing import Any, Callable, Dict, FrozenSet, Optional, Sequence

import pytest

from services.a2ui_pages.convert import from_page_v1
from services.a2ui_pages.document import CheckedPage, PageRefused
from services.module_host.page_format import checked_module_page
from services.module_host.records.declared import Declared
from tests import helpers_prd288_w3_pages as v1
from tests.helpers_prd300_a2ui import CATALOG_ID, component, copied, create

SURFACE = "module_acme_incidents__incidents"
WHERE = "the document"
Edit = Callable[[Dict[str, Any]], None]

__all__ = ["CATALOG_ID", "component", "copied", "create"]


def a2ui(document: Dict[str, Any], surface_id: str = SURFACE) -> Dict[str, Any]:
    """A page in ``automatos-page/v1`` written in A2UI with the one converter."""
    return from_page_v1(document, surface_id=surface_id)


def example_page() -> Dict[str, Any]:
    """PRD-288 §11.4's example, in A2UI."""
    return a2ui(v1.example_page())


def every_component() -> Dict[str, Any]:
    """The ten components a module's page had, each with every property it takes, in A2UI; it passes against
    ``v1.WIDE``."""
    return a2ui(v1.every_component())


def checked(document: Any, declared: Declared = v1.WIDE, page_ids: FrozenSet[str] = v1.PAGE_IDS,
            where: str = WHERE) -> CheckedPage:
    """The one check of a module's page."""
    return checked_module_page(document, declared, page_ids, surface_id=SURFACE, where=where)


def refused(document: Any, declared: Declared = v1.WIDE, page_ids: FrozenSet[str] = v1.PAGE_IDS,
            where: str = WHERE) -> PageRefused:
    """What the one check of a module's page refuses."""
    with pytest.raises(PageRefused) as caught:
        checked(document, declared, page_ids, where)
    return caught.value


def set_prop(component_id: str, key: str, value: Any) -> Edit:
    def edit(document: Dict[str, Any]) -> None:
        component(document, component_id)[key] = copy.deepcopy(value)
    return edit


def drop_prop(component_id: str, key: str) -> Edit:
    def edit(document: Dict[str, Any]) -> None:
        del component(document, component_id)[key]
    return edit


def set_top(key: str, value: Any) -> Edit:
    def edit(document: Dict[str, Any]) -> None:
        document[key] = copy.deepcopy(value)
    return edit


def drop_top(key: str) -> Edit:
    def edit(document: Dict[str, Any]) -> None:
        del document[key]
    return edit


def set_create(key: str, value: Any) -> Edit:
    def edit(document: Dict[str, Any]) -> None:
        create(document)[key] = copy.deepcopy(value)
    return edit


def event(name: str, **context: Any) -> Dict[str, Any]:
    """A Button's action: the A2UI event ``name`` with ``context``."""
    return {"event": {"name": name, "context": dict(context)}}


def set_event(component_id: str, name: str, **context: Any) -> Edit:
    return set_prop(component_id, "action", event(name, **context))


def locked_page(document: Dict[str, Any], locked: Optional[bool]) -> Dict[str, Any]:
    """``document`` saying ``locked`` in its extension (nothing when None): a new dict."""
    page = copied(document)
    create(page).pop("metadata", None)
    if locked is not None:
        create(page)["metadata"] = {"extensions": {"app_automatos_page": {"locked": locked}}}
    return page


def page_of(components: Sequence[Dict[str, Any]], surface_id: str = SURFACE) -> Dict[str, Any]:
    """An A2UI page of ``components`` on core's catalogue."""
    return {"version": "1.0", "createSurface": {"surfaceId": surface_id, "catalogId": CATALOG_ID,
                                                "components": [copy.deepcopy(item) for item in components]}}


def v1_list_page(heading: str = "Incidents") -> Dict[str, Any]:
    """The ``incidents`` page of ``helpers_prd288_w3_page_versions``'s module, in ``automatos-page/v1``."""
    return {"format": "automatos-page/v1", "components": [
        {"id": "root", "component": "Stack", "children": ["page-title", "open"]},
        {"id": "page-title", "component": "Heading", "text": heading},
        {"id": "open", "component": "RecordList", "type": "incident", "columns": ["summary", "severity", "status"],
         "filters": ["status"], "open": "incident"},
    ]}


def v1_one_page() -> Dict[str, Any]:
    """The ``incident`` page of the same module, in ``automatos-page/v1``, with a Button that closes the incident
    and one that goes back to the list."""
    return {"format": "automatos-page/v1", "components": [
        {"id": "root", "component": "Stack", "children": ["one", "close-it", "go-back"]},
        {"id": "one", "component": "Record", "type": "incident", "fields": ["summary", "status"]},
        {"id": "close-it", "component": "Button", "label": "Close", "action": "close"},
        {"id": "go-back", "component": "Button", "label": "All incidents", "open": "incidents"},
    ]}
