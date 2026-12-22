"""Shared helpers for the PRD-288 Wave 3 tests of a workspace's own version of a page (§11.6).

* A module of two data parts, as §11.1 and §11.5 describe it: a ``records`` part declaring the type
  ``incident`` (and the action ``close``), and a ``screens`` part listing two described pages, ``incidents``
  (a list of incidents, the module's own page) and ``incident`` (one incident), each with its document.
  ``records_file``, ``list_page`` and ``one_page`` build the three files, so a test changes one of them to make
  an upgrade, an evidence type or a locked page. Since PRD-300 Wave 2 the two pages are A2UI 1.0 messages, shipped
  with no surface id; ``served`` is a page as the routes answer it, with core's surface id.
  ``records_file(audit=True)`` adds a second type, ``audit``, marked evidence, which the default pages do not
  show; ``with_audit_list`` adds a list of it to a page.
* ``store_package`` stores (or replaces) the package with every file, so it is checked and present;
  ``install_on`` stores a new module and switches it on in a workspace, as a workspace's owner does.
* ``client_for`` is a small app with the page routes, ``ctx`` standing in for the request context.
"""
from __future__ import annotations

import json
from typing import Any, Callable, Dict, Mapping, Optional, Sequence

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import module_pages as pages_api
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from services.module_host import switching
from services.module_host.page_format import module_surface_id
from services.module_host.packages import Actor, PackageRequest, add_package
from tests import helpers_prd288_w1_modules as h

RECORDS_PATH = "records/incidents.json"
LIST_PATH = "pages/incidents.json"
ONE_PATH = "pages/incident.json"
LIST_PAGE, ONE_PAGE = "incidents", "incident"
LIST_COLUMNS = ("summary", "severity", "status")
MODULES = "/api/modules"
CATALOG_ID = "https://automatos.app/a2ui/catalogs/pages/v1/catalog.json"


AUDIT_TYPE = "audit"


def records_file(*, evidence: bool = False, severity: bool = True, audit: bool = False) -> Dict[str, Any]:
    """The module's records file: the type ``incident`` (with ``severity`` unless left out) and the action
    ``close``. ``evidence`` marks the type as evidence, which locks a page that shows it. ``audit`` adds the type
    ``audit``, marked evidence, which no default page shows."""
    fields = [{"name": "summary", "label": "Summary", "type": "text", "required": True},
              {"name": "status", "label": "Status", "type": "choice", "choices": ["open", "closed"],
               "required": True}]
    if severity:
        fields.insert(1, {"name": "severity", "label": "Severity", "type": "choice",
                          "choices": ["low", "medium", "high"], "required": True})
    incident = {"name": "incident", "label": "Incident", "title": "summary", "evidence": evidence, "fields": fields}
    types = [incident]
    if audit:
        types.append({"name": AUDIT_TYPE, "label": "Audit entry", "title": "summary", "evidence": True,
                      "fields": [{"name": "summary", "label": "Summary", "type": "text", "required": True}]})
    return {"format": "automatos-records/v1", "types": types,
            "actions": [{"name": "close", "label": "Close", "type": "incident", "set": {"status": "closed"},
                         "confirm": "Close this incident?"}]}


def page(components: Sequence[Mapping[str, Any]], locked: Optional[bool] = None) -> Dict[str, Any]:
    """An A2UI page of ``components`` on core's catalogue, with no surface id (core sets it), saying ``locked`` in
    its extension when given."""
    create: Dict[str, Any] = {"catalogId": CATALOG_ID, "components": [dict(item) for item in components]}
    if locked is not None:
        create["metadata"] = {"extensions": {"app_automatos_page": {"locked": locked}}}
    return {"version": "1.0", "createSurface": create}


def components_of(document: Mapping[str, Any]) -> list:
    """The components of an A2UI page."""
    return document["createSurface"]["components"]


def list_page(columns: Sequence[str] = LIST_COLUMNS, heading: str = "Incidents",
              locked: Optional[bool] = None) -> Dict[str, Any]:
    """The ``incidents`` page: a heading over a list of incidents that opens the ``incident`` page."""
    return page([
        {"id": "root", "component": "Stack", "children": ["title", "open"]},
        {"id": "title", "component": "Heading", "text": heading},
        {"id": "open", "component": "RecordList", "type": "incident", "columns": list(columns),
         "filters": ["status"], "open": ONE_PAGE},
    ], locked)


def with_audit_list(document: Mapping[str, Any]) -> Dict[str, Any]:
    """``document`` (a page whose root is a Stack) with a list of ``audit`` entries added under its root."""
    components = [dict(item) for item in components_of(document)]
    root = next(item for item in components if item["id"] == "root")
    root["children"] = [*root["children"], "audits"]
    components.append({"id": "audits", "component": "RecordList", "type": AUDIT_TYPE, "columns": ["summary"]})
    return {**document, "createSurface": {**document["createSurface"], "components": components}}


def one_page() -> Dict[str, Any]:
    """The ``incident`` page: one incident's summary and status."""
    return page([
        {"id": "root", "component": "Stack", "children": ["one"]},
        {"id": "one", "component": "Record", "type": "incident", "fields": ["summary", "status"]},
    ])


def served(document: Mapping[str, Any], mid: str, page_id: str = LIST_PAGE) -> Dict[str, Any]:
    """``document`` (an A2UI page) as the page routes answer it: with core's surface id for the module's page."""
    create = {key: item for key, item in document["createSurface"].items() if key != "surfaceId"}
    return {**document, "createSurface": {"surfaceId": module_surface_id(mid, page_id), **create}}


def texts(records: Mapping[str, Any], listed: Mapping[str, Any], one: Mapping[str, Any]) -> Dict[str, str]:
    """The package's three files, path to text."""
    return {RECORDS_PATH: json.dumps(records), LIST_PATH: json.dumps(listed), ONE_PATH: json.dumps(one)}


def manifest(mid: str, files: Mapping[str, str], version: str = h.VERSION) -> Dict[str, Any]:
    """The module's manifest: the records part and the screens part with its two described pages."""
    records = h.data_part("records", {RECORDS_PATH: files[RECORDS_PATH]})
    screens = h.data_part("screens", {LIST_PATH: files[LIST_PATH], ONE_PATH: files[ONE_PATH]})
    screens["pages"] = [
        {"id": LIST_PAGE, "path": "", "label": "Incidents", "menu": True, "document": LIST_PATH},
        {"id": ONE_PAGE, "path": "incident", "label": "Incident", "menu": False, "document": ONE_PATH},
    ]
    return h.manifest(mid, parts=[records, screens], version=version)


def store_package(db, actor: Actor, mid: str, *, version: str = h.VERSION,
                  records: Optional[Mapping[str, Any]] = None, listed: Optional[Mapping[str, Any]] = None,
                  one: Optional[Mapping[str, Any]] = None):
    """Store (or replace) the module's package with every file: checked when it is stored, and present."""
    files = texts(records or records_file(), listed or list_page(), one or one_page())
    raw = manifest(mid, files, version)
    return add_package(db, PackageRequest(module_id=mid, manifest=raw, files=files), actor)


def install_on(db, ws, owner_pk: Optional[int], mid: Optional[str] = None, **package: Any) -> str:
    """A module stored (when ``mid`` is new) and switched on in ``ws`` by its owner; its id."""
    mid = mid or h.module_id()
    actor = Actor(workspace_id=ws, user_id=owner_pk)
    stored = store_package(db, actor, mid, **package)
    switched = switching.switch_on(db, actor, stored, h.SCOPES)
    assert switched.state.present.value and switched.state.on.value, switched.state
    return mid


def page_url(mid: str, page_id: str = LIST_PAGE, tail: str = "") -> str:
    """The address of one of the module's pages, with ``tail`` (``/version``, ``/compare``, …) after it."""
    return f"{MODULES}/{mid}/pages/{page_id}{tail}"


def client_factory(db) -> Callable[[Any], TestClient]:
    """``make(ctx)``: a client on the page routes, ``ctx`` standing in for the request context."""

    def make(ctx) -> TestClient:
        app = FastAPI()
        app.include_router(pages_api.router)
        app.dependency_overrides[get_db] = lambda: db
        app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
        return TestClient(app)

    return make
