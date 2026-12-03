"""Shared helpers for the PRD-288 Wave 3 records route tests (``api/module_records.py``, §11.3).

* ``RECORDS_DOC`` is §11.1's example with one change: the ``note`` type is changed by the ``write`` key (an
  editor holds it) and titled by a ``text`` field of its own, so a test can tell the two change keys apart.
  ``records_manifest`` lists the ``read``, ``write`` and ``manage`` keys and, by default, both records scopes;
  ``doc`` gives another records document (``with_note_keys`` builds one whose notes have other keys).
* ``add_module`` stores the module's package with every file (the content checks run then);
  ``switch_on`` switches it on in a workspace through the real service and returns the key it mints.
* ``assert_no_sensitive_filter`` holds that nobody filters, counts or sorts on the sensitive field.
* ``client`` mounts the records router alone. A person's request context stands in for every gate. A
  module's key goes through the real key resolution (``core.auth.hybrid._resolve_sdk_key_context``: its
  scope, its workspace and the module key gate) on the test's own session, with the route's own scope; the
  test's client then sends the key as a bearer token.
"""
from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Dict, Optional, Sequence

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from api import module_records
from core.auth import hybrid
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.scopes import RECORDS_READ, RECORDS_WRITE
from core.database.database import get_db
from services.module_host import switching
from services.module_host.packages import Actor, PackageRequest, add_package
from tests import helpers_prd288_w1_modules as h

RECORDS_PATH = "/api/modules/{module_id}/records"
RECORDS_FILE = "records/incidents.json"
BOTH_SCOPES = (RECORDS_READ, RECORDS_WRITE)

INCIDENT_FIELDS = [
    {"name": "summary", "label": "Summary", "type": "text", "required": True},
    {"name": "severity", "label": "Severity", "type": "choice", "choices": ["low", "medium", "high"], "required": True},
    {"name": "status", "label": "Status", "type": "choice", "choices": ["open", "closed"], "required": True},
    {"name": "opened_on", "label": "Opened", "type": "date"},
    {"name": "reporter", "label": "Reporter", "type": "text", "sensitive": True},
]
NOTE_FIELDS = [
    {"name": "subject", "label": "Subject", "type": "text", "required": True},
    {"name": "incident", "label": "Incident", "type": "record", "of": "incident", "required": True},
    {"name": "text", "label": "Note", "type": "long_text", "required": True},
    {"name": "at", "label": "When", "type": "datetime", "required": True},
]
RECORDS_DOC: Dict[str, Any] = {
    "format": "automatos-records/v1",
    "types": [
        {"name": "incident", "label": "Incident", "title": "summary", "keys": {"read": "read", "change": "manage"},
         "evidence": False, "keep_days": 30, "remove_after_days": 730, "fields": INCIDENT_FIELDS},
        {"name": "note", "label": "Note", "title": "subject", "keys": {"read": "read", "change": "write"},
         "fields": NOTE_FIELDS},
    ],
    "actions": [
        {"name": "close", "label": "Close", "type": "incident", "set": {"status": "closed"},
         "confirm": "Close this incident?"},
    ],
}
INCIDENT = {"summary": "The disk is full", "severity": "high", "status": "open", "opened_on": "2026-12-01",
            "reporter": "Dana"}


def with_note_keys(read: str, change: str) -> Dict[str, Any]:
    """``RECORDS_DOC`` with the ``note`` type's read and change keys set to ``read`` and ``change``."""
    note = {**RECORDS_DOC["types"][1], "keys": {"read": read, "change": change}}
    return {**RECORDS_DOC, "types": [RECORDS_DOC["types"][0], note]}


def records_manifest(mid: str, scopes: Sequence[str] = BOTH_SCOPES,
                     doc: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """A module whose one part is a ``records`` data part holding ``doc`` (``RECORDS_DOC`` when None)."""
    part = h.data_part("records", {RECORDS_FILE: json.dumps(doc or RECORDS_DOC)})
    keys = [f"{mid}:read", f"{mid}:write", f"{mid}:manage"]
    return h.manifest(mid, parts=[part], permissions=keys, scopes=scopes)


def add_module(db, ws, scopes: Sequence[str] = BOTH_SCOPES, mid: Optional[str] = None,
               doc: Optional[Dict[str, Any]] = None):
    """The module's package, stored with every file: ``(package, raw manifest)``."""
    raw = records_manifest(mid or h.module_id(), scopes, doc)
    files = {RECORDS_FILE: json.dumps(doc or RECORDS_DOC)}
    package = add_package(db, PackageRequest(module_id=raw["module"]["id"], manifest=raw, files=files),
                          Actor(workspace_id=ws, user_id=None))
    return package, raw


def switch_on(db, ws, package) -> SimpleNamespace:
    """Switch the module on in ``ws``; its key as ``SimpleNamespace(id, secret)`` (None without scopes)."""
    key = switching.switch_on(db, Actor(workspace_id=ws, user_id=None), package, package.manifest["module"]["scopes"]).key
    return SimpleNamespace(id=key.id, secret=key.secret) if key is not None else None


def switch_off(db, ws, package) -> None:
    """Switch the module off in ``ws`` (its key is revoked)."""
    switching.switch_off(db, Actor(workspace_id=ws, user_id=None), package)


def module_on(db, ws, scopes: Sequence[str] = BOTH_SCOPES, doc: Optional[Dict[str, Any]] = None) -> SimpleNamespace:
    """A records module stored and switched on in ``ws``: ``SimpleNamespace(id, package, key)``."""
    package, _raw = add_module(db, ws, scopes, doc=doc)
    return SimpleNamespace(id=package.module_id, package=package, key=switch_on(db, ws, package))


def _key_gate(db, scope: str):
    """The server-key half of the route's gate, on the test's session: the real key resolution."""

    def resolve(request: Request) -> RequestContext:
        return hybrid._resolve_sdk_key_context(request, db, required_scope=scope)

    return resolve


def client(db, ctx: Optional[RequestContext] = None, secret: Optional[str] = None) -> TestClient:
    """A client on the records router: as ``ctx`` (a person), or as the key whose ``secret`` is given."""
    app = FastAPI()
    app.include_router(module_records.router)
    app.dependency_overrides[get_db] = lambda: db
    if secret is None:
        for gate in (module_records.READ_CALLER, module_records.WRITE_CALLER, get_request_context_hybrid):
            app.dependency_overrides[gate] = lambda: ctx
        return TestClient(app)
    app.dependency_overrides[module_records.READ_CALLER] = _key_gate(db, RECORDS_READ)
    app.dependency_overrides[module_records.WRITE_CALLER] = _key_gate(db, RECORDS_WRITE)
    # DELETE /records rides the shared hybrid context: a key there meets the owner's gate as a key.
    app.dependency_overrides[get_request_context_hybrid] = _key_gate(db, RECORDS_WRITE)
    return TestClient(app, headers={"Authorization": f"Bearer {secret}"})


def url(module_id: str, tail: str = "") -> str:
    """``/api/modules/{module_id}/records`` with ``tail`` after it."""
    return RECORDS_PATH.format(module_id=module_id) + tail


def note_of(incident_id: str, subject: str = "First look") -> Dict[str, Any]:
    """A note on the incident ``incident_id``."""
    return {"subject": subject, "incident": incident_id, "text": "Checked the disk.", "at": "2026-12-01T10:00:00+00:00"}


# Asking for records by a sensitive field, and the same asks by plain fields (§11.3, D36).
SENSITIVE_ASKS = (("/incident", {"where.reporter": "Dana"}), ("/incident/count", {"where.reporter": "Dana"}),
                  ("/incident", {"sort": "reporter"}))
PLAIN_ASKS = (("/incident", {"where.status": "open"}), ("/incident/count", {"where.status": "open"}),
              ("/incident", {"sort": "summary"}))


def assert_no_sensitive_filter(client: TestClient, module_id: str) -> None:
    """Filtering, counting and sorting on the sensitive ``reporter`` field are refused (422, a sentence naming
    the field) whoever asks; the same asks on plain fields answer."""
    for path, params in SENSITIVE_ASKS:
        answer = client.get(url(module_id, path), params=params)
        assert answer.status_code == 422, (params, answer.text)
        detail = answer.json()["detail"]
        assert isinstance(detail, str) and ("Reporter" in detail or "reporter" in detail), detail
    for path, params in PLAIN_ASKS:
        answer = client.get(url(module_id, path), params=params)
        assert answer.status_code == 200, (params, answer.text)
