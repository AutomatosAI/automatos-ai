"""Shared helpers for the PRD-288 Wave 3 record tests: records files built in code, and the module that declares them.

* ``EXAMPLE`` is §11.1's records document as the PRD prints it, with one change: a note's ``subject`` is optional
  here, so the store's tests can make a note from its incident, text and time alone. ``RICH`` adds a third
  type, ``reading``, with a field of every type, so the store's filters and sorts can be tried on each.
* ``module(docs, ...)`` builds a manifest (``helpers_prd288_w1_modules.manifest``) with one ``records`` data part
  listing each document's file, and the files a package carries for it; ``declared(docs, ...)`` reads them with
  ``declared_of``.
* ``stored_package`` adds a ``module_packages`` row with every file stored, as a package added through the route
  is stored, without going through ``add_package``.
* ``writer`` gives a person in a new workspace who writes records.
"""
from __future__ import annotations

import copy
import json
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from tests import helpers_prd288_w1_modules as h

RECORDS_FILE = "records/incidents.json"

EXAMPLE: Dict[str, Any] = {
    "format": "automatos-records/v1",
    "types": [
        {
            "name": "incident", "label": "Incident", "title": "summary",
            "keys": {"read": "read", "change": "manage"},
            "evidence": False, "keep_days": 30, "remove_after_days": 730,
            "fields": [
                {"name": "summary", "label": "Summary", "type": "text", "required": True},
                {"name": "severity", "label": "Severity", "type": "choice", "choices": ["low", "medium", "high"],
                 "required": True},
                {"name": "status", "label": "Status", "type": "choice", "choices": ["open", "closed"],
                 "required": True},
                {"name": "opened_on", "label": "Opened", "type": "date"},
                {"name": "reporter", "label": "Reporter", "type": "text", "sensitive": True},
            ],
        },
        {
            "name": "note", "label": "Note", "title": "subject",
            "fields": [
                {"name": "incident", "label": "Incident", "type": "record", "of": "incident", "required": True},
                {"name": "subject", "label": "Subject", "type": "text"},
                {"name": "text", "label": "Note", "type": "long_text"},
                {"name": "at", "label": "When", "type": "datetime", "required": True},
            ],
        },
    ],
    "actions": [
        {"name": "close", "label": "Close", "type": "incident", "set": {"status": "closed"},
         "confirm": "Close this incident?"},
    ],
}

READING: Dict[str, Any] = {
    "name": "reading", "label": "Reading", "title": "label",
    "fields": [
        {"name": "label", "type": "text", "required": True},
        {"name": "body", "type": "long_text"},
        {"name": "amount", "type": "number"},
        {"name": "ok", "type": "boolean"},
        {"name": "on", "type": "date"},
        {"name": "at", "type": "datetime"},
        {"name": "kind", "type": "choice", "choices": ["a", "b", "c"]},
        {"name": "about", "type": "record", "of": "incident"},
    ],
}

RICH: Dict[str, Any] = {**copy.deepcopy(EXAMPLE), "types": [*copy.deepcopy(EXAMPLE["types"]), READING]}


def text_of(document: Any) -> str:
    """A records file's text: ``document`` as JSON (a str is taken as the text itself)."""
    return document if isinstance(document, str) else json.dumps(document)


def module(docs: Mapping[str, Any], *, mid: Optional[str] = None,
           permissions: Optional[Sequence[str]] = None) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """A manifest with one records part listing ``docs`` (path to document), and the files for it."""
    module_id = mid or h.module_id()
    texts = {path: text_of(document) for path, document in docs.items()}
    raw = h.manifest(module_id, parts=[h.data_part("records", texts)], permissions=permissions)
    return raw, texts


def declared(docs: Optional[Mapping[str, Any]] = None, *, mid: Optional[str] = None,
             permissions: Optional[Sequence[str]] = None):
    """What ``docs`` (by default ``EXAMPLE`` alone) declare, read by ``declared_of``."""
    from services.module_host.manifest import parse_manifest
    from services.module_host.records.declared import declared_of

    raw, files = module(docs if docs is not None else {RECORDS_FILE: EXAMPLE}, mid=mid, permissions=permissions)
    return declared_of(parse_manifest(raw), files)


def stored_package(db, docs: Mapping[str, Any], mid: Optional[str] = None):
    """A ``module_packages`` row for a module declaring ``docs``, every file stored; committed."""
    from core.models.module_host import ModulePackage

    raw, files = module(docs, mid=mid)
    package = ModulePackage(module_id=raw["module"]["id"], version=raw["version"], manifest=raw, files=files,
                            all_files_stored=True)
    db.add(package)
    db.commit()
    return package


def writer(db, ws=None):
    """A person who writes records, in ``ws`` (a new workspace when None): ``(Writer, workspace id)``."""
    from services.module_host.records.store import Writer

    workspace_id = ws or h.workspace(db)
    pk, _, _ = h.person(db)
    return Writer(workspace_id=workspace_id, user_id=pk), workspace_id


def incident(**changes: Any) -> Dict[str, Any]:
    """An incident's data that fits ``EXAMPLE``, with ``changes`` over it."""
    data = {"summary": "Disk full on the build host", "severity": "high", "status": "open",
            "opened_on": "2026-12-01", "reporter": "Ana Example"}
    return {**data, **changes}
