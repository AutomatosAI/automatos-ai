"""Shared helpers for the PRD-288 Wave 3 page tests: record types built in code, example page documents, and a data
screens part whose pages name their documents.

* ``DECLARED`` is §11.1's example (``incident``, ``note``, the ``close`` action), built from the dataclasses of
  ``services.module_host.records.declared`` directly, so these tests read no records file. ``WIDE`` adds a ``check``
  type with a field of every kind, and a sensitive one, for the meaning rules.
* ``example_page()`` is §11.4's example; ``every_component()`` uses all ten components of the catalogue, each with
  every property it takes, and passes against ``WIDE`` and ``PAGE_IDS``.
* ``described_part(...)`` is a data screens part listing each page with its document, and the files' texts.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import replace
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from services.module_host.records.declared import Action, Declared, Field, RecordType

RECORD_ID = "0b8f5a8e-6d2a-4c3e-9f1a-2b7c4d5e6f70"


def field(name: str, kind: str, *, choices: Tuple[str, ...] = (), of: Optional[str] = None, required: bool = False,
          sensitive: bool = False) -> Field:
    """A declared field, its label its name in title case."""
    return Field(name=name, label=name.replace("_", " ").title(), type=kind, required=required, sensitive=sensitive,
                 choices=tuple(choices), of=of)


def record_type(name: str, title: str, fields: Sequence[Field], *, evidence: bool = False) -> RecordType:
    """A declared record type, with the default keys (read and manage) and no keep or remove rule."""
    return RecordType(name=name, label=name.title(), title=title, evidence=evidence, read_key="read",
                      change_key="manage", keep_days=None, remove_after_days=None, fields=tuple(fields))


INCIDENT = replace(record_type("incident", "summary", (
    field("summary", "text", required=True),
    field("severity", "choice", choices=("low", "medium", "high"), required=True),
    field("status", "choice", choices=("open", "closed"), required=True),
    field("opened_on", "date"),
    field("reporter", "text", sensitive=True),
)), keep_days=30, remove_after_days=730)
NOTE = record_type("note", "text", (
    field("incident", "record", of="incident", required=True),
    field("text", "long_text", required=True),
    field("at", "datetime", required=True),
))
CHECK = record_type("check", "name", (
    field("name", "text", required=True),
    field("done", "boolean"),
    field("score", "number"),
    field("due", "date"),
    field("seen_at", "datetime"),
    field("notes", "long_text"),
    field("level", "choice", choices=("low", "high")),
    field("incident", "record", of="incident"),
    field("secret", "text", sensitive=True),
    field("hidden_flag", "boolean", sensitive=True),
    field("hidden_due", "date", sensitive=True),
    field("hidden_incident", "record", of="incident", sensitive=True),
))
CLOSE = Action(name="close", label="Close", type="incident", set=MappingProxyType({"status": "closed"}), key="manage",
               confirm="Close this incident?")

DECLARED = Declared(types=(INCIDENT, NOTE), actions=(CLOSE,))
WIDE = Declared(types=(INCIDENT, NOTE, CHECK), actions=(CLOSE,))
EVIDENCE = Declared(types=(replace(INCIDENT, evidence=True), NOTE, CHECK), actions=(CLOSE,))
PAGE_IDS = frozenset({"incidents", "incident", "new-incident"})
WHERE = "the document"


def example_page() -> Dict[str, Any]:
    """§11.4's example, as it is written there."""
    return {
        "format": "automatos-page/v1",
        "components": [
            {"id": "root", "component": "Stack", "children": ["counts", "open"]},
            {"id": "counts", "component": "Tiles", "tiles": [
                {"label": "Open", "type": "incident", "where": {"status": "open"}},
                {"label": "All", "type": "incident"}]},
            {"id": "open", "component": "RecordList", "type": "incident",
             "columns": ["summary", "severity", "status"], "filters": ["severity", "status"],
             "sort": {"by": "opened_on", "order": "desc"}, "open": "incident", "create": "new-incident"},
        ],
    }


def every_component() -> Dict[str, Any]:
    """A page with all ten components, each with every property it takes; it passes against ``WIDE``."""
    return {
        "format": "automatos-page/v1",
        "locked": False,
        "components": [
            {"id": "root", "component": "Stack",
             "children": ["head", "cols", "counts", "list", "one", "form", "times", "act", "go"]},
            {"id": "head", "component": "Heading", "text": "Incidents"},
            {"id": "cols", "component": "Columns", "children": ["intro", "side"]},
            {"id": "intro", "component": "Text", "text": "What is open now."},
            {"id": "side", "component": "Text", "text": "Ask the desk for help."},
            {"id": "counts", "component": "Tiles", "tiles": [
                {"label": "Open", "type": "incident", "where": {"status": "open"}},
                {"label": "Checks", "type": "check"}]},
            {"id": "list", "component": "RecordList", "type": "check", "columns": ["name", "done", "score", "secret"],
             "filters": ["done", "level"],
             "where": {"done": False, "level": "high", "name": "Fire door", "incident": RECORD_ID},
             "of": "incident", "sort": {"by": "due", "order": "asc"}, "open": "incident", "create": "new-incident"},
            {"id": "one", "component": "Record", "type": "incident", "fields": ["summary", "severity", "reporter"]},
            {"id": "form", "component": "RecordForm", "type": "incident", "fields": ["summary", "severity", "reporter"],
             "then": "incident"},
            {"id": "times", "component": "Timeline", "type": "check", "at": "due", "title": "name", "body": "notes",
             "of": "incident"},
            {"id": "act", "component": "Button", "label": "Close", "action": "close"},
            {"id": "go", "component": "Button", "label": "All incidents", "open": "incidents"},
        ],
    }


def component(document: Mapping[str, Any], component_id: str) -> Dict[str, Any]:
    """The component of ``document`` with ``component_id`` (the object itself, for a test to change)."""
    (found,) = [item for item in document["components"] if item["id"] == component_id]
    return found


def page_text(document: Mapping[str, Any]) -> str:
    """A page document as the text of a package's file."""
    return json.dumps(document)


def sha256(body: str) -> str:
    """The sha256 a manifest lists for a file of text ``body``."""
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def described_part(pages: Sequence[Tuple[str, str, str, bool, str]],
                   texts: Optional[Mapping[str, str]] = None) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """A data screens part and its files: ``pages`` is ``(id, path, label, menu, document)`` each; ``texts`` gives
    each document's text (by default the example page). Every document is listed once, in order."""
    documents = list(dict.fromkeys(page[4] for page in pages))
    files = {path: (texts or {}).get(path, page_text(example_page())) for path in documents}
    part = {"socket": "screens", "form": "data",
            "files": [{"path": path, "sha256": sha256(body)} for path, body in files.items()],
            "pages": [{"id": page_id, "path": path, "label": label, "menu": menu, "document": document}
                      for page_id, path, label, menu, document in pages]}
    return part, files


INCIDENT_PAGES = (
    ("incidents", "", "Incidents", True, "pages/incidents.json"),
    ("incident", "incident", "Incident", False, "pages/incident.json"),
    ("new-incident", "incident/new", "New incident", False, "pages/new-incident.json"),
)


def copied(document: Mapping[str, Any]) -> Dict[str, Any]:
    """A deep copy, to check that a function left its argument as it was."""
    return copy.deepcopy(dict(document))
