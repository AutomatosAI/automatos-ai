"""PRD-312: a module that brings agents, room kinds and records with a room field, for the tests."""
from __future__ import annotations

import json
import uuid
from types import SimpleNamespace
from typing import Any, Dict, Optional, Sequence

from core.models.core import BoardTask
from services.module_host import switching
from services.module_host.packages import Actor
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd290_w1_brings as b
from tests import helpers_prd290_w2_rooms as r

RECORDS_FILE = "parts/records/incidents.json"


def _type(name: str, *fields: Dict[str, Any]) -> Dict[str, Any]:
    title = {"name": "title", "label": "Title", "type": "text", "required": True}
    return {"name": name, "label": name.capitalize(), "title": "title", "fields": [title, *fields]}


RECORDS = {"format": "automatos-records/v1",
           "types": [_type("incident", {"name": "room", "label": "Room", "type": "room"}), _type("note")]}


def _guarded(mid: str, permissions: Optional[Sequence[str]]) -> Dict[str, Any]:
    """The records file. A module with no ``read`` permission guards its types with ``manage`` alone."""
    if permissions is None or f"{mid}:read" in permissions:
        return RECORDS
    keys = {"read": "manage", "change": "manage"}
    return {**RECORDS, "types": [{**kind, "keys": keys} for kind in RECORDS["types"]]}


def incident_module(*, name: str = "Incident Desk", mid: Optional[str] = None,
                    permissions: Optional[Sequence[str]] = None) -> SimpleNamespace:
    """The crew module of PRD-290 with its kinds ``review`` and ``watch``, a skill of Auto's, and two record types:
    ``incident``, which keeps a room, and ``note``, which keeps none."""
    module = r.crew_with_rooms(mid)
    records = {RECORDS_FILE: json.dumps(_guarded(module.id, permissions))}
    parts = [h.data_part("records", records), *module.manifest["module"]["parts"]]
    raw = h.manifest(module.id, parts=parts, scopes=(), name=name, permissions=permissions)
    return SimpleNamespace(id=module.id, ids=module.ids, files={**records, **module.files}, manifest=raw)


def switched_on(db, ws, module: SimpleNamespace) -> SimpleNamespace:
    """``module`` added and switched on in ``ws``."""
    module.package = b.add(db, ws, module)
    switching.switch_on(db, Actor(workspace_id=ws, user_id=None), module.package, [])
    return module


def ticket(db, ws, seq: int, title: str = "Checkout is down") -> BoardTask:
    task = BoardTask(workspace_id=ws, title=title, description="Two payments failed.", status="inbox",
                     priority="medium", review_mode="auto", source_type="webhook", workspace_seq=seq)
    db.add(task)
    db.commit()
    return task


def asked_by(user_id: Optional[int], **params: Any) -> Dict[str, Any]:
    """A call's params with what the server adds: who it is made for, and a turn of its own."""
    return {"_driving_user_id": user_id, "_turn_id": f"turn-{uuid.uuid4().hex}", **params}
