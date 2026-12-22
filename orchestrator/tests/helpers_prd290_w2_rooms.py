"""PRD-290 Wave 2 (US-201) — a crew module that also brings room kinds, for the tests.

``crew_with_rooms`` is Wave 1's crew module (two agent documents, a Playbook and a skill,
``helpers_prd290_w1_brings.crew_files``) with a ``rooms`` data part whose one file is ``rooms_doc``'s document:
by default the kind ``review`` (both agents, and Auto) and the kind ``watch`` (the watchkeeper only).
"""
from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional

from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd290_w1_brings as b

ROOMS_PATH = "parts/rooms/kinds.json"
ITEM_SOCKET = "marketplace-item"


def kind(name: str, label: str, agents: List[str], auto: Optional[bool] = None) -> Dict[str, Any]:
    made: Dict[str, Any] = {"name": name, "label": label, "agents": list(agents)}
    if auto is not None:
        made["auto"] = auto
    return made


def rooms_doc(kinds: List[Mapping[str, Any]]) -> str:
    return json.dumps({"format": "automatos-room-kinds/v1", "kinds": list(kinds)})


def default_kinds(ids: SimpleNamespace) -> List[Dict[str, Any]]:
    return [kind("review", "Review", [ids.watch, ids.mate], auto=True), kind("watch", "Watch", [ids.watch])]


def manifest_of(mid: str, item_files: Mapping[str, str], rooms_files: Mapping[str, str]) -> dict:
    parts = [h.data_part(ITEM_SOCKET, item_files), h.data_part("rooms", rooms_files)]
    return h.manifest(mid, parts=parts, scopes=())


def crew_with_rooms(mid: Optional[str] = None, kinds: Optional[List[Mapping[str, Any]]] = None) -> SimpleNamespace:
    """The crew module with a rooms part: its id, document ids, manifest and all its files."""
    mid = mid or h.module_id()
    ids = SimpleNamespace(watch=b.external_id(), mate=b.external_id(), playbook=b.external_id())
    item_files = b.crew_files(ids.watch, ids.mate, ids.playbook)
    rooms_files = {ROOMS_PATH: rooms_doc(default_kinds(ids) if kinds is None else list(kinds))}
    return SimpleNamespace(id=mid, ids=ids, files={**item_files, **rooms_files},
                           manifest=manifest_of(mid, item_files, rooms_files))


def with_rooms_text(module: SimpleNamespace, body: str) -> SimpleNamespace:
    """``module`` with its rooms file replaced by ``body`` (the manifest lists the new text's digest)."""
    item_files = {path: text for path, text in module.files.items() if path != ROOMS_PATH}
    rooms_files = {ROOMS_PATH: body}
    return SimpleNamespace(id=module.id, ids=module.ids, files={**item_files, **rooms_files},
                           manifest=manifest_of(module.id, item_files, rooms_files))
