"""A room's kind: core's two, or one a module that is on brings (PRD-289 D3; PRD-290 §5.4, US-201, D7).

* **Core's kinds** are ``channel`` and ``standup`` (``core.models.rooms.CORE_ROOM_KINDS``).
* **A module's kind** is ``<module id>/<name>``, declared in the module's ``rooms`` file
  (``module_host.room_kinds``). It is offered, and a room of it is made, only while the module is on in the
  workspace: present, allowed, not read-only, and switched on (``states.ON``). With the module off, no room of the
  kind is made (``KindRefused``); a room of it that exists stays as it is, and is read as any room is.
* **Who is in it.** A person makes the room, as any room (D7): this module only says which agents the kind adds.
  Each agent the kind names joins as the workspace's copy of that agent document, and Auto joins when the kind says
  ``auto``, each only where it may be a member (``eligibility.check_agent``). An agent the kind names that the
  workspace has no copy of, a copy that is paused (its module was off) or one that may not join is left out, and so
  is an agent past the room's limits; each one left out is reported by name with the reason.

* **What a room of a kind shows.** ``kind_label``: core's label for core's kinds; a module's kind's label from the
  module's stored package, whether or not the module is on (a room of the kind outlives the module being off); when
  that cannot be read, the kind's own name, the part after ``/``. A room never shows the whole ``<module id>/<name>``.

``offered_kinds`` is what the Rooms page offers; ``kind_agents`` what a kind adds. Nothing here writes.
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from sqlalchemy.orm import Session

from core.models.rooms import CORE_ROOM_KINDS, ROOM_KIND_CHANNEL, ROOM_KIND_STANDUP, WorkspaceRoomKindCrew
from services.module_host.errors import ManifestRefused
from services.module_host.room_kinds import KIND_SEPARATOR, RoomKind, split_kind, stored_room_kinds
from services.rooms.eligibility import JoinRefused, check_agent

logger = logging.getLogger(__name__)

CORE_KIND_LABELS: Dict[str, str] = {ROOM_KIND_CHANNEL: "Channel", ROOM_KIND_STANDUP: "Stand-up"}
AUTO_NAME = "Auto"

NOT_A_KIND = "That kind of room is not one this workspace has."
MODULE_OFF = ("Rooms of the kind {kind} come from the module {module}, which is not on in this workspace. A "
              "workspace manager can switch it on in Settings > Modules.")
NO_SUCH_KIND = "The module {module} has no room kind {name}."
NOT_HERE = "This workspace has no copy of that agent. Switch its module on again to bring it."
AGENT_REMOVED = "That agent is no longer in this workspace."
AUTO_NOT_HERE = "Auto is not set up in this workspace yet."
_UNSET: Any = object()


class KindRefused(ValueError):
    """A room kind that cannot be made now; its message is one sentence for the person asking."""


@dataclass(frozen=True)
class LeftOut:
    """An agent a kind names that did not join, by name, and why."""

    name: str
    reason: str

    def view(self) -> Dict[str, str]:
        """``{name, reason}``, as the create answer reports it."""
        return {"name": self.name, "reason": self.reason}


@dataclass(frozen=True)
class KindAgent:
    """An agent of the workspace a kind adds: its id and its name."""

    id: int
    name: str


@dataclass(frozen=True)
class KindAgents:
    """What a kind adds: the agents that may join, in the kind's order (Auto last), and those left out."""

    agents: Tuple[KindAgent, ...] = ()
    left_out: Tuple[LeftOut, ...] = ()


def is_core_kind(kind: str) -> bool:
    """Whether ``kind`` is one of core's own."""
    return kind in CORE_ROOM_KINDS


def _workspace_uuid(workspace_id: Any) -> uuid.UUID:
    return workspace_id if isinstance(workspace_id, uuid.UUID) else uuid.UUID(str(workspace_id))


def kinds_on(db: Session, workspace_id: Any) -> Tuple[RoomKind, ...]:
    """The kinds of every module on in the workspace, by module id, each module's in its manifest's order."""
    from services.module_host.states import ON, states_for_workspace

    kinds: Tuple[RoomKind, ...] = ()
    for state in states_for_workspace(db, workspace_id):
        if state.state == ON:
            left_out = tuple(part for part, _absent in state.left_out)
            kinds += stored_room_kinds(db, state.package, state.manifest, left_out)
    return kinds


def offered_kinds(db: Session, workspace_id: Any) -> List[Dict[str, Any]]:
    """Core's kinds, then the kinds of the modules on in the workspace, as the Rooms page offers them.

    Each module kind includes its effective ``crew`` (``[{id, name, purpose, is_auto}]``), ``is_custom_crew``, and
    ``suggestion_changed`` (PRD-297 §5.6, US-301/US-302).
    """
    from services.rooms.crews import crew_rows_for_workspace, kind_crew_preview

    core = [{"name": kind, "label": CORE_KIND_LABELS[kind], "module": None, "auto": False, "agents": 0}
            for kind in CORE_ROOM_KINDS]
    module_kinds = kinds_on(db, workspace_id)
    if not module_kinds:
        return core
    rows = crew_rows_for_workspace(db, workspace_id)
    return core + [
        {**kind.view(), **kind_crew_preview(db, workspace_id, kind, row=rows.get(kind.kind))}
        for kind in module_kinds
    ]


def kind_of(db: Session, workspace_id: Any, kind: str) -> RoomKind:
    """The module's kind ``kind`` names, while its module is on in the workspace; ``KindRefused`` otherwise."""
    from services.module_host.packages import package_of
    from services.module_host.states import ON, state_of

    split = split_kind(kind)
    if split is None:
        raise KindRefused(NOT_A_KIND)
    module_id, name = split
    package = package_of(db, module_id)
    state = state_of(db, workspace_id, package) if package is not None else None
    if state is None or state.state != ON:
        raise KindRefused(MODULE_OFF.format(kind=kind, module=module_id))
    left_out = tuple(part for part, _absent in state.left_out)
    found = next((item for item in stored_room_kinds(db, package, state.manifest, left_out) if item.name == name),
                 None)
    if found is None:
        raise KindRefused(NO_SUCH_KIND.format(module=module_id, name=name))
    return found


def kind_labels(db: Session, kinds: Iterable[Any]) -> Dict[Any, str]:
    """Each distinct kind of ``kinds`` with the label a room of it shows (``kind_label``), each read once."""
    return {kind: kind_label(db, kind) for kind in dict.fromkeys(kinds)}


def kind_label(db: Session, kind: Any) -> str:
    """The label a room of ``kind`` shows (module docstring): core's own; a module's kind's from the stored package,
    the module on or off; else the part of the kind after ``/``. Never the module's id."""
    if kind in CORE_KIND_LABELS:
        return CORE_KIND_LABELS[kind]
    split = split_kind(kind)
    if split is None:
        text = kind if isinstance(kind, str) else ""
        return text.partition(KIND_SEPARATOR)[2] or text
    found = _stored_kind(db, *split)
    return found.label if found is not None else split[1]


def kind_heading(db: Session, kind: Any) -> Optional[Tuple[str, Optional[str]]]:
    """For a module's room kind (PRD-297 §5.2, US-102): ``(kind label, module display name or None)`` for a room
    turn's opening lines. None for core's plain kinds (``channel``, ``standup``) or anything that is not a module's
    kind. Never returns an id."""
    if kind in CORE_KIND_LABELS:
        return None
    split = split_kind(kind)
    if split is None:
        return None
    module_id, name = split
    found, module_name = _stored_kind_with_module(db, module_id, name)
    return (found.label if found is not None else name, module_name)


def _stored_kind_with_module(db: Session, module_id: str, name: str) -> Tuple[Optional[RoomKind], Optional[str]]:
    """The kind ``name`` and the module's display name from its stored package, whether or not the module is on."""
    from services.module_host.packages import manifest_of, package_of

    package = package_of(db, module_id)
    if package is None:
        return None, None
    try:
        manifest = manifest_of(package)
    except ManifestRefused as refused:
        logger.warning("[rooms] the manifest of %s no longer reads (%s): its room kinds show their own names",
                       module_id, refused.message)
        return None, None
    found = next((item for item in stored_room_kinds(db, package, manifest) if item.name == name), None)
    return found, manifest.name or None


def _stored_kind(db: Session, module_id: str, name: str) -> Optional[RoomKind]:
    """The kind ``name`` of the module's stored package, whether or not the module is on anywhere; None when the
    install holds no package for it, its manifest no longer reads (logged), or it has no such kind."""
    found, _module_name = _stored_kind_with_module(db, module_id, name)
    return found


def resolve_agent_ids(
    db: Session,
    workspace_id: Any,
    agent_ids: Sequence[int],
    *,
    include_auto: bool = False,
) -> KindAgents:
    """Resolve explicit workspace ``agent_ids`` (plus optional Auto) through the same eligibility and pause checks."""
    from core.models.core import Agent

    workspace = _workspace_uuid(workspace_id)
    unique_ids = list(dict.fromkeys(int(aid) for aid in agent_ids))
    rows = (
        db.query(Agent).filter(Agent.id.in_(unique_ids), Agent.workspace_id == workspace).all()
        if unique_ids
        else []
    )
    by_id = {int(row.id): row for row in rows}
    candidates: List[Tuple[str, Any]] = []
    seen_ids = set()
    for aid in unique_ids:
        agent = by_id.get(aid)
        if agent is not None:
            seen_ids.add(int(agent.id))
            candidates.append((agent.name, agent))
        else:
            candidates.append((f"Agent #{aid}", None))
    if include_auto:
        auto = _auto(db, workspace)
        if auto is None or int(auto.id) not in seen_ids:
            candidates.append((AUTO_NAME, auto))
    return _sorted(db, workspace, candidates, missing_reason=AGENT_REMOVED)


def kind_agents(
    db: Session,
    workspace_id: Any,
    kind: RoomKind,
    *,
    crew_row: Any = _UNSET,
    include_auto_override: Optional[bool] = None,
) -> KindAgents:
    """The agents ``kind`` adds in the workspace (PRD-297 §5.6: workspace crew if set, else suggested crew),
    and those left out with the reason."""
    from services.marketplace_bundles.module_items import source_agents

    workspace = _workspace_uuid(workspace_id)
    saved = (
        db.query(WorkspaceRoomKindCrew)
        .filter(WorkspaceRoomKindCrew.workspace_id == workspace, WorkspaceRoomKindCrew.room_kind == kind.kind)
        .first()
        if crew_row is _UNSET
        else crew_row
    )
    if saved is not None:
        use_auto = bool(saved.include_auto) if include_auto_override is None else bool(include_auto_override)
        return resolve_agent_ids(db, workspace, saved.agent_ids or (), include_auto=use_auto)

    sources = source_agents(db, kind.module_id)
    candidates: List[Tuple[str, Any]] = []
    for external_id in kind.agents:
        source = sources.get(external_id)
        copy = _workspace_copy(db, workspace, source) if source is not None else None
        candidates.append((source.name if source is not None else external_id, copy))
    use_auto = kind.auto if include_auto_override is None else bool(include_auto_override)
    if use_auto:
        candidates.append((AUTO_NAME, _auto(db, workspace)))
    return _sorted(db, workspace, candidates)


def _workspace_copy(db: Session, workspace: uuid.UUID, source: Any) -> Any:
    """The workspace's copy of the agent document ``source``, or None; of two copies, always the first made (the
    lowest id), so a kind adds the same agent on every read."""
    from core.models.core import Agent

    return (db.query(Agent)
            .filter(Agent.cloned_from_id == source.id, Agent.workspace_id == workspace, Agent.owner_type == "workspace")
            .order_by(Agent.id).first())


def _auto(db: Session, workspace: uuid.UUID) -> Any:
    from services.orchestrator_auto_agent import auto_row

    return auto_row(db, workspace)


def _sorted(
    db: Session,
    workspace: uuid.UUID,
    candidates: List[Tuple[str, Any]],
    *,
    missing_reason: str = NOT_HERE,
) -> KindAgents:
    """Each candidate that may join, and each one left out with the reason."""
    agents: List[KindAgent] = []
    left_out: List[LeftOut] = []
    for name, agent in candidates:
        reason = _why_not(db, workspace, name, agent, missing_reason=missing_reason)
        if reason is None:
            agents.append(KindAgent(id=int(agent.id), name=agent.name))
        else:
            left_out.append(LeftOut(name=getattr(agent, "name", None) or name, reason=reason))
    return KindAgents(agents=tuple(agents), left_out=tuple(left_out))


def _why_not(
    db: Session,
    workspace: uuid.UUID,
    name: str,
    agent: Any,
    *,
    missing_reason: str = NOT_HERE,
) -> Any:
    """Why ``agent`` may not join a room of the workspace; None when it may."""
    from services.module_host.module_paused import agent_pause_refusal

    if agent is None:
        return AUTO_NOT_HERE if name == AUTO_NAME else missing_reason
    paused = agent_pause_refusal(db, agent)
    if paused is not None:
        return paused
    try:
        check_agent(db, workspace, agent.id)
    except JoinRefused as refused:
        return str(refused)
    return None


__all__ = [
    "AGENT_REMOVED", "AUTO_NAME", "CORE_KIND_LABELS", "KindAgent", "KindAgents", "KindRefused", "LeftOut",
    "MODULE_OFF", "NOT_HERE", "NO_SUCH_KIND", "is_core_kind", "kind_agents", "kind_heading", "kind_label",
    "kind_labels", "kind_of", "kinds_on", "offered_kinds", "resolve_agent_ids",
]
