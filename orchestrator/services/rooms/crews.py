"""A workspace's crew for a module room kind (PRD-297 Wave 3, §5.6, US-301, D2, D4).

A module's room kind names its **suggested crew** (``kind.agents`` and ``kind.auto``). A workspace manager
(``rooms:manage``) can replace that with the workspace's own crew, stored in ``workspace_room_kind_crews``:

* **With none set:** new rooms of the kind get the module's suggested crew, as before.
* **With a crew set:** new rooms of the kind get the workspace's saved ``agent_ids`` and ``include_auto``,
  checked through the same eligibility, pause and limit rules; anyone that cannot join is reported in ``left_out``.
* **D4 — joining a crew grants working with the module:** adding an agent to a kind's crew also records
  ``kind.module_id`` in its ``configuration.modules`` in the same transaction (unless it already works with the
  module via Auto, module ownership, or an existing grant), respecting ``config.AGENT_MAX_MODULES``. Taking an
  agent out of the crew leaves ``configuration.modules`` intact by default, reports ``still_working_with``, and
  accepts ``revoke_module_agent_ids`` so the UI can end the grant in the same step.
* **Newer package never overwrites a workspace's crew:** ``suggested_agents`` and ``suggested_auto`` snapshot
  what the package suggested when the crew was saved, so ``suggestion_changed`` flags when the package moved on
  and ``reset_kind_crew`` adopts the updated suggestion.
"""
from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified

from config import config
from core.models.core import Agent
from core.models.rooms import WorkspaceRoomKindCrew
from services.module_host.agent_modules import (
    CONFIG_KEY,
    agent_works_with,
    max_modules_per_agent,
    modules_named,
)
from services.module_host.module_paused import agent_pause_refusal, module_of
from services.module_host.room_kinds import RoomKind, full_kind
from services.orchestrator_auto_agent import is_workspace_auto
from services.rooms.audit import ROOM_CREW_RESET, ROOM_CREW_SET, commit_crew_audited
from services.rooms.eligibility import JoinRefused, check_agent
from services.rooms.kinds import (
    AUTO_NAME,
    KindAgents,
    _auto,
    _workspace_copy,
    _workspace_uuid,
    kind_agents,
    kind_of,
)
from services.rooms.roster import agent_purpose

AGENT_NOT_IN_WORKSPACE = "That agent is not an active agent of this workspace."
CREW_TOO_LARGE = "A room crew holds at most {limit} agents."
AGENT_MODULE_LIMIT = (
    "{name} already works with the maximum of {limit} modules, so it cannot be added to this crew."
)


class CrewRefused(ValueError):
    """A crew change that cannot be saved; its message is one sentence for the person asking."""


def crew_row(db: Session, workspace_id: Any, room_kind: str) -> Optional[WorkspaceRoomKindCrew]:
    """The workspace's saved crew row for ``room_kind``, or None."""
    workspace = _workspace_uuid(workspace_id)
    return (
        db.query(WorkspaceRoomKindCrew)
        .filter(WorkspaceRoomKindCrew.workspace_id == workspace, WorkspaceRoomKindCrew.room_kind == room_kind)
        .first()
    )


def crew_rows_for_workspace(db: Session, workspace_id: Any) -> Dict[str, WorkspaceRoomKindCrew]:
    """Every saved crew row of ``workspace_id``, keyed by ``room_kind``."""
    workspace = _workspace_uuid(workspace_id)
    rows = db.query(WorkspaceRoomKindCrew).filter(WorkspaceRoomKindCrew.workspace_id == workspace).all()
    return {row.room_kind: row for row in rows}


def is_suggestion_changed(row: Optional[WorkspaceRoomKindCrew], kind: RoomKind) -> bool:
    """Whether the package's suggested crew differs from the snapshot saved with ``row``."""
    if row is None:
        return False
    saved_agents = list(row.suggested_agents or ())
    if saved_agents != list(kind.agents):
        return True
    if row.suggested_auto is not None and bool(row.suggested_auto) != bool(kind.auto):
        return True
    return False


def _suggested_agent_entries(db: Session, workspace: uuid.UUID, kind: RoomKind) -> List[Dict[str, Any]]:
    """The module's suggested agents with their workspace copy metadata where present."""
    from services.marketplace_bundles.module_items import source_agents

    sources = source_agents(db, kind.module_id)
    entries: List[Dict[str, Any]] = []
    for external_id in kind.agents:
        source = sources.get(external_id)
        copy = _workspace_copy(db, workspace, source) if source is not None else None
        entries.append(
            {
                "id": int(copy.id) if copy is not None else None,
                "external_id": external_id,
                "name": copy.name if copy is not None else (source.name if source is not None else external_id),
                "purpose": agent_purpose(copy.job_title, copy.description) if copy is not None else None,
            }
        )
    return entries


def _suggested_copy_ids(db: Session, workspace: uuid.UUID, kind: RoomKind) -> List[int]:
    """The workspace copy ids of the module's suggested agents (in kind order, skipping missing copies)."""
    from services.marketplace_bundles.module_items import source_agents

    sources = source_agents(db, kind.module_id)
    ids: List[int] = []
    for external_id in kind.agents:
        source = sources.get(external_id)
        copy = _workspace_copy(db, workspace, source) if source is not None else None
        if copy is not None:
            ids.append(int(copy.id))
    return ids


def _crew_member_views(
    db: Session,
    workspace: uuid.UUID,
    kind: RoomKind,
    found: KindAgents,
    *,
    include_grant_flags: bool = False,
) -> List[Dict[str, Any]]:
    """Build crew member dicts ``{id, name, purpose, is_auto, ...}`` in ``found.agents`` order."""
    ids = [agent.id for agent in found.agents]
    if not ids:
        return []
    rows = db.query(Agent).filter(Agent.id.in_(ids), Agent.workspace_id == workspace).all()
    by_id = {int(row.id): row for row in rows}
    items: List[Dict[str, Any]] = []
    for member in found.agents:
        row = by_id.get(member.id)
        if row is None:
            continue
        is_auto = is_workspace_auto(row)
        entry: Dict[str, Any] = {
            "id": int(row.id),
            "name": row.name,
            "purpose": agent_purpose(row.job_title, row.description),
            "is_auto": is_auto,
        }
        if include_grant_flags:
            entry["is_module_agent"] = module_of(db, row, Agent) == kind.module_id
            entry["has_explicit_grant"] = kind.module_id in modules_named(row.configuration)
        items.append(entry)
    return items


def kind_crew_preview(
    db: Session,
    workspace_id: Any,
    kind: RoomKind,
    row: Optional[WorkspaceRoomKindCrew] = None,
) -> Dict[str, Any]:
    """Summary fields merged into ``offered_kinds`` for a module room kind (PRD-297 §5.6, US-302)."""
    workspace = _workspace_uuid(workspace_id)
    found = kind_agents(db, workspace, kind, crew_row=row)
    crew = _crew_member_views(db, workspace, kind, found, include_grant_flags=False)
    is_custom = row is not None
    auto_flag = bool(row.include_auto) if row is not None else kind.auto
    agent_count = sum(1 for member in crew if not member["is_auto"])
    return {
        "auto": auto_flag,
        "agents": agent_count,
        "crew": crew,
        "is_custom_crew": is_custom,
        "suggestion_changed": is_suggestion_changed(row, kind),
    }


def get_kind_crew(db: Session, workspace_id: Any, module_id: str, kind_name: str) -> Dict[str, Any]:
    """Full crew configuration and effective members for ``<module_id>/<kind_name>``."""
    workspace = _workspace_uuid(workspace_id)
    kind = kind_of(db, workspace, full_kind(module_id, kind_name))
    row = crew_row(db, workspace, kind.kind)
    found = kind_agents(db, workspace, kind, crew_row=row)
    crew = _crew_member_views(db, workspace, kind, found, include_grant_flags=True)
    if row is not None:
        effective_agent_ids = [int(aid) for aid in (row.agent_ids or ())]
        include_auto = bool(row.include_auto)
    else:
        effective_agent_ids = [member["id"] for member in crew if not member["is_auto"]]
        include_auto = bool(kind.auto)
    return {
        "room_kind": kind.kind,
        "module_id": kind.module_id,
        "kind_name": kind.name,
        "label": kind.label,
        "is_custom_crew": row is not None,
        "include_auto": include_auto,
        "agent_ids": effective_agent_ids,
        "crew": crew,
        "left_out": [item.view() for item in found.left_out],
        "suggested": {
            "agents": _suggested_agent_entries(db, workspace, kind),
            "auto": bool(kind.auto),
        },
        "suggestion_changed": is_suggestion_changed(row, kind),
        "max_agents": int(config.ROOM_MAX_AGENT_MEMBERS),
    }


def _normalize_agent_ids(
    db: Session,
    workspace: uuid.UUID,
    agent_ids: Sequence[int],
    include_auto: bool,
) -> Tuple[List[int], bool]:
    """Deduplicate ``agent_ids`` and separate Auto into ``include_auto`` so Auto is never counted twice."""
    unique: List[int] = list(dict.fromkeys(int(aid) for aid in agent_ids))
    auto = _auto(db, workspace)
    if auto is not None and int(auto.id) in unique:
        unique = [aid for aid in unique if aid != int(auto.id)]
        include_auto = True
    return unique, bool(include_auto)


def _validate_chosen_agents(
    db: Session,
    workspace: uuid.UUID,
    clean_ids: Sequence[int],
    include_auto: bool,
    *,
    previous_ids: frozenset[int] = frozenset(),
) -> Tuple[List[int], List[Agent]]:
    """Validate crew size and chosen agents; drop previously saved stale ids so saves are never trapped."""
    limit = int(config.ROOM_MAX_AGENT_MEMBERS)
    if not clean_ids:
        if include_auto and 1 > limit:
            raise CrewRefused(CREW_TOO_LARGE.format(limit=limit))
        return [], []
    rows = db.query(Agent).filter(Agent.id.in_(list(clean_ids)), Agent.workspace_id == workspace).all()
    by_id = {int(row.id): row for row in rows}
    valid_ids: List[int] = []
    chosen: List[Agent] = []
    for aid in clean_ids:
        agent = by_id.get(aid)
        refusal = _eligibility_error(db, workspace, aid, agent)
        if refusal is not None:
            if aid in previous_ids:
                continue
            raise CrewRefused(refusal)
        valid_ids.append(aid)
        chosen.append(agent)
    if len(valid_ids) + (1 if include_auto else 0) > limit:
        raise CrewRefused(CREW_TOO_LARGE.format(limit=limit))
    return valid_ids, chosen


def _eligibility_error(db: Session, workspace: uuid.UUID, aid: int, agent: Optional[Agent]) -> Optional[str]:
    if agent is None:
        return AGENT_NOT_IN_WORKSPACE
    paused = agent_pause_refusal(db, agent)
    if paused is not None:
        return paused
    try:
        check_agent(db, workspace, aid)
    except JoinRefused as refused:
        return str(refused)
    return None


def _agents_needing_grant(db: Session, module_id: str, chosen: Sequence[Agent]) -> List[Agent]:
    """Pre-validate AGENT_MAX_MODULES and return the chosen agents that need a new D4 module grant."""
    mod_limit = max_modules_per_agent()
    to_grant: List[Agent] = []
    for agent in chosen:
        if agent_works_with(db, agent, module_id):
            continue
        if len(modules_named(agent.configuration)) >= mod_limit:
            raise CrewRefused(AGENT_MODULE_LIMIT.format(name=agent.name, limit=mod_limit))
        to_grant.append(agent)
    return to_grant


def _apply_module_grants(module_id: str, to_grant: Sequence[Agent]) -> List[int]:
    """Append ``module_id`` to each agent's ``configuration.modules`` in the active transaction."""
    granted: List[int] = []
    for agent in to_grant:
        cfg = dict(agent.configuration or {})
        cfg[CONFIG_KEY] = [*modules_named(cfg), module_id]
        agent.configuration = cfg
        flag_modified(agent, "configuration")
        granted.append(int(agent.id))
    return granted


def _apply_module_revokes(
    db: Session,
    workspace: uuid.UUID,
    module_id: str,
    revoke_ids: Sequence[int],
    removable_ids: set[int],
) -> List[int]:
    """Remove ``module_id`` from ``configuration.modules`` only for agents removed from this crew."""
    targets = [aid for aid in dict.fromkeys(int(x) for x in revoke_ids) if aid in removable_ids]
    if not targets:
        return []
    revoked: List[int] = []
    for agent in db.query(Agent).filter(Agent.id.in_(targets), Agent.workspace_id == workspace).all():
        current_mods = list(modules_named(agent.configuration))
        if module_id not in current_mods:
            continue
        cfg = dict(agent.configuration or {})
        cfg[CONFIG_KEY] = [mid for mid in current_mods if mid != module_id]
        agent.configuration = cfg
        flag_modified(agent, "configuration")
        revoked.append(int(agent.id))
    return revoked


def _still_working_with(
    db: Session,
    workspace: uuid.UUID,
    module_id: str,
    removed_ids: Sequence[int],
) -> List[Dict[str, Any]]:
    """Removed agents that still carry an explicit ``configuration.modules`` grant for ``module_id``."""
    if not removed_ids:
        return []
    rows = db.query(Agent).filter(Agent.id.in_(list(removed_ids)), Agent.workspace_id == workspace).all()
    by_id = {int(row.id): row for row in rows}
    return [
        {"id": int(agent.id), "name": agent.name}
        for aid in removed_ids
        if (agent := by_id.get(aid)) is not None and module_id in modules_named(agent.configuration)
    ]


def _upsert_crew_row(
    db: Session,
    workspace: Any,
    kind: Any,
    existing: Optional[WorkspaceRoomKindCrew],
    clean_ids: Sequence[int],
    effective_auto: bool,
    actor_user_id: Optional[int],
) -> None:
    if existing is None:
        db.add(
            WorkspaceRoomKindCrew(
                workspace_id=workspace,
                room_kind=kind.kind,
                agent_ids=list(clean_ids),
                include_auto=effective_auto,
                suggested_agents=list(kind.agents),
                suggested_auto=bool(kind.auto),
                updated_by=actor_user_id,
            )
        )
        return
    existing.agent_ids = list(clean_ids)
    existing.include_auto = effective_auto
    existing.suggested_agents = list(kind.agents)
    existing.suggested_auto = bool(kind.auto)
    existing.updated_by = actor_user_id


def set_kind_crew(
    db: Session,
    workspace_id: Any,
    module_id: str,
    kind_name: str,
    *,
    agent_ids: Sequence[int],
    include_auto: bool = True,
    revoke_module_agent_ids: Sequence[int] = (),
    actor_user_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Save the workspace's crew for ``<module_id>/<kind_name>`` and apply PRD-297 D4 module grants.

    Everything — crew upsert, D4 module grants on newly added agents, optional revocations on removed
    agents, and the audit row — commits atomically in one transaction.
    """
    workspace = _workspace_uuid(workspace_id)
    kind = kind_of(db, workspace, full_kind(module_id, kind_name))
    existing = crew_row(db, workspace, kind.kind)
    prev_ids = (
        [int(aid) for aid in (existing.agent_ids or ())]
        if existing is not None
        else _suggested_copy_ids(db, workspace, kind)
    )
    clean_ids, effective_auto = _normalize_agent_ids(db, workspace, agent_ids, include_auto)
    valid_ids, chosen = _validate_chosen_agents(
        db, workspace, clean_ids, effective_auto, previous_ids=frozenset(prev_ids),
    )
    to_grant = _agents_needing_grant(db, kind.module_id, chosen)

    chosen_id_set = set(valid_ids)
    removed_ids = [aid for aid in prev_ids if aid not in chosen_id_set]
    granted_agent_ids = _apply_module_grants(kind.module_id, to_grant)
    revoked_agent_ids = _apply_module_revokes(
        db, workspace, kind.module_id, revoke_module_agent_ids, set(removed_ids),
    )
    _upsert_crew_row(db, workspace, kind, existing, valid_ids, effective_auto, actor_user_id)
    try:
        commit_crew_audited(
            db, workspace_id=workspace, room_kind=kind.kind, label=kind.label, actor_user_id=actor_user_id,
            action=ROOM_CREW_SET, details={
                "room_kind": kind.kind, "agent_ids": valid_ids, "include_auto": effective_auto,
                "granted_agent_ids": granted_agent_ids, "revoked_agent_ids": revoked_agent_ids,
            },
        )
    except IntegrityError:
        db.rollback()
        raise CrewRefused("That room kind's crew was just updated by someone else. Try again.") from None

    detail = get_kind_crew(db, workspace, module_id, kind_name)
    return {
        **detail,
        "granted_agent_ids": granted_agent_ids,
        "revoked_agent_ids": revoked_agent_ids,
        "still_working_with": _still_working_with(db, workspace, kind.module_id, removed_ids),
    }


def reset_kind_crew(
    db: Session,
    workspace_id: Any,
    module_id: str,
    kind_name: str,
    *,
    actor_user_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Delete the workspace's saved crew for ``<module_id>/<kind_name>`` so it adopts the module's suggestion."""
    workspace = _workspace_uuid(workspace_id)
    kind = kind_of(db, workspace, full_kind(module_id, kind_name))
    existing = crew_row(db, workspace, kind.kind)
    if existing is not None:
        db.delete(existing)
        commit_crew_audited(
            db, workspace_id=workspace, room_kind=kind.kind, label=kind.label, actor_user_id=actor_user_id,
            action=ROOM_CREW_RESET, details={"room_kind": kind.kind},
        )
    return get_kind_crew(db, workspace, module_id, kind_name)


__all__ = [
    "AGENT_MODULE_LIMIT",
    "AGENT_NOT_IN_WORKSPACE",
    "AUTO_NAME",
    "CREW_TOO_LARGE",
    "CrewRefused",
    "crew_row",
    "crew_rows_for_workspace",
    "get_kind_crew",
    "is_suggestion_changed",
    "kind_crew_preview",
    "reset_kind_crew",
    "set_kind_crew",
]
