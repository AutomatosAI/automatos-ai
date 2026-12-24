"""PRD-290 §5.2, US-103 (its second box) — a newer default of a module's agent or Playbook, shown and replaced.

A workspace's copy of a module's agent or Playbook is its own: a newer package never overwrites it (switching on
again reuses the copy). Every copy keeps the version of the document it was made from (``canonical.local_version``:
the document's version and the start of its revision, ``module_items``), so a copy whose version is not the stored
package's document's has a **newer default**.

``newer_defaults`` lists them for the module's row: per copy, the document's kind, key and name, the copy and the
two versions, and each compared field whose value differs (``AGENT_FIELDS``, ``PLAYBOOK_FIELDS``), with the copy's
value and the default's. A Playbook's steps are compared without the agent each step runs on (its id and its name,
``STEP_AGENT_KEYS``), which a copy remaps to the workspace's own copies. The module's source rows and the
workspace's copies are read once for the whole listing, not once per document. The copy's name and model are not compared: the name may be the workspace's own
(``-copy`` on a clash), and the model is the install rule's choice (``agent_install_model``), not the document's.

``replace_default`` replaces one copy's compared fields and version with the default's, in the caller's
transaction: the module's source row is written again from the stored document (``module_items``), the copy takes
its fields, and the shared installer's cascade adds what the newer document links (its skills, plugins and apps;
a Playbook's steps are put back on the workspace's copies of the module's agents), on a loop of its own
(``bring_guards.run_without_a_loop``: a ``RuntimeError`` from inside a running loop). Nothing the copy has is
deleted, and its status (paused or not) is kept. A Playbook whose newer document has a step on an agent the module
has not brought in yet (only switching on brings one) is refused: the cascade would put that step on another agent.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from sqlalchemy.orm import Session

from core.models.core import Agent, WorkflowTemplate
from services.marketplace_bundles import import_agents, import_playbooks, module_items
from services.module_host.bring_guards import run_without_a_loop
from services.module_host.brings import KIND_AGENT, KIND_PLAYBOOK, Brought
from services.workspace_prompts.gate import ungated

AGENT_FIELDS = ("description", "agent_type", "tags", "custom_persona_prompt", "use_custom_persona")
PLAYBOOK_FIELDS = ("description", "steps", "inputs", "outputs", "execution_config", "required_tools", "tags")
# What a copy remaps on each step to the workspace's own agent: never a difference from the default.
STEP_AGENT_KEYS = ("agent_id", "agent_name")
UNCHANGED_STATUSES = frozenset({"already_installed", "already_assigned", "skipped"})
WORKSPACE_OWNER = "workspace"
REPLACING = "Replacing a copy with its module's newer default"

NOTHING_NEWER = "There is no newer default of that {kind} for this workspace's copy."
AGENT_NOT_BROUGHT_IN = ("The newer default of the Playbook {name} runs a step on an agent the module has not added yet. "
                        "Switch the module off and on again to add it, then replace the Playbook.")


class DefaultRefused(ValueError):
    """A replacement that can't be made; ``message`` is one sentence for a person. Nothing was changed."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


@dataclass(frozen=True)
class FieldChange:
    """One compared field: the copy's value and the newer default's."""

    field: str
    current: Any
    default: Any


@dataclass(frozen=True)
class NewerDefault:
    """A copy of a module's agent or Playbook whose document is newer than the one it was made from."""

    kind: str
    key: str
    name: str
    copy: Any
    copy_version: Optional[str]
    new_version: Optional[str]
    fields: Tuple[FieldChange, ...]
    # What a replacement's cascade added to the workspace (its apps, plugins and skills), each ``{type, name,
    # status}``; empty on a row's listing.
    added: Tuple[Dict[str, str], ...] = ()

    def as_dict(self) -> Dict[str, Any]:
        """What the module's row shows for it."""
        return {"kind": self.kind, "key": self.key, "name": self.name, "copy_id": self.copy.id,
                "copy_name": self.copy.name, "copy_version": self.copy_version, "new_version": self.new_version,
                "fields": [{"field": change.field, "current": change.current, "default": change.default}
                           for change in self.fields]}


@dataclass(frozen=True)
class _Copies:
    """The module's source rows and the workspace's copies of them, each read once for a whole listing: the source
    agents by externalId, the source Playbooks by template id, and each source row's copy by the source's id."""

    agents: Mapping[str, Agent]
    playbooks: Mapping[str, WorkflowTemplate]
    copies: Mapping[Tuple[str, int], Any]


def _first_by_source(rows: Sequence[Any]) -> Dict[int, Any]:
    first: Dict[int, Any] = {}
    for row in rows:
        first.setdefault(row.cloned_from_id, row)
    return first


def _copies(db: Session, workspace_id: Any, module_id: str) -> _Copies:
    """``_Copies`` for the module in the workspace, in four reads, however many documents it brings."""
    agents = module_items.source_agents(db, module_id)
    playbooks = module_items.source_playbooks(db, module_id)
    agent_ids = [row.id for row in agents.values()]
    playbook_ids = [row.id for row in playbooks.values()]
    agent_copies = _first_by_source(db.query(Agent).filter(
        Agent.cloned_from_id.in_(agent_ids), Agent.workspace_id == workspace_id,
        Agent.owner_type == WORKSPACE_OWNER).order_by(Agent.id).all()) if agent_ids else {}
    playbook_copies = _first_by_source(db.query(WorkflowTemplate).filter(
        WorkflowTemplate.cloned_from_id.in_(playbook_ids), WorkflowTemplate.workspace_id == workspace_id,
        WorkflowTemplate.owner_type == WORKSPACE_OWNER).order_by(WorkflowTemplate.id).all()) if playbook_ids else {}
    copies = {**{(KIND_AGENT, source): row for source, row in agent_copies.items()},
              **{(KIND_PLAYBOOK, source): row for source, row in playbook_copies.items()}}
    return _Copies(agents=agents, playbooks=playbooks, copies=copies)


def newer_defaults(db: Session, workspace_id: Any, module_id: str, brought: Sequence[Brought]) -> List[NewerDefault]:
    """Each copy in the workspace whose module document is newer (module docstring), in the package's order. The
    module's source rows and the workspace's copies are read once (``_copies``), not once per document."""
    documents = [item for item in brought if item.kind in (KIND_AGENT, KIND_PLAYBOOK)]
    if not documents:
        return []
    known = _copies(db, workspace_id, module_id)
    found = [_newer(db, known, module_id, item) for item in documents]
    return [newer for newer in found if newer is not None]


def replace_default(db: Session, workspace_id: Any, user_id: Optional[int], module_id: str,
                    brought: Sequence[Brought], kind: str, key: str) -> NewerDefault:
    """Replace the copy of the module's ``kind`` ``key`` with its newer default (module docstring); what was
    replaced. ``DefaultRefused`` when the copy has no newer default, or a Playbook's needs an agent the module has
    not brought in. Flushed, never committed."""
    item = next((one for one in brought if one.kind == kind and one.key == key), None)
    newer = _newer(db, _copies(db, workspace_id, module_id), module_id, item) if item is not None else None
    if newer is None:
        raise DefaultRefused(NOTHING_NEWER.format(kind=kind))
    replacing = _replace_agent if kind == KIND_AGENT else _replace_playbook
    with ungated(db):  # PRD-307 §4.3: the module's own words, like a stored prompt's reset; it flushes
        added = replacing(db, workspace_id, user_id, module_id, item, newer.copy)
    return replace(newer, added=added)


def _newer(db: Session, known: _Copies, module_id: str, item: Brought) -> Optional[NewerDefault]:
    copy = _copy_of(known, module_id, item)
    if copy is None or copy.version == item.version:
        return None
    if item.kind == KIND_AGENT:
        current, default = _agent_values(copy), _agent_values(_document_agent(db, item))
    else:
        current, default = _playbook_values(copy), _playbook_values(_document_playbook(db, module_id, item))
    changes = tuple(FieldChange(field, current[field], default[field]) for field in current
                    if current[field] != default[field])
    return NewerDefault(kind=item.kind, key=item.key, name=item.name, copy=copy, copy_version=copy.version,
                        new_version=item.version, fields=changes)


def _copy_of(known: _Copies, module_id: str, item: Brought) -> Any:
    """The workspace's copy of the module's source row for ``item``, or None (never switched on, or no source)."""
    if item.kind == KIND_AGENT:
        source = known.agents.get(item.key)
    else:
        source = known.playbooks.get(module_items.module_template_id(module_id, item.key))
    return known.copies.get((item.kind, source.id)) if source is not None else None


def _document_agent(db: Session, item: Brought) -> Dict[str, Any]:
    """The columns the stored agent document gives a source row (and so a new copy)."""
    bundle = item.document
    parts = import_agents.resolved_parts(db, bundle[import_agents.ITEM_TYPE])
    return import_agents.agent_fields(bundle, item.version, bundle["publisher"]["name"], parts)


def _document_playbook(db: Session, module_id: str, item: Brought) -> Dict[str, Any]:
    """The columns the stored Playbook document gives a source row, its steps on the module's own agents."""
    bundle = item.document
    parts = import_playbooks.resolved_parts(db, bundle[import_playbooks.ITEM_TYPE],
                                            find_agent=module_items.module_agent_finder(module_id))
    return import_playbooks.playbook_fields(bundle, item.version, bundle["publisher"]["name"], parts)


def _value(row: Any, field: str) -> Any:
    return row.get(field) if isinstance(row, Mapping) else getattr(row, field, None)


def _agent_values(row: Any) -> Dict[str, Any]:
    values = {field: _value(row, field) for field in AGENT_FIELDS}
    return {**values, "tags": list(values["tags"] or []), "use_custom_persona": bool(values["use_custom_persona"])}


def _playbook_values(row: Any) -> Dict[str, Any]:
    values = {field: deepcopy(_value(row, field)) for field in PLAYBOOK_FIELDS}
    steps = values["steps"] if isinstance(values["steps"], list) else []
    return {**values, "steps": [_without_agent(step) for step in steps], "tags": list(values["tags"] or []),
            "required_tools": list(values["required_tools"] or [])}


def _without_agent(step: Any) -> Any:
    return {k: v for k, v in step.items() if k not in STEP_AGENT_KEYS} if isinstance(step, dict) else step


def _replace_agent(db: Session, workspace_id: Any, user_id: Optional[int], module_id: str, item: Brought,
                   copy: Agent) -> Tuple[Dict[str, str], ...]:
    """The copy takes the default's fields; what the installer's cascade added for it (its apps, plugins, skills)."""
    from services.package_installer import install_agent_from

    source = module_items.upsert_module_agent(db, module_id, item.document, item.revision)
    for field in AGENT_FIELDS:
        setattr(copy, field, deepcopy(getattr(source, field)))
    copy.version = source.version
    manifest = run_without_a_loop(REPLACING, lambda: install_agent_from(db, workspace_id, source, user_id))
    # the copy is reused, never overwritten
    return tuple({"type": reg.type, "name": reg.name, "status": reg.status} for reg in manifest.registrations
                 if reg.type != KIND_AGENT and reg.status not in UNCHANGED_STATUSES)


def _replace_playbook(db: Session, workspace_id: Any, user_id: Optional[int], module_id: str, item: Brought,
                      copy: WorkflowTemplate) -> Tuple[Dict[str, str], ...]:
    """The copy takes the default's fields and steps; what the cascade added for it (its helpers' apps, plugins,
    skills, and any agent it cloned)."""
    from modules.tools.discovery.cascade_installer import cascade_recipe_dependencies

    if any(step.get("needs_helper") for step in _document_playbook(db, module_id, item)["steps"]):
        raise DefaultRefused(AGENT_NOT_BROUGHT_IN.format(name=item.name))
    source = module_items.upsert_module_playbook(db, module_id, item.document, item.revision)
    for field in (*PLAYBOOK_FIELDS, "recommended_agents"):
        setattr(copy, field, deepcopy(getattr(source, field)))  # new objects: each column is written
    copy.version = source.version
    db.flush()
    cascade = run_without_a_loop(REPLACING, lambda: cascade_recipe_dependencies(
        db=db, workspace_id=workspace_id, marketplace_recipe=source, cloned_recipe=copy, user_id_int=user_id,
        remap_steps=True, helper_named=module_items.module_agent_named(module_id)))
    return _cascade_added(cascade)


def _cascade_added(cascade: Any) -> Tuple[Dict[str, str], ...]:
    """A cascade's additions, ``{type, name, status}`` each: the agents it cloned and the dependencies it installed."""
    cloned = [{"type": str(item.get("type")), "name": str(item.get("name") or item.get("id")), "status": "cloned"}
              for item in getattr(cascade, "cloned_items", None) or []]
    installed = [{"type": str(dep.get("type")), "name": str(dep.get("name") or ""),
                  "status": str(dep.get("status") or "installed")}
                 for dep in getattr(cascade, "installed_dependencies", None) or []
                 if dep.get("status") not in UNCHANGED_STATUSES]
    return tuple(cloned + installed)


__all__ = ["AGENT_FIELDS", "PLAYBOOK_FIELDS", "DefaultRefused", "FieldChange", "NewerDefault", "newer_defaults",
           "replace_default"]
