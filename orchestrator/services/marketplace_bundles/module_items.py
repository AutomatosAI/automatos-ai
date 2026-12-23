"""PRD-290 §5.2 (D2) — a module's own agents and Playbooks, as rows the module owns.

A module's ``marketplace-item`` part carries agent and Playbook documents of the bundle format the Marketplace
already checks. Each becomes a **source row** owned by the module: ``owner_type`` ``module``, ``owner_id`` the
module's id, no workspace. It is written by the same pieces a Sync writes a Cloud row with (``import_agents``'
``resolved_parts``, ``agent_fields`` and ``replace_links``; ``import_playbooks``' ``resolved_parts``,
``playbook_fields`` and ``validation_problem``), and differs in three ways:

* **no ``marketplace_cloud_items`` mapping**, so the Sync never finds it, and the Marketplace's refusal and
  name-clash rules (which hold among Marketplace rows) never meet it;
* **found by the module**: an agent by the externalId its configuration records (``SOURCE_KEY``), a Playbook by
  its template id, ``m-<module id>-<externalId>`` (unique across the install, as template ids are);
* **a Playbook's agents are the module's own**: a step's ``{"item": externalId}`` names one of the module's agent
  documents, found among the module's source rows (``module_agent_for_ref``), never a Marketplace row.

Every list the Marketplace serves filters ``owner_type == 'marketplace'``, so a source row is in none of them; it
is also not approved and not public. A workspace gets its own copy through the shared installer
(``package_installer.install_agent_from`` / ``install_playbook_from``). Writing a source row again (a newer package)
updates it in place; a workspace's copy is never touched here.

The version a source row carries is ``canonical.local_version`` (the document's version and the start of its
revision, K10), which every copy keeps: so a copy records exactly which document it was made from.

Rows are flushed, never committed: the caller's transaction (a switch on) commits them.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable, Dict, Mapping, Optional
from uuid import uuid4

from sqlalchemy import func
from sqlalchemy.orm import Session

from core.models.core import Agent, WorkflowTemplate
from services.marketplace_bundles import import_agents, import_playbooks
from services.marketplace_bundles.canonical import local_version
from services.marketplace_bundles.resolve import MODULE_OWNER, LocalAgent

SOURCE_KEY = "module_source"  # in a source agent's configuration: {"module": id, "external_id": externalId}
TEMPLATE_ID_FORMAT = "m-{module_id}-{external_id}"
ACTIVE = "active"
ITEM_REF = "item"


class SourceRefused(ValueError):
    """A module document that can't be written as a source row; ``message`` is one sentence for a person."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def module_template_id(module_id: str, external_id: str) -> str:
    """The template id of the module's Playbook ``external_id``."""
    return TEMPLATE_ID_FORMAT.format(module_id=module_id, external_id=external_id)


def source_agents(db: Session, module_id: str) -> Dict[str, Agent]:
    """The module's source agents, by the externalId each was written from."""
    rows = (db.query(Agent)
            .filter(Agent.owner_type == MODULE_OWNER, Agent.owner_id == module_id, Agent.workspace_id.is_(None))
            .order_by(Agent.id).all())
    found: Dict[str, Agent] = {}
    for row in rows:
        external_id = _external_id_of(row)
        if external_id is not None:
            found.setdefault(external_id, row)
    return found


def source_playbooks(db: Session, module_id: str) -> Dict[str, WorkflowTemplate]:
    """The module's source Playbooks, by template id."""
    rows = (db.query(WorkflowTemplate)
            .filter(WorkflowTemplate.owner_type == MODULE_OWNER, WorkflowTemplate.owner_id == module_id,
                    WorkflowTemplate.workspace_id.is_(None))
            .all())
    return {row.template_id: row for row in rows}


def _external_id_of(row: Agent) -> Optional[str]:
    source = (row.configuration or {}).get(SOURCE_KEY) if isinstance(row.configuration, dict) else None
    external_id = source.get("external_id") if isinstance(source, dict) else None
    return external_id if isinstance(external_id, str) else None


def upsert_module_agent(db: Session, module_id: str, bundle: Mapping[str, Any], revision: str) -> Agent:
    """Write the agent document ``bundle`` (validated; ``revision`` its canonical sha256) as the module's source
    row: new, or the existing one updated in place. Flushed. ``SourceRefused`` when its version can't be kept."""
    parts = import_agents.resolved_parts(db, bundle[import_agents.ITEM_TYPE])
    fields = import_agents.agent_fields(bundle, _version(bundle, revision), bundle["publisher"]["name"], parts)
    row = source_agents(db, module_id).get(bundle["externalId"])
    if row is None:
        row = Agent(public_id=uuid4(), owner_type=MODULE_OWNER, owner_id=module_id, workspace_id=None,
                    is_approved=False, is_featured=False, status=ACTIVE, slug=None,
                    configuration={SOURCE_KEY: {"module": module_id, "external_id": bundle["externalId"]}})
        db.add(row)
    for column, value in fields.items():
        setattr(row, column, value)
    db.flush()
    import_agents.replace_links(db, row.id, parts)
    db.flush()
    db.expire(row, ["skills", "assigned_plugins"])
    return row


def module_agent_finder(module_id: str) -> Callable[[Session, Mapping[str, Any]], Optional[LocalAgent]]:
    """A Playbook reference's finder for the module: ``{"item": externalId}`` is the module's own source agent
    written from that document; any other reference finds nothing."""

    def find(db: Session, ref: Mapping[str, Any]) -> Optional[LocalAgent]:
        external_id = ref.get(ITEM_REF)
        row = source_agents(db, module_id).get(external_id) if isinstance(external_id, str) else None
        return LocalAgent(row.id, row.name) if row is not None else None

    return find


def module_agent_named(module_id: str) -> Callable[[Session, str], Optional[Agent]]:
    """A Playbook install's helper finder for the module (``cascade_installer.cascade_recipe_dependencies``): the
    module's own source agent called ``name`` (any case), never a Marketplace row."""

    def named(db: Session, name: str) -> Optional[Agent]:
        return (db.query(Agent)
                .filter(Agent.owner_type == MODULE_OWNER, Agent.owner_id == module_id, Agent.workspace_id.is_(None),
                        func.lower(Agent.name) == name.lower())
                .order_by(Agent.id).first())

    return named


def upsert_module_playbook(db: Session, module_id: str, bundle: Mapping[str, Any], revision: str) -> WorkflowTemplate:
    """Write the Playbook document ``bundle`` as the module's source row, its steps on the module's own source
    agents (written first). Flushed. ``SourceRefused`` with the model's own words when a validator refuses it."""
    body = bundle[import_playbooks.ITEM_TYPE]
    parts = import_playbooks.resolved_parts(db, body, find_agent=module_agent_finder(module_id))
    fields = import_playbooks.playbook_fields(bundle, _version(bundle, revision), bundle["publisher"]["name"], parts)
    problem = import_playbooks.validation_problem(fields)
    if problem is not None:
        raise SourceRefused(import_playbooks.NOT_VALID.format(problem=problem))
    template_id = module_template_id(module_id, bundle["externalId"])
    row = source_playbooks(db, module_id).get(template_id)
    if row is None:
        row = WorkflowTemplate(
            template_id=template_id, owner_type=MODULE_OWNER, owner_id=module_id, workspace_id=None,
            template_definition=deepcopy(dict(import_playbooks.TEMPLATE_DEFINITION)), is_public=False,
            is_featured=False, is_system=False, is_approved=False,
        )
        db.add(row)
    for column, value in fields.items():
        setattr(row, column, value)
    db.flush()
    return row


def _version(bundle: Mapping[str, Any], revision: str) -> str:
    """The version a source row (and so every copy) carries: the document's version and its revision's start."""
    try:
        return local_version(bundle["version"], revision)
    except ValueError as error:
        raise SourceRefused(import_playbooks.BAD_VERSION) from error


__all__ = [
    "MODULE_OWNER", "SOURCE_KEY", "SourceRefused", "module_agent_finder", "module_agent_named", "module_template_id",
    "source_agents", "source_playbooks", "upsert_module_agent", "upsert_module_playbook",
]
