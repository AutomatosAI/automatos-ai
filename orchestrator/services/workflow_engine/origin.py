"""PRD-320 US-404 and US-405: a workflow whose file is kept somewhere else: in a module, or in the workspace's own repository.

One place changes a file, so two can never disagree (D11). What a module brought, only that module changes. Once a workspace keeps its
workflows in a repository, the screens and Auto only read them, and a person loads what the repository has. Running them, approving their
steps and saying that a version may run stay here, as with any other."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from core.models.workflow_definitions import WorkflowDefinition, WorkflowVersion
from core.models.workspaces import Workspace

SETTING = "workflow_repository"
OF_A_MODULE = "It came with the module {module}, and only that module changes it. To change it yourself, make a new workflow of your own from its file."
IN_A_REPOSITORY = "This workspace keeps its workflows in {repo}. Change the file there, and then load it on the Workflows page."
NEWER = " The module has a newer file for it. Switch the module off and on again to take that."
MODULE_IS_OFF = "It came with the module {module}, which is not on here, so it starts no runs."


class KeptElsewhere(ValueError):
    """This file is not changed here. The message says where it is."""


@dataclass(frozen=True)
class Repository:
    repo: str
    branch: str
    folder: str


@dataclass(frozen=True)
class Origin:
    """Where a set of files was read. ``of`` says it for one path, and stays with the version."""

    of: Callable[[str], Dict[str, Any]]
    note: str
    module_id: Optional[str] = None


def repository_of(db: Session, workspace_id: UUID) -> Optional[Repository]:
    settings = db.query(Workspace.settings).filter(Workspace.id == workspace_id).scalar()
    kept: Optional[Mapping[str, str]] = (settings or {}).get(SETTING)
    return Repository(kept["repo"], kept["branch"], kept["folder"]) if kept else None


def kept_elsewhere(db: Session, workspace_id: UUID, found: Optional[WorkflowDefinition] = None) -> Optional[str]:
    """Why this workflow, or a new one, is not written here. None when it is."""
    if found is not None and found.module_id is not None:
        return OF_A_MODULE.format(module=found.module_id) + (NEWER if _module_has_newer(db, found) else "")
    kept = repository_of(db, workspace_id)
    return IN_A_REPOSITORY.format(repo=kept.repo) if kept else None


def _module_has_newer(db: Session, found: WorkflowDefinition) -> bool:
    """An install takes a new package at once, and a workspace takes its workflows when the module is switched on."""
    from core.models.module_host import ModulePackage

    latest, package = db.get(WorkflowVersion, (found.id, found.latest_version)), db.get(ModulePackage, found.module_id)
    file = (package.files or {}).get((latest.came_from or {}).get("path")) if package and latest else None
    return file is not None and str(file) != latest.source


def refuse_if_kept_elsewhere(db: Session, workspace_id: UUID, found: Optional[WorkflowDefinition] = None) -> None:
    if (why := kept_elsewhere(db, workspace_id, found)) is not None:
        raise KeptElsewhere(why)


def module_is_off(db: Session, found: WorkflowDefinition) -> Optional[str]:
    """Why a module's workflow starts nothing now. It is asked at each start, so nothing has to be told when a module is switched off,
    removed or no longer allowed."""
    if found.module_id is None:
        return None
    from modules.tools.partner.offer import module_state

    state = module_state(db, found.workspace_id, found.module_id)
    return None if state is not None and not state.read_only else MODULE_IS_OFF.format(module=found.module_id)
