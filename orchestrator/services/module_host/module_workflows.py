"""The ``workflows`` socket (PRD-320 US-404): the workflow files that a module brings.

A package is refused when a file could never be a workflow. Whether its checks are there is known only in a workspace, so that is looked at
when the module is switched on, after its connectors: a file that does not work there refuses the switch, and nothing is changed.
Switched off, the module's workflows start no runs (``services.workflow_engine.origin.module_is_off``). They stay, with their runs."""
from __future__ import annotations

from typing import Any, List, Mapping, Optional, Sequence

from sqlalchemy.orm import Session

from core.models.workflow_definitions import WorkflowDefinition
from services.module_host.errors import ManifestRefused
from services.module_host.manifest import WORKFLOWS_SOCKET as SOCKET
from services.module_host.manifest import Manifest

DOES_NOT_WORK = "The workflow file {path} does not work{line}: {why}."
NEEDS_A_PERSON = "{module} brings workflows, so a person has to switch it on: their name goes on what is saved."


def _paths(manifest: Manifest) -> List[str]:
    return [one.path for part in manifest.parts if part.socket == SOCKET for one in part.files]


def check_module_workflows(manifest: Manifest, files: Mapping[str, str]) -> None:
    """Raise ``ManifestRefused`` at the first file that no workspace could use."""
    from services.workflow_engine.format import BadWorkflow
    from services.workflow_engine.format.parse import name_without_the_checks

    named: dict[str, str] = {}
    for path in _paths(manifest):
        try:
            name = name_without_the_checks(files[path])
        except BadWorkflow as problem:
            raise ManifestRefused(SOCKET, _said(path, problem.line, problem.message)) from problem
        if name in named:
            raise ManifestRefused(SOCKET, f"The workflow files {named[name]} and {path} are both called {name}.")
        named[name] = path


def bring_workflows(db: Session, workspace_id: Any, package: Any, manifest: Manifest, person: Optional[int]) -> List[str]:
    """Save what the module brings, each as a new version when it changed. One that the package no longer has is archived. Returns the names."""
    paths = _paths(manifest)
    if not paths and not _of(db, workspace_id, manifest.id):
        return []
    if person is None:
        raise ManifestRefused(SOCKET, NEEDS_A_PERSON.format(module=manifest.id))
    from services.workflow_engine import store
    from services.workflow_engine.origin import Origin

    origin = Origin(of=lambda path: {"module": manifest.id, "version": package.version, "path": path},
                    note=f"From the module {manifest.id} {package.version}", module_id=manifest.id)
    good, results = store.load(db, workspace_id, [(path, str(package.files[path])) for path in paths], saved_by=person, dry_run=False, origin=origin)
    if not good:
        wrong = next(one for one in results if one.error)
        raise ManifestRefused(SOCKET, _said(wrong.path, wrong.line, str(wrong.error)))
    names = sorted(str(one.name) for one in results if one.path)  # the others are here, and the package has them no more
    _archive_what_left(db, workspace_id, manifest.id, names, person)
    return names


def _archive_what_left(db: Session, workspace_id: Any, module_id: str, names: Sequence[str], person: int) -> None:
    from services.workflow_engine import store

    for one in _of(db, workspace_id, module_id):
        if one.name not in names:
            store.set_archived(db, workspace_id, one.id, True, by=person)


def _of(db: Session, workspace_id: Any, module_id: str) -> List[WorkflowDefinition]:
    return db.query(WorkflowDefinition).filter(WorkflowDefinition.workspace_id == workspace_id, WorkflowDefinition.module_id == module_id).all()


def _said(path: str, line: Optional[int], why: str) -> str:
    return DOES_NOT_WORK.format(path=path, line=f", line {line}" if line else "", why=why.rstrip("."))
