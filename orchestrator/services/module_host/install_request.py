"""A workspace manager asks for a module the install does not have yet (PRD-288 §4.4, §9.3; US-105).

``request_install`` files one board ticket in the workspace that asks for the module, for a module
the workspace is allowed to use and the install does not have (anything else is refused, with why):

* it goes in the Inbox, with ``review_mode`` ``human``: a person installs a module, never an agent;
* it is tagged ``module-install`` and ``module:<id>``, and its title names the module and its version;
* its description says what the install is missing (presence's own sentence) and the change that adds
  each piece: files are added with the package's route; a service part names its chart and images,
  which the operator installs and then confirms; a built-in part arrives with a release of core;
* ``source_type`` is ``module_install`` and ``source_id`` the module's id, as the in-process filers
  name theirs (``api/agent_execute.py``: ``api`` and the request's key; ``services/proactive/
  start_ticket.py``: ``suggestion`` and its id). Nothing reads source types as a closed list:
  ``USER_CREATABLE_SOURCE_TYPES`` only limits what a request body may name, and the board's other
  readers match the values they own.

It is filed through the board's own ``file_ticket`` (``api/board_task_create.py``), whose ``attach``
sets the workspace row's ``install_request_task_id`` and adds the audit row, so the ticket and the
row commit together, under the lock on the workspace's row (``switching.locked_choice``). Asking again
while that ticket is open (not in ``rows.ENDED_TICKET_STATUSES``) answers the same ticket.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from core.models.core import BoardTask
from services.module_host.manifest import files_complete
from services.module_host.module_keys import module_tag
from services.module_host.packages import Actor, audit_row
from services.module_host.presence import FORM_SERVICE, has_built_in_part
from services.module_host.rows import ENDED_TICKET_STATUSES
from services.module_host.states import ModuleState
from services.module_host.switching import locked_choice
from services.ticket_numbers import ticket_number

INSTALL_REQUESTED = "module:install_requested"
INSTALL_TAG = "module-install"
SOURCE_TYPE = "module_install"
REVIEW_BY_A_PERSON = "human"

TITLE = "Install the module {name} {version} ({module})"
MISSING = "{reason} Asked for by a manager of this workspace."
STEPS_HEADING = "What adds it:"
FILES_STEP = ("Add its files: an operator sends its package, the manifest with every file it lists, to "
              "PUT /api/modules/{module}/package.")
SERVICE_STEP = ("Install its {socket} service: the chart {chart} with the images {images}. Then the operator "
                "confirms its services run (services_confirmed, sent with its package).")
BUILT_IN_STEP = ("Its built-in part arrives with a release of Automatos core: update this install to a release "
                 "that carries {module} {version}.")

NOT_ALLOWED = "{module} can't be asked for. {reason}"
ALREADY_HERE = "{module} is already on this install: switch it on instead of asking for it."


class InstallRequestRefused(Exception):
    """An install request the host refuses; ``message`` is one sentence for a person. Nothing was filed."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


@dataclass(frozen=True)
class InstallRequest:
    """The ticket that asks for the module, and whether it was already filed."""

    task_id: int
    number: Optional[str]
    already_filed: bool

    def as_answer(self) -> Dict[str, Any]:
        """``{task_id, number, already_filed}``, as the route answers it (§9.3)."""
        return {"task_id": self.task_id, "number": self.number, "already_filed": self.already_filed}


def request_install(db: Session, ctx: Any, actor: Actor, state: ModuleState) -> InstallRequest:
    """File the ticket that asks for ``state``'s module in the actor's workspace, or answer the open one.
    ``InstallRequestRefused`` for a module the workspace may not use or the install already has."""
    from api.board_task_create import file_ticket  # the board's one filer; imported here, as agent_execute does

    _check_askable(state)
    choice = locked_choice(db, actor.workspace_id, state.module_id, create=True)
    open_ticket = _open_ticket(db, actor.workspace_id, choice.install_request_task_id)
    if open_ticket is not None:
        db.commit()  # nothing changed; this ends the transaction and its lock
        return InstallRequest(task_id=open_ticket.id, number=ticket_number(db, open_ticket), already_filed=True)

    def attach(session: Session, task: BoardTask) -> None:
        """The row names the ticket, and the audit row is added: both commit with the ticket."""
        choice.install_request_task_id = task.id
        session.add(audit_row(actor, INSTALL_REQUESTED, state.module_id,
                              {"version": state.package.version, "task_id": task.id}, name=state.manifest.name))

    task = file_ticket(db, ctx, ticket_columns(db, actor.workspace_id, state), attach=attach)
    return InstallRequest(task_id=task.id, number=ticket_number(db, task), already_filed=False)


def ticket_columns(db: Session, workspace_id: Any, state: ModuleState) -> Dict[str, Any]:
    """The ticket's columns: checked by the board's own ``new_ticket_columns``, then named as the host's."""
    from api.board_task_create import new_ticket_columns

    manifest = state.manifest
    columns = new_ticket_columns(db, workspace_id, {
        "title": TITLE.format(name=manifest.name, version=state.package.version, module=manifest.id),
        "description": describe(state), "review_mode": REVIEW_BY_A_PERSON,
        "tags": [INSTALL_TAG, module_tag(manifest.id)],
    })
    return {**columns, "source_type": SOURCE_TYPE, "source_id": manifest.id}


def describe(state: ModuleState) -> str:
    """What the install is missing, and the change that adds each piece."""
    steps = "\n".join(f"- {step}" for step in install_steps(state))
    return f"{MISSING.format(reason=state.present.reason)}\n\n{STEPS_HEADING}\n{steps}"


def install_steps(state: ModuleState) -> List[str]:
    """One step for each missing piece: the files, each unconfirmed service part, a built-in part."""
    manifest, package = state.manifest, state.package
    steps = [] if files_complete(manifest, package.files or {}) else [FILES_STEP.format(module=manifest.id)]
    if not package.services_confirmed:
        steps += [SERVICE_STEP.format(socket=part.socket, chart=part.chart, images=", ".join(part.images))
                  for part in manifest.parts if part.form == FORM_SERVICE]
    if has_built_in_part(manifest):
        steps.append(BUILT_IN_STEP.format(module=manifest.id, version=package.version))
    return steps


def _check_askable(state: ModuleState) -> None:
    """Only a module the workspace may use and the install does not have may be asked for."""
    if not state.allowed.value:
        raise InstallRequestRefused(NOT_ALLOWED.format(module=state.module_id, reason=state.allowed.reason))
    if state.present.value:
        raise InstallRequestRefused(ALREADY_HERE.format(module=state.module_id))


def _open_ticket(db: Session, workspace_id: Any, task_id: Optional[int]) -> Optional[BoardTask]:
    """The workspace's install-request ticket while it is open, or None."""
    if task_id is None:
        return None
    task = db.query(BoardTask).filter(BoardTask.id == task_id, BoardTask.workspace_id == workspace_id).first()
    return None if task is None or task.status in ENDED_TICKET_STATUSES else task


__all__ = [
    "INSTALL_REQUESTED", "INSTALL_TAG", "SOURCE_TYPE", "InstallRequest", "InstallRequestRefused", "describe",
    "install_steps", "request_install", "ticket_columns",
]
