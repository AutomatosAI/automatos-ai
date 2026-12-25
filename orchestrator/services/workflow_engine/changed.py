"""What a run has changed outside: which yes it rested on, the audit row, and what a stop does not undo.

A change is ``unsettled`` from the moment it is sent until the other system, or a person, says whether it is there. While it is,
nobody may take it for made or for not made."""
from __future__ import annotations

from typing import Any, List, Optional

from core.workspaces.audit import AuditService
from services.workflow_engine import approvals, journal, words
from services.workflow_engine.checks import SPECS
from services.workflow_engine.format.graph import changes
from services.workflow_engine.format.spec import Step
from services.workflow_engine.marks import resource
from services.workflow_engine.moving import Moving

NOT_KNOWN = "Nobody knows yet whether this happened"
MAY_HAVE_BEGUN = "The run ended while somebody was asked to do this. They may have begun"


def made(moving: Moving, step: Step, *, by: Optional[int], **details: Any) -> None:
    """The audit row of a change that is there."""
    AuditService(moving.db).add(moving.run.workspace_id, by, "workflow_run:changed", **resource(moving.run), details=_about(moving, step, details))


def not_made(moving: Moving, step: Step, *, by: Optional[int], **details: Any) -> None:
    """The audit row of a change that was tried and is not there."""
    AuditService(moving.db).add(moving.run.workspace_id, by, "workflow_run:change_failed", **resource(moving.run),
                                details=_about(moving, step, details))


def nobody_knows(moving: Moving, step: Step, *, by: Optional[int], **details: Any) -> None:
    """The audit row of a change that was sent, or asked of a person, and may be there."""
    AuditService(moving.db).add(moving.run.workspace_id, by, "workflow_run:change_not_known", **resource(moving.run),
                                details=_about(moving, step, details))


def _about(moving: Moving, step: Step, details: Any) -> dict:
    return {"step": step["id"], "version": moving.run.version, **approvals.what(moving, step),
            "rests_on": moving.entry(step["id"]).get("rests_on", []), **details}


def listed(moving: Moving) -> List[str]:
    """What a stop does not undo: each change that was made outside, may have been made, or is being made by somebody now."""
    return [said for one in moving.graph.order if changes(moving.step(one), SPECS) and (said := _said(moving, moving.step(one)))]


def _said(moving: Moving, step: Step) -> Optional[str]:
    entry = moving.entry(step["id"])
    if entry.get("unsettled") or entry.get("why") == MAY_HAVE_BEGUN:
        return f"{approvals.what(moving, step)['says']}. {NOT_KNOWN}"
    if entry.get("state") == journal.DONE and entry.get("gave", {}).get("failed") is not True:
        return approvals.what(moving, step)["says"]
    if "people" in step and entry.get("state") == journal.WAITING and entry.get("began"):
        return f"{approvals.what(moving, step)['says']}. This was asked of {words.some(step['people'])}, who may have begun"
    return None
