"""What a run has changed outside: which yes it rested on, the audit row, and what a stop does not undo.

A change is ``unsettled`` from the moment it is sent until the other system, or a person, says whether it is there. While it is,
nobody may take it for made or for not made."""
from __future__ import annotations

from typing import Any, List, Optional

from core.models.approval_grants import GrantStatus
from core.workspaces.audit import AuditService
from services.workflow_engine import approvals, cards, journal, repeat, words
from services.workflow_engine.format.spec import Step
from services.workflow_engine.format.values import in_text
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


def may_have_begun(moving: Moving, step: Step) -> bool:
    """Whether somebody has been asked to make this change, and has not said that they did not."""
    entry = moving.entry(step["id"])
    if not step.get("changes") or entry.get("state") != journal.WAITING or not entry.get("began"):
        return False
    last = moving.cards(step["id"])[-1]
    return last.status != GrantStatus.DENIED.value and last.details.get("answer") != cards.DID_NOT


def listed(moving: Moving) -> List[str]:
    """What a stop does not undo: each change that was made outside, may have been made, or is being made by somebody now."""
    found: List[str] = []
    for one in moving.graph.order:
        step = moving.step(one)
        if "repeat" in step:
            for key in repeat.attempt_entries(moving.run, one):
                inner = moving.step(key)
                if moving.changes(inner) and (said := _said(moving, inner)):
                    found.append(said)
        elif moving.changes(step) and (said := _said(moving, step)):
            found.append(said)
    return found


def _said(moving: Moving, step: Step) -> Optional[str]:
    entry = moving.entry(step["id"])
    if entry.get("unsettled") or entry.get("why") == MAY_HAVE_BEGUN:
        return f"{_named(moving, step)}. {NOT_KNOWN}"
    if entry.get("state") == journal.DONE and entry.get("gave", {}).get("failed") is not True:
        return _named(moving, step)
    if may_have_begun(moving, step):
        return f"{_named(moving, step)}. This was asked of {words.some(step['people'])}, who may have begun"
    return None


def _named(moving: Moving, step: Step) -> str:
    """The change in one line. What a person does is named with the facts it uses, and never with what an agent gave."""
    change = approvals.what(moving, step)
    facts = [f"{words.plain(path)}: {in_text(value)}" for path, value in change["inputs"].items() if path in moving.run.facts]
    return f"{change['says']} ({', '.join(facts)})" if "people" in step and facts else change["says"]
