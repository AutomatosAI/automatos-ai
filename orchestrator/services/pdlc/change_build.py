"""Whether a build belongs to a change: the one rule of the approve route, the promote route and what the screens offer."""

from __future__ import annotations

from typing import Mapping

from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from core.models.pdlc_apps import PdlcApp
from core.models.workflow_definitions import WorkflowRun
from services.pdlc.app_check import find_pdlc_app
from services.pdlc.release_build import commits_of_change

NOT_OF_THIS_CHANGE = "This build is not of the final or merged version of this change. Start a signed release from the change under PDLC."


def change_is_of_app(db: Session, app: PdlcApp, run: WorkflowRun) -> bool:
    """Whether the app the change names, by id, repository or name, is this one. A repository or name that two apps share says no."""
    facts = run.facts if isinstance(run.facts, Mapping) else {}
    named = str(facts.get("app") or facts.get("app_id") or facts.get("repo") or "").strip()
    if not named:
        return False
    if named.lower() == str(app.repository or "").strip().lower():
        named = app.repository  # a forge does not mind the case of a repository's name
    found = find_pdlc_app(db, app.workspace_id, named)
    if found is None or found.id != app.id:
        return False
    return db.query(PdlcApp.id).filter(
        PdlcApp.workspace_id == app.workspace_id, PdlcApp.id != app.id,
        or_(func.lower(PdlcApp.repository) == named.lower(), PdlcApp.name == named),
    ).first() is None


def commit_is_of_change(db: Session, run: WorkflowRun, commit_sha: str) -> bool:
    """The merged commit or the final head that the run itself recorded. What a request says about the commit is never evidence."""
    return commit_sha.strip().lower() in commits_of_change(db, run)


__all__ = ["NOT_OF_THIS_CHANGE", "change_is_of_app", "commit_is_of_change"]
