"""Whether a build belongs to a change: the one rule of the approve route, the promote route and what the screens offer."""

from __future__ import annotations

from typing import Mapping

from core.models.pdlc_apps import PdlcApp
from core.models.workflow_definitions import WorkflowRun
from services.pdlc.release_build import commits_of_change

NOT_OF_THIS_CHANGE = "This build is not of the final or merged version of this change. Start a signed release from the change under PDLC."


def change_is_of_app(app: PdlcApp, run: WorkflowRun) -> bool:
    """By the app the change names. Only a change that names none is matched by repository, which two apps can share."""
    facts = run.facts if isinstance(run.facts, Mapping) else {}
    named = str(facts.get("app") or facts.get("app_id") or "").strip()
    if named:
        return named == str(app.id)
    repository = str(facts.get("repo") or "").strip().lower()
    return bool(repository) and repository == str(app.repository or "").strip().lower()


def commit_is_of_change(run: WorkflowRun, commit_sha: str) -> bool:
    """The merged commit or the final head that the run itself recorded. What a request says about the commit is never evidence."""
    return commit_sha.strip().lower() in commits_of_change(run)


__all__ = ["NOT_OF_THIS_CHANGE", "change_is_of_app", "commit_is_of_change"]
