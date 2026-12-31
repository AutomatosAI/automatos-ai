"""An app's open changes on GitHub, each with what our newest check of it said."""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence
from uuid import UUID

from sqlalchemy.orm import Session

from services.pdlc.change_words import Viewer, linked_names, newest_checks, told


def with_checks(db: Session, workspace_id: UUID, repository: str, pulls: Sequence[Mapping[str, Any]], viewer: Viewer) -> List[Dict[str, Any]]:
    """``pulls`` as ``pull_requests.open_pulls`` gives them. GitHub said what each one's newest commit is, so a check of an older
    one says that."""
    repo = repository.lower()
    checks = newest_checks(db, workspace_id, {(repo, str(one["pull"])) for one in pulls})
    commits = {(repo, str(one["pull"])): one["commit"] for one in pulls}
    words = {one.run.id: one.words for one in told(
        db, workspace_id, list(checks.values()), viewer, latest={run.id: commits[key] for key, run in checks.items()})}
    names = linked_names(db, workspace_id, (one["login"] for one in pulls))
    return [{
        "pull": one["pull"], "title": one["title"], "made_by": names.get(one["login"].lower(), one["login"]) or "Someone on GitHub",
        "updated_at": one["updated_at"], "last_check": words[check.id] if (check := checks.get((repo, str(one["pull"])))) is not None else None,
    } for one in pulls]


__all__ = ["with_checks"]
