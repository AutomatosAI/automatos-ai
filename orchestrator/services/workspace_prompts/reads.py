"""What the routes of a workspace's own prompts answer (PRD-307 §4.3): the stored prompts' shapes, so one set of
screens shows both. Reading only, apart from closing the runs that stopped.

Who made a version or a change is the person's display name, or the agent's when an agent did it with its own tool;
null when nobody did (the install itself, an import, SQL written by hand).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable, List, Mapping, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from core.models.system_prompts import (
    VERSION_DRAFT, VERSION_LIVE, DiffLine, PromptCaseResponse, PromptChangeResponse, PromptCompareResponse,
    PromptRunResponse, PromptRunSummary, PromptVersionResponse,
)
from core.models.workspace_prompts import WorkspacePromptResponse, WorkspacePromptTestRun
from core.services.prompt_check import PROMPT_TEXT_MAX_CHARS
from core.services.prompt_history import NOTHING_TO_COMPARE, line_diff
from core.services.prompt_run_reads import latest_runs, run_summary
from core.services.prompt_versions import NOT_FOUND, PromptChangeRefused
from services.rooms.roster import names_of
from services.workspace_prompts import runs as prompt_runs
from services.workspace_prompts.cases import case_keys
from services.workspace_prompts.gate import needs_a_passing_test
from services.workspace_prompts.versions import (
    Prompt, changes_of, close_stopped_runs, find_version, found, newest, numbers_of, versions_of,
)


@dataclass(frozen=True)
class Names:
    """Display names, read once for a whole answer: people by ``users.id``, agents by id."""

    people: Mapping[int, str] = field(default_factory=dict)
    agents: Mapping[int, str] = field(default_factory=dict)

    def of(self, user_id: Optional[int], agent_id: Optional[int] = None) -> Optional[str]:
        """The agent's name when an agent did it, else the person's."""
        return self.agents.get(agent_id) if agent_id is not None else self.people.get(user_id)


def _named(db: Session, people: Iterable[Optional[int]], agents: Iterable[Optional[int]] = ()) -> Names:
    return Names(*names_of(db, {one for one in people if one is not None}, {one for one in agents if one is not None}))


def _iso(at: Optional[datetime]) -> str:
    return at.isoformat() if at is not None else ""


def read_prompt(db: Session, prompt: Prompt) -> WorkspacePromptResponse:
    """The words in use, what a test case of them gives, and whether a changed text must pass its tests."""
    target = found(db, prompt)
    live, draft = newest(db, target, VERSION_LIVE), newest(db, target, VERSION_DRAFT)
    return WorkspacePromptResponse(
        target_kind=target.kind, target_id=target.target_id, name=target.name, content=target.words,
        active_version_number=live.version_number if live is not None else None,
        draft_version_number=draft.version_number if draft is not None else None,
        version_count=versions_of(db, target).count(), case_keys=sorted(case_keys(db, target)),
        max_chars=PROMPT_TEXT_MAX_CHARS, needs_passing_test=needs_a_passing_test())


def _version(version: Any, names: Names, run: Optional[PromptRunSummary] = None) -> PromptVersionResponse:
    return PromptVersionResponse(
        id=str(version.id), version_number=version.version_number, content=version.content,
        change_note=version.change_note, status=version.status,
        created_by=str(version.created_by) if version.created_by is not None else None,
        created_by_name=names.of(version.created_by, version.created_by_agent_id), created_at=_iso(version.created_at),
        latest_run=run)


def _with_runs(db: Session, numbers: Mapping[UUID, int], versions: List[Any]) -> List[PromptVersionResponse]:
    """Each version with its latest test run and the names of who made both."""
    latest = latest_runs(db, [version.id for version in versions], WorkspacePromptTestRun)
    names = _named(db, [*(v.created_by for v in versions), *(run.started_by for run in latest.values())],
                   [v.created_by_agent_id for v in versions])
    return [_version(v, names, run_summary(latest[v.id], numbers, names.people) if v.id in latest else None)
            for v in versions]


def list_versions(db: Session, prompt: Prompt) -> List[PromptVersionResponse]:
    """The prompt's versions, newest first. None yet: nothing has changed since histories began."""
    target = found(db, prompt)
    close_stopped_runs(db, target)
    return _with_runs(db, numbers_of(db, target), versions_of(db, target).all())


def one_version(db: Session, prompt: Prompt, version: Any) -> PromptVersionResponse:
    """One version as the list shows it."""
    return _with_runs(db, numbers_of(db, found(db, prompt)), [version])[0]


def compare(db: Session, prompt: Prompt, base_id: Optional[UUID], other_id: Optional[UUID]) -> PromptCompareResponse:
    """Two versions and a line diff: by default the live one, and the newest draft."""
    target = found(db, prompt)
    base = find_version(db, target, base_id) if base_id else newest(db, target, VERSION_LIVE)
    other = find_version(db, target, other_id) if other_id else newest(db, target, VERSION_DRAFT)
    if base is None or other is None:
        raise PromptChangeRefused(NOT_FOUND, NOTHING_TO_COMPARE)
    names = _named(db, [base.created_by, other.created_by], [base.created_by_agent_id, other.created_by_agent_id])
    return PromptCompareResponse(
        base=_version(base, names), other=_version(other, names),
        lines=[DiffLine(kind=kind, text=text) for kind, text in line_diff(base.content, other.content)])


def list_changes(db: Session, prompt: Prompt) -> List[PromptChangeResponse]:
    """What went live, when, by whom and why: newest first. A save where the words are edited gives no reason."""
    changed = changes_of(db, found(db, prompt))
    names = _named(db, [v.made_live_by for v in changed], [v.made_live_by_agent_id for v in changed])
    return [PromptChangeResponse(
        id=str(v.id), action=v.action, from_version=v.from_version, to_version=v.version_number, reason=v.reason or "",
        made_by=v.made_live_by, made_by_name=names.of(v.made_live_by, v.made_live_by_agent_id),
        made_at=_iso(v.made_live_at), without_test=bool(v.without_test)) for v in changed]


def case_response(case: Any) -> PromptCaseResponse:
    """A test case as the screen reads it: a workspace has no starter cases."""
    return PromptCaseResponse(
        id=str(case.id), name=case.name, input=dict(case.input or {}), must_contain=list(case.must_contain or []),
        must_not_contain=list(case.must_not_contain or []), expectation=case.expectation, seeded=False,
        created_by=case.created_by, created_at=_iso(case.created_at), updated_at=_iso(case.updated_at))


def run_summaries(db: Session, prompt: Prompt, runs: List[Any]) -> List[PromptRunSummary]:
    """Runs without their per-case results, with their versions' numbers and who started them."""
    numbers, names = numbers_of(db, found(db, prompt)), _named(db, [run.started_by for run in runs])
    return [run_summary(run, numbers, names.people) for run in runs]


def full_run(db: Session, prompt: Prompt, run_id: UUID) -> PromptRunResponse:
    """One run, with each case's result."""
    run = prompt_runs.get_run(db, prompt, run_id)
    return PromptRunResponse(**run_summaries(db, prompt, [run])[0].model_dump(), results=list(run.results or []))


__all__ = [
    "case_response", "compare", "full_run", "list_changes", "list_versions", "one_version", "read_prompt",
    "run_summaries",
]
