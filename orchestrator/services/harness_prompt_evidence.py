"""PRD-294 §4.7 (US-304): the evidence that starts a HARNESS proposal to change a stored prompt.

Evidence is a stored prompt whose cases fail on its live version: the latest finished test run in which the
live version answered (``prompt_route_check.latest_finished_run``: a re-test after a model change, §4.6, or a
person's test of a draft against it) has cases that version failed. COLLECT's per-agent counts are never
evidence for a prompt. A prompt is skipped when

* it is HARNESS's own prompt (``harness-prompt-draft``): HARNESS does not draft the prompt it drafts with;
* it has an open HARNESS card (a ``prompt_change`` or ``prompt_rollback`` waiting for its click or being
  applied): one open card per prompt;
* a run of it is queued or running;
* HARNESS already acted on that run: it wrote a draft of the prompt after the run started, or the run was
  one HARNESS started to test one of its drafts (its test before the card, or a weekly re-run after the change
  went live: §4.7 Watch judges those). New evidence (a later re-test, a person's test) starts a new proposal.

Reads only: no write, no platform action, no model call (FR-12).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Tuple
from uuid import UUID

from sqlalchemy import false, or_
from sqlalchemy.orm import Session

from core.models.system_prompts import SystemPrompt, SystemPromptTestRun, SystemPromptVersion
from core.services.prompt_contracts.harness import HARNESS_DRAFT_SLUG
from core.services.prompt_route_check import RouteKey

logger = logging.getLogger(__name__)

# The author HARNESS's drafts are saved under (``system_prompt_versions.created_by``).
HARNESS_AUTHOR = "system:harness"


@dataclass(frozen=True)
class FailingCase:
    """One case the live version fails: its name, its input, the first reason it failed, and its id."""

    name: str
    input: Mapping[str, Any]
    why: str
    case_id: Optional[str] = field(default=None, compare=False)


@dataclass(frozen=True)
class PromptEvidence:
    """A prompt whose cases fail on its live version, and the run that shows it: plain values."""

    prompt_id: UUID
    slug: str
    name: str
    used_by: str
    live_version_id: UUID
    live_version: int
    live_text: str
    run_id: UUID
    route: RouteKey
    cases_run: int
    failing: Tuple[FailingCase, ...]
    retest: bool  # the run was a re-test of the live version (§4.6), not a test of a draft against it
    unjudged: int = 0

    def summary(self) -> Dict[str, Any]:
        """What the card says of the evidence, as JSON: the run, its model, the cases failed and why."""
        out: Dict[str, Any] = {
            "slug": self.slug, "run_id": str(self.run_id), "route": self.route.label(), "retest": self.retest,
            "live_version": self.live_version, "cases_run": self.cases_run,
            "failed": [{"name": case.name, "why": case.why} for case in self.failing],
        }
        if self.unjudged:
            out["unjudged"] = self.unjudged
        return out


def failing_cases(run: SystemPromptTestRun, version_id: UUID) -> Tuple[FailingCase, ...]:
    """The cases ``version_id`` failed in ``run`` that count (PRD-317 §5.1), with their inputs: its draft arm when
    it was the version tested (a re-test), else its live arm. Cut-offs, failed calls and broken judges are left out."""
    from core.services.prompt_answers import answer_failed, one_line, why_for_harness
    from core.services.prompt_retest_ticket import DRAFT_ARM, LIVE_ARM

    arm = DRAFT_ARM if run.draft_version_id == version_id else LIVE_ARM
    from_person = run.started_by is not None
    found = ((entry, entry.get(arm)) for entry in run.results or () if isinstance(entry, Mapping))
    return tuple(
        FailingCase(
            name=one_line(entry.get("name") or ""),
            input=dict(entry.get("input") or {}),
            why=why_for_harness(answer, from_person=from_person),
            case_id=str(entry.get("case_id")).strip() if entry.get("case_id") else None,
        )
        for entry, answer in found if isinstance(answer, Mapping) and answer_failed(answer)
    )


def _harness_test(run: SystemPromptTestRun) -> Any:
    """The filter for: ``run`` is a system run of a HARNESS draft against another version."""
    if run.started_by is not None or run.draft_version_id == run.live_version_id:
        return false()
    return SystemPromptVersion.id == run.draft_version_id


def already_drafted(db: Session, prompt_id: UUID, run: SystemPromptTestRun) -> bool:
    """HARNESS already acted on ``run``: it wrote a draft of the prompt since the run started, or the run was a
    system run of one of HARNESS's drafts against another version (a re-test, draft and live the same version,
    is evidence even when HARNESS wrote that version)."""
    found = (db.query(SystemPromptVersion.id)
             .filter(SystemPromptVersion.prompt_id == prompt_id, SystemPromptVersion.created_by == HARNESS_AUTHOR,
                     or_(SystemPromptVersion.created_at >= run.started_at, _harness_test(run)))
             .first())
    return found is not None


def has_open_card(db: Session, workspace_id: Any, slug: str) -> bool:
    """A HARNESS card about the prompt is waiting for its click, or being applied."""
    from core.models.harness import HarnessTaskLedger
    from services.harness_grants import OPEN_STATES

    return (db.query(HarnessTaskLedger.id)
            .filter(HarnessTaskLedger.workspace_id == UUID(str(workspace_id)), HarnessTaskLedger.target_slug == slug,
                    HarnessTaskLedger.state.in_(OPEN_STATES))
            .first()) is not None


def evidence_for(db: Session, prompt: SystemPrompt, live: SystemPromptVersion) -> Optional[PromptEvidence]:
    """The evidence that the prompt's live version fails cases, or None."""
    from core.services.prompt_answers import arm_counts
    from core.services.prompt_contracts import get_contract
    from core.services.prompt_retest_ticket import DRAFT_ARM, LIVE_ARM
    from core.services.prompt_route_check import failed_on, latest_finished_run, run_route

    run = latest_finished_run(db, prompt.id, live.id)
    if run is None or failed_on(run, live.id) == 0 or already_drafted(db, prompt.id, run):
        return None
    failing = failing_cases(run, live.id)
    if not failing:
        return None
    arm = DRAFT_ARM if run.draft_version_id == live.id else LIVE_ARM
    counted = arm_counts(run.results or (), arm)
    return PromptEvidence(
        prompt_id=prompt.id, slug=prompt.slug, name=prompt.display_name, used_by=get_contract(prompt.slug).used_by,
        live_version_id=live.id, live_version=live.version_number, live_text=live.content, run_id=run.id,
        route=run_route(run), cases_run=int(run.cases_run or 0), failing=failing,
        retest=run.draft_version_id == run.live_version_id, unjudged=counted.unjudged,
    )


def evidence_now(db: Session, workspace_id: Any, prompt: SystemPrompt,
                 live: SystemPromptVersion) -> Optional[PromptEvidence]:
    """The prompt's evidence when HARNESS may act on it now (see the module's skips), else None."""
    from core.services.prompt_route_check import has_active_run

    if prompt.slug == HARNESS_DRAFT_SLUG or has_open_card(db, workspace_id, prompt.slug):
        return None
    if has_active_run(db, prompt.id):
        return None
    return evidence_for(db, prompt, live)


def _guarded(db: Session, workspace_id: Any, prompt: SystemPrompt,
             live: SystemPromptVersion) -> Optional[PromptEvidence]:
    """:func:`evidence_now`; a prompt whose evidence cannot be read is logged and skipped, never hiding the rest."""
    try:
        return evidence_now(db, workspace_id, prompt, live)
    except Exception:
        logger.exception("[HARNESS] The evidence of %s could not be read", prompt.slug)
        return None


def prompts_to_draft(db: Session, workspace_id: Any) -> Tuple[PromptEvidence, ...]:
    """Every stored prompt with cases that HARNESS may draft a change of now, with its evidence."""
    from core.services.prompt_route_check import prompts_with_cases

    found = (_guarded(db, workspace_id, prompt, live) for prompt, live in prompts_with_cases(db))
    return tuple(evidence for evidence in found if evidence is not None)


__all__ = ["FailingCase", "HARNESS_AUTHOR", "PromptEvidence", "already_drafted", "evidence_for", "evidence_now",
           "failing_cases", "has_open_card", "prompts_to_draft"]
