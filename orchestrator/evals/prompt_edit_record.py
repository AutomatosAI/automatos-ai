"""PRD-317 US-201: count how often HARNESS's prompt-edit record would matter.

Reads one install's stored prompt history and reports:
  * whether HARNESS prompt proposals are on (default workspace in ``propose``
    mode while ``HARNESS_SELF_MANAGEMENT_ENABLED`` is on) and whether the
    weekly drift check (``PROMPT_EVAL_DRIFT_SWEEP_ENABLED``) is on;
  * how many HARNESS drafts in the last three months targeted a prompt that
    already had an earlier edit by HARNESS or a person (the Wave 2 gate: >= 3
    with proposals on);
  * for how many of those drafts the earlier edits had been tested only on
    another model.

Excluded from all counts:
  * HARNESS's own prompt (``harness-prompt-draft``);
  * system versions (``created_by`` is NULL, ``"system"``, or another
    ``"system:*"`` author besides ``"system:harness"``);
  * versions saved by a Reset (``system_prompt_changes.action == "reset"``)
    and anything older than or equal to the seed's own reset.

Read-only: writes nothing, calls no model, and prints no prompt text.

Run (from orchestrator/):
    python -m evals.prompt_edit_record --count
    python -m evals.prompt_edit_record --count --json
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from config import config
from core.auth.session_audit import audit_workspace
from core.models.system_prompts import (
    CHANGE_RESET,
    RUN_DONE,
    SystemPrompt,
    SystemPromptChange,
    SystemPromptTestRun,
    SystemPromptVersion,
)
from core.seeds.seed_system_prompts import KEPT_RESET_REASON, SYSTEM_AUTHOR
from core.services.prompt_contracts.harness import HARNESS_DRAFT_SLUG
from core.services.prompt_route_check import route_key
from services.harness_prompt_change import prompt_kind_on
from services.harness_prompt_evidence import HARNESS_AUTHOR

DEFAULT_WINDOW_DAYS = 90
WAVE2_MIN_REPEAT_DRAFTS = 3

ModelKey = Tuple[Optional[str], str]
ResetRow = Tuple[int, Optional[int], str]


@dataclass(frozen=True)
class _VersionRow:
    id: UUID
    version_number: int
    created_by: Optional[str]
    created_at: datetime
    change_note: Optional[str]


@dataclass(frozen=True)
class _RunRow:
    draft_version_id: UUID
    live_version_id: Optional[UUID]
    route_service: str
    route_provider: Optional[str]
    route_model: Optional[str]
    started_at: datetime
    finished_at: Optional[datetime]


@dataclass(frozen=True)
class PromptEditCountReport:
    """Summary counts for the PRD-317 US-201 gate; contains no prompt text."""

    harness_proposals_on: bool
    harness_self_management_enabled: bool
    weekly_check_enabled: bool
    window_days: int
    harness_drafts_in_window: int
    repeat_drafts: int
    earlier_edits_other_model_only: int
    wave2_threshold: int = WAVE2_MIN_REPEAT_DRAFTS

    @property
    def gate_met(self) -> bool:
        return self.harness_proposals_on and self.repeat_drafts >= self.wave2_threshold

    def to_dict(self) -> Dict[str, object]:
        data = asdict(self)
        data["gate_met"] = self.gate_met
        return data


def _naive_utc(moment: datetime) -> datetime:
    """Normalize aware datetimes to naive UTC to match stored SQLAlchemy DateTime columns."""
    if moment.tzinfo is not None:
        return moment.astimezone(timezone.utc).replace(tzinfo=None)
    return moment


def _model_key(run: _RunRow) -> Optional[ModelKey]:
    rk = route_key(run.route_service, run.route_provider, run.route_model)
    if not rk.model:
        return None
    return (rk.provider, rk.model)


def _is_comparison_run(run: _RunRow) -> bool:
    """True when ``run`` compares a draft version against another live version (not a self-retest)."""
    return run.live_version_id is not None and run.live_version_id != run.draft_version_id


def _is_human_or_harness_author(created_by: Optional[str]) -> bool:
    author = (created_by or "").strip()
    if not author or author == SYSTEM_AUTHOR:
        return False
    if author == HARNESS_AUTHOR:
        return True
    return not author.startswith("system:")


def _reset_bounds(
    versions: Sequence[_VersionRow],
    resets: Sequence[ResetRow],
) -> Tuple[Set[int], Optional[int]]:
    """Return (all reset version numbers, seed reset version floor if any)."""
    reset_versions: Set[int] = {to_ver for to_ver, _, _ in resets}
    seed_versions: List[int] = [
        to_ver for to_ver, made_by, _ in resets
        if made_by is None
    ]
    for ver in versions:
        if ver.created_by == SYSTEM_AUTHOR and ver.change_note == KEPT_RESET_REASON:
            reset_versions.add(ver.version_number)
            seed_versions.append(ver.version_number)
    return reset_versions, (max(seed_versions) if seed_versions else None)


def _filter_edits(
    versions: Sequence[_VersionRow],
    resets: Sequence[ResetRow],
) -> List[_VersionRow]:
    """Edits by HARNESS or a person, excluding system versions, Resets, and pre-seed-reset rows."""
    reset_versions, seed_floor = _reset_bounds(versions, resets)
    edits = [
        v for v in versions
        if _is_human_or_harness_author(v.created_by)
        and v.version_number not in reset_versions
        and (seed_floor is None or v.version_number > seed_floor)
    ]
    edits.sort(key=lambda v: (_naive_utc(v.created_at), v.version_number))
    return edits


def _run_end(run: _RunRow) -> datetime:
    return _naive_utc(run.finished_at or run.started_at)


def _draft_model(draft: _VersionRow, runs: Sequence[_RunRow]) -> Optional[ModelKey]:
    """The model on which ``draft`` was tested as a draft, else the latest finished evidence run before it."""
    draft_time = _naive_utc(draft.created_at)
    own_runs = sorted(
        (r for r in runs if r.draft_version_id == draft.id and _is_comparison_run(r)),
        key=lambda r: (_run_end(r), _naive_utc(r.started_at)),
    )
    for run in own_runs:
        key = _model_key(run)
        if key is not None:
            return key
    prior_runs = sorted(
        (r for r in runs if _run_end(r) <= draft_time),
        key=lambda r: (_run_end(r), _naive_utc(r.started_at)),
        reverse=True,
    )
    for run in prior_runs:
        key = _model_key(run)
        if key is not None:
            return key
    return None


def _earlier_edit_models(
    draft: _VersionRow,
    earlier_ids: Set[UUID],
    runs: Sequence[_RunRow],
) -> Set[ModelKey]:
    """Models on which earlier edits had finished comparison runs before ``draft`` was created."""
    draft_time = _naive_utc(draft.created_at)
    models: Set[ModelKey] = set()
    for run in runs:
        if run.draft_version_id not in earlier_ids or not _is_comparison_run(run):
            continue
        if _run_end(run) > draft_time:
            continue
        key = _model_key(run)
        if key is not None:
            models.add(key)
    return models


def _count_for_prompt(
    versions: Sequence[_VersionRow],
    resets: Sequence[ResetRow],
    runs: Sequence[_RunRow],
    since: datetime,
) -> Tuple[int, int, int]:
    """Return (harness_drafts_in_window, repeat_drafts, earlier_edits_other_model_only)."""
    edits = _filter_edits(versions, resets)
    in_window = 0
    repeat_drafts = 0
    other_model_only = 0

    for idx, draft in enumerate(edits):
        draft_time = _naive_utc(draft.created_at)
        if draft.created_by != HARNESS_AUTHOR or draft_time < since:
            continue
        in_window += 1
        earlier_ids = {
            e.id for e in edits[:idx]
            if (_naive_utc(e.created_at), e.version_number) < (draft_time, draft.version_number)
        }
        if not earlier_ids:
            continue
        repeat_drafts += 1
        d_model = _draft_model(draft, runs)
        prior_models = _earlier_edit_models(draft, earlier_ids, runs)
        if d_model is not None and prior_models and d_model not in prior_models:
            other_model_only += 1

    return in_window, repeat_drafts, other_model_only


def _load_versions(db: Session, prompt_ids: Sequence[UUID]) -> Dict[UUID, List[_VersionRow]]:
    by_prompt: Dict[UUID, List[_VersionRow]] = {pid: [] for pid in prompt_ids}
    rows = (
        db.query(
            SystemPromptVersion.prompt_id,
            SystemPromptVersion.id,
            SystemPromptVersion.version_number,
            SystemPromptVersion.created_by,
            SystemPromptVersion.created_at,
            SystemPromptVersion.change_note,
        )
        .filter(SystemPromptVersion.prompt_id.in_(prompt_ids))
        .all()
    )
    for pid, vid, vnum, author, created_at, note in rows:
        by_prompt[pid].append(_VersionRow(vid, vnum, author, created_at, note))
    return by_prompt


def _load_resets(db: Session, prompt_ids: Sequence[UUID]) -> Dict[UUID, List[ResetRow]]:
    by_prompt: Dict[UUID, List[ResetRow]] = {pid: [] for pid in prompt_ids}
    rows = (
        db.query(
            SystemPromptChange.prompt_id,
            SystemPromptChange.to_version,
            SystemPromptChange.made_by,
            SystemPromptChange.reason,
        )
        .filter(
            SystemPromptChange.prompt_id.in_(prompt_ids),
            SystemPromptChange.action == CHANGE_RESET,
        )
        .all()
    )
    for pid, to_ver, made_by, reason in rows:
        by_prompt[pid].append((to_ver, made_by, reason or ""))
    return by_prompt


def _load_runs(db: Session, prompt_ids: Sequence[UUID]) -> Dict[UUID, List[_RunRow]]:
    by_prompt: Dict[UUID, List[_RunRow]] = {pid: [] for pid in prompt_ids}
    rows = (
        db.query(
            SystemPromptTestRun.prompt_id,
            SystemPromptTestRun.draft_version_id,
            SystemPromptTestRun.live_version_id,
            SystemPromptTestRun.route_service,
            SystemPromptTestRun.route_provider,
            SystemPromptTestRun.route_model,
            SystemPromptTestRun.started_at,
            SystemPromptTestRun.finished_at,
        )
        .filter(
            SystemPromptTestRun.prompt_id.in_(prompt_ids),
            SystemPromptTestRun.state == RUN_DONE,
        )
        .all()
    )
    for pid, draft_id, live_id, svc, prov, model, started_at, finished_at in rows:
        by_prompt[pid].append(_RunRow(draft_id, live_id, svc, prov, model, started_at, finished_at))
    return by_prompt


def _load_prompt_ids(db: Session) -> List[UUID]:
    rows = (
        db.query(SystemPrompt.id)
        .filter(SystemPrompt.slug != HARNESS_DRAFT_SLUG)
        .all()
    )
    return [pid for (pid,) in rows]


def count_prompt_edits(
    db: Session,
    *,
    now: Optional[datetime] = None,
    window_days: int = DEFAULT_WINDOW_DAYS,
) -> PromptEditCountReport:
    """Count HARNESS repeat prompt drafts on this install (PRD-317 US-201)."""
    if window_days <= 0:
        raise ValueError("window_days must be positive")
    reference = _naive_utc(now) if now is not None else datetime.utcnow()
    since = reference - timedelta(days=window_days)

    default_ws = audit_workspace()
    proposals_on = bool(default_ws and prompt_kind_on(db, default_ws))
    self_mgmt_on = bool(config.HARNESS_SELF_MANAGEMENT_ENABLED)
    weekly_on = bool(config.PROMPT_EVAL_DRIFT_SWEEP_ENABLED)

    prompt_ids = _load_prompt_ids(db)
    if not prompt_ids:
        return PromptEditCountReport(
            harness_proposals_on=proposals_on,
            harness_self_management_enabled=self_mgmt_on,
            weekly_check_enabled=weekly_on,
            window_days=window_days,
            harness_drafts_in_window=0,
            repeat_drafts=0,
            earlier_edits_other_model_only=0,
        )

    versions_by_prompt = _load_versions(db, prompt_ids)
    resets_by_prompt = _load_resets(db, prompt_ids)
    runs_by_prompt = _load_runs(db, prompt_ids)

    total_in_window = 0
    total_repeat = 0
    total_other_model = 0
    for pid in prompt_ids:
        in_win, repeat, other_model = _count_for_prompt(
            versions_by_prompt[pid],
            resets_by_prompt[pid],
            runs_by_prompt[pid],
            since,
        )
        total_in_window += in_win
        total_repeat += repeat
        total_other_model += other_model

    return PromptEditCountReport(
        harness_proposals_on=proposals_on,
        harness_self_management_enabled=self_mgmt_on,
        weekly_check_enabled=weekly_on,
        window_days=window_days,
        harness_drafts_in_window=total_in_window,
        repeat_drafts=total_repeat,
        earlier_edits_other_model_only=total_other_model,
    )


def format_count_report(report: PromptEditCountReport) -> str:
    """Human-readable summary with zero prompt text."""
    proposals = "on" if report.harness_proposals_on else "off"
    self_mgmt = "on" if report.harness_self_management_enabled else "off"
    weekly = "on" if report.weekly_check_enabled else "off"
    gate = "yes" if report.gate_met else "no"
    return "\n".join([
        f"HARNESS prompt proposals: {proposals} (HARNESS_SELF_MANAGEMENT_ENABLED={self_mgmt})",
        f"Weekly check (PROMPT_EVAL_DRIFT_SWEEP_ENABLED): {weekly}",
        f"Window: last {report.window_days} days",
        f"HARNESS drafts in window: {report.harness_drafts_in_window}",
        f"HARNESS drafts of prompts with an earlier edit: {report.repeat_drafts} (gate >= {report.wave2_threshold})",
        f"Of those, earlier edits tested only on another model: {report.earlier_edits_other_model_only}",
        f"Wave 2 gate met: {gate}",
    ])


def _positive_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid positive integer: {raw!r}") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evals.prompt_edit_record",
        description="PRD-317 prompt-edit record tools (read-only; prints no prompt text).",
    )
    parser.add_argument(
        "--count",
        action="store_true",
        help="Count HARNESS drafts eligible for the prompt-edit record on this install.",
    )
    parser.add_argument(
        "--days",
        type=_positive_int,
        default=DEFAULT_WINDOW_DAYS,
        help=f"Lookback window in days (default: {DEFAULT_WINDOW_DAYS}).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit the count report as JSON.",
    )
    return parser


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if not args.count:
        parser.print_help(sys.stderr)
        return 2

    from core.database.database import SessionLocal

    with SessionLocal() as db:
        report = count_prompt_edits(db, window_days=args.days)

    if args.as_json:
        sys.stdout.write(json.dumps(report.to_dict(), indent=2) + "\n")
    else:
        sys.stdout.write(format_count_report(report) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
