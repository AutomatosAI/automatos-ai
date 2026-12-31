"""PRD-321 Wave 3B (US-302): Signed release via PRD-316 Executor and ``release-a-build`` workflow.

Security invariants:
* ``pdlc.release-change`` verifies the saved ``WorkflowVersion`` declares step ``verify-build``
  with ``check == "app.verified-build"``, AND that THIS run's completed ``verify-build`` step proved
  ``verified is True`` for the exact ``(repository, commit, digest, image_ref)``. The Executor
  applies the digest that was proved, and no other.
* ``source_run_id`` is strictly workspace-scoped; when starting from a Change Proof run, the source
  run must be a ``FINISHED`` PDLC workflow with a completed ``github-check`` or ``merge`` step,
  and the target app and commit must match the source run's app and verified/merged commit.
* Multi-person confirmation (PRD-320 US-307) applies identically to ``release-a-build``: auto-confirm
  occurs only on fresh seed when ``confirm.is_alone`` holds.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, NoReturn, Optional, Tuple
from uuid import UUID

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from core.database.database import SessionLocal
from core.models.change_proposals import ChangeExecutor, ChangeProposal
from core.models.core import BoardTask
from core.models.pdlc_apps import PdlcApp
from core.models.pdlc_releases import RELEASE_STATUS_FAILED, PdlcRelease
from core.models.workflow_definitions import FINISHED, WorkflowDefinition, WorkflowRun, WorkflowVersion
from core.workspaces.audit import AuditService
from services.changes import states
from services.changes.asking import Ask, Asker, ask_for_change
from services.changes.executors import executor_named, is_quiet
from services.changes.records import ChangeProblem, as_uuid, change_in, utc_now
from services.changes.signing import decline
from services.pdlc.app_check import find_pdlc_app
from services.pdlc.build_provenance import ProvenanceVerificationError, validate_digest
from services.pdlc.declared_steps import merges_for_real
from services.pdlc.release_state import (
    ReleaseBuildError,
    ReleaseNotFoundError,
    build_release_params,
    effective_image_ref,
    map_proposal_state_to_release_status,
    resolve_executor_and_template,
    resolve_release_paths_pass_window,
    signed_by_names,
    sync_release_status,
    validate_release_template_inputs,
)
from services.sandbox.protocol import SandboxError, validate_commit_sha
from services.ticket_numbers import ticket_number
from services.workflow_engine import people
from services.workflow_engine.checks.base import (
    Answer,
    Call,
    CannotTell,
    CheckFailed,
    NotMade,
    NotYet,
)
from services.workflow_engine.marks import ACTOR, resource

RELEASE_BUILD_NAME = "release-a-build"
RELEASE_BUILD_TITLE = "Release a build"
RELEASE_BUILD_SOURCE = "pdlc_release_build"
RELEASE_PERMISSION = "missions:create"
NO_SOURCE_RUN_SENTINEL = "none"
_VERIFIED_BUILD_CHECK = "app.verified-build"
_SOURCE_WORKFLOW_NAMES = ("prove-pull-request", "take-ticket-to-merge")
_SOURCE_COMPLETION_STEPS = ("github-check", "merge")

RELEASE_BUILD_WORKFLOW_YAML = Path(__file__).with_name("release-a-build.yaml").read_text(encoding="utf-8")

_WAITS: Dict[str, str] = {
    states.REQUESTED: "Waiting for the Executor {executor} to write out the release change",
    states.DRAFTED: "Waiting for people to sign the release change on ticket {ticket}",
    states.SIGNED: "The release change is signed. Waiting for the Executor {executor} to apply it",
    states.APPLYING: "The Executor {executor} is applying the release change",
    states.APPLIED: "The release change is applied, and its verification check is running",
    states.HELD: "The release change is applied, and the Executor {executor} holds it",
    states.ROLLING_BACK: "The release change did not pass its check, and is being rolled back",
}
_NOT_MADE: Dict[str, str] = {
    states.REFUSED: "The Executor refused the release change",
    states.ROLLED_BACK: "The release change was applied, and rolled back",
    states.DECLINED: "",
    states.EXPIRED: "",
}
_NOT_BEGUN = (states.REQUESTED, states.DRAFTED, states.SIGNED)
_BLOCKED = "The release change did not pass its check, and rollback was blocked"
_COMMIT_STEPS = (
    "final-head", "head-v3", "head-rv3", "head-v2", "head-rv2",
    "head-v1", "head-check", "head-r2", "head-r1", "open-pr",
)

__all__ = [
    "NO_SOURCE_RUN_SENTINEL",
    "RELEASE_BUILD_NAME",
    "RELEASE_BUILD_SOURCE",
    "RELEASE_BUILD_TITLE",
    "RELEASE_BUILD_WORKFLOW_YAML",
    "RELEASE_PERMISSION",
    "ReleaseBuildError",
    "ReleaseNotFoundError",
    "already_release_change",
    "commits_of_change",
    "do_release_change",
    "ensure_release_build_workflow",
    "map_proposal_state_to_release_status",
    "signed_by_names",
    "start_release_build_run",
    "sync_release_status",
    "take_back_release_change",
]


def _join_detail(said: str, detail: str) -> str:
    return ". ".join(part for part in (said, detail.rstrip(".")) if part)


def _raise_ended(state: str, detail: str, collected: bool) -> NoReturn:
    if state == states.ROLLBACK_BLOCKED:
        raise CannotTell(_join_detail(_BLOCKED, detail))
    if collected and state in (states.EXPIRED, states.DECLINED):
        raise CannotTell(_join_detail(_NOT_MADE.get(state, ""), detail))
    raise NotMade(_join_detail(_NOT_MADE.get(state, "The release change did not complete"), detail))


def _how_it_waits(db: Session, change: ChangeProposal, ticket: Optional[BoardTask]) -> str:
    label = (ticket_number(db, ticket) or str(ticket.id)) if ticket is not None else str(change.task_id or "")
    said = _WAITS[change.state].format(executor=change.executor_id, ticket=label)
    executor = executor_named(db, change.workspace_id, change.executor_id) if change.state in (states.REQUESTED, states.SIGNED) else None
    if executor is not None and is_quiet(executor, utc_now()):
        said += f". It was last heard from at {executor.last_seen_at:%H:%M on %d %B} UTC"
    return said


def _run_ticket(db: Session, call: Call, *, lock: bool = False) -> BoardTask:
    query = (
        db.query(BoardTask)
        .join(WorkflowRun, WorkflowRun.mission_id == BoardTask.orchestration_run_id)
        .filter(
            WorkflowRun.id == call.run_id,
            WorkflowRun.workspace_id == call.workspace_id,
            BoardTask.workspace_id == call.workspace_id,
            BoardTask.source_type == "orchestration",
        )
    )
    found = (query.with_for_update(of=BoardTask) if lock else query).first()
    if found is None:
        raise CheckFailed("The run's own ticket is not there any more, and the release change belongs on it")
    return found


def _verify_workflow_declares_provenance_step(db: Session, run: WorkflowRun) -> None:
    """Ensure the saved ``WorkflowVersion`` actually binds ``verify-build`` to ``app.verified-build``."""
    from services.workflow_engine import store

    saved = db.get(WorkflowVersion, (run.definition_id, run.version))
    if saved is None:
        raise CheckFailed("Cannot release: saved workflow version for this run could not be verified.")
    try:
        body = store.body_of(saved)
    except Exception as exc:  # noqa: BLE001 — fail closed on malformed saved workflow
        raise CheckFailed(f"Cannot release: could not parse workflow version: {exc}") from None
    steps = body.get("steps") if isinstance(body, Mapping) else ()
    decl = next((s for s in (steps or ()) if isinstance(s, Mapping) and s.get("id") == "verify-build"), None)
    if decl is None or decl.get("check") != _VERIFIED_BUILD_CHECK:
        raise CheckFailed(
            "Cannot release: workflow must declare step 'verify-build' using check 'app.verified-build'."
        )


def _verify_run_build_step(
    run: WorkflowRun, *, expected_commit: str, expected_digest: str, expected_image_ref: str,
) -> Dict[str, Any]:
    """Fail closed unless this run's ``verify-build`` step proved the exact ``(commit, digest, image_ref)``."""
    record = run.record if isinstance(run.record, Mapping) else {}
    steps = record.get("steps") if isinstance(record.get("steps"), Mapping) else {}
    entry = steps.get("verify-build")
    if not isinstance(entry, Mapping) or entry.get("state") != "done":
        raise CheckFailed("Cannot release: this workflow run has no completed verify-build provenance proof.")
    ans = entry.get("answer") or entry.get("gave") or {}
    if not isinstance(ans, Mapping) or ans.get("verified") is not True:
        raise CheckFailed("Cannot release: verify-build did not cryptographically verify build provenance.")
    if str(ans.get("digest") or "").strip().lower() != expected_digest.lower():
        raise CheckFailed("Cannot release: requested digest does not match the digest proved by verify-build.")
    if str(ans.get("commit") or "").strip().lower() != expected_commit.lower():
        raise CheckFailed("Cannot release: requested commit does not match the commit proved by verify-build.")
    proved_ref = str(ans.get("image_ref") or "").strip()
    if expected_image_ref:
        if not expected_image_ref.lower().endswith(f"@{expected_digest.lower()}"):
            raise CheckFailed("Cannot release: image_ref is not pinned to the verified digest.")
        if not proved_ref or proved_ref != expected_image_ref:
            raise CheckFailed("Cannot release: image_ref does not match verify-build output.")
    return {
        "verified": True,
        "mode": str(ans.get("mode") or ""),
        "repository": str(ans.get("repository") or "").strip(),
        "commit": str(ans.get("commit") or expected_commit),
        "digest": str(ans.get("digest") or expected_digest),
        "image_ref": proved_ref,
        "workflow_ref": str(ans.get("workflow_ref") or ""),
        "issuer": str(ans.get("issuer") or ""),
    }


def _build_release_ask(
    app: PdlcApp,
    executor: ChangeExecutor,
    template: Mapping[str, Any],
    *,
    task_id: int,
    step: str,
    commit: str,
    digest: str,
    image_ref: str,
) -> Ask:
    params = build_release_params(app, template, commit=commit, digest=digest, image_ref=image_ref)
    paths, pass_if, window_seconds = resolve_release_paths_pass_window(app, template)
    validate_release_template_inputs(
        template, params=params, paths=paths, pass_if=pass_if, window_seconds=window_seconds,
    )
    return Ask(
        task_id=task_id,
        template=str(template["name"]),
        params=params,
        resource=str(app.release_resource).strip(),
        paths=paths,
        pass_if=pass_if,
        window_seconds=window_seconds,
        blast_radius=f"Release verified artifact {digest[:19]} ({commit[:12]}) for {app.name}",
        option=step,
        executor_id=executor.executor_id,
    )


def _validate_source_run_id(db: Session, workspace_id: UUID, raw: str) -> Optional[UUID]:
    cleaned = raw.strip()
    if not cleaned or cleaned.lower() == NO_SOURCE_RUN_SENTINEL:
        return None
    parsed = as_uuid(cleaned)
    if parsed is None:
        raise CheckFailed("Invalid source_run identifier.")
    exists = (
        db.query(WorkflowRun.id)
        .filter(WorkflowRun.id == parsed, WorkflowRun.workspace_id == workspace_id)
        .first()
    )
    if exists is None:
        raise CheckFailed("Referenced source_run does not belong to this workspace.")
    return parsed


def _upsert_release_row(
    db: Session,
    *,
    workspace_id: UUID,
    app: PdlcApp,
    run_id: UUID,
    source_run_id: Optional[UUID],
    proposal: ChangeProposal,
    commit: str,
    digest: str,
    image_ref: str,
    provenance_summary: Dict[str, Any],
    released_by: Optional[int],
    now: datetime,
) -> PdlcRelease:
    rel = (
        db.query(PdlcRelease)
        .filter(PdlcRelease.workspace_id == workspace_id, PdlcRelease.release_run_id == run_id)
        .order_by(PdlcRelease.created_at.desc())
        .first()
    )
    if rel is None:
        rel = PdlcRelease(
            workspace_id=workspace_id,
            app_id=app.id,
            source_run_id=source_run_id,
            release_run_id=run_id,
            change_proposal_id=proposal.id,
            commit_sha=commit,
            image_digest=digest,
            image_ref=image_ref or None,
            provenance_verified=True,
            provenance_summary=provenance_summary,
            status=map_proposal_state_to_release_status(proposal.state),
            released_by=released_by,
        )
        db.add(rel)
        db.flush()
    else:
        rel.change_proposal_id = proposal.id
        rel.provenance_verified = True
        rel.provenance_summary = provenance_summary
        if image_ref:
            rel.image_ref = image_ref
    sync_release_status(db, rel, now=now, promote_app=True)
    return rel


def _capture_outcome(
    db: Session, release: PdlcRelease, proposal: ChangeProposal, ticket: Optional[BoardTask],
) -> Tuple[str, Any]:
    """Snapshot return/raise outcome before ``db.commit()`` expires ORM attributes."""
    if proposal.state == states.VERIFIED:
        return (
            "done",
            {
                "release_id": str(release.id),
                "change": str(proposal.id),
                "digest": str(release.image_digest),
                "signed_by": ", ".join(signed_by_names(proposal)),
                "status": "verified",
            },
        )
    if proposal.state in _WAITS:
        return ("wait", _how_it_waits(db, proposal, ticket))
    detail = proposal.outcome_detail or proposal.outcome_code or ""
    return ("ended", (proposal.state, detail, proposal.collected_at is not None))


def _dispatch_outcome(outcome: Tuple[str, Any]) -> Answer:
    kind, payload = outcome
    if kind == "done":
        return payload
    if kind == "wait":
        raise NotYet(payload)
    state, detail, collected = payload
    _raise_ended(state, detail, collected)


def _resolve_validated_release_context(
    db: Session, call: Call, *, commit: str, digest: str, raw_ref: str, now: datetime,
) -> Tuple[WorkflowRun, PdlcApp, ChangeExecutor, Dict[str, Any], Dict[str, Any], str]:
    run = (
        db.query(WorkflowRun)
        .filter(WorkflowRun.id == call.run_id, WorkflowRun.workspace_id == call.workspace_id)
        .first()
    )
    if run is None:
        raise CheckFailed("Workflow run not found.")
    _verify_workflow_declares_provenance_step(db, run)
    prov = _verify_run_build_step(run, expected_commit=commit, expected_digest=digest, expected_image_ref=raw_ref)
    app = find_pdlc_app(db, call.workspace_id, str(call.inputs.get("app") or ""))
    if app is None:
        raise CheckFailed("PDLC app not found in this workspace.")
    if not prov["repository"] or prov["repository"].lower() != app.repository.lower():
        raise CheckFailed("Cannot release: verify-build repository is missing or does not match configured PDLC app.")
    eff_ref = effective_image_ref(app, digest, raw_ref or prov.get("image_ref", ""))
    app_img_repo = (app.image_repository or "").strip()
    if app_img_repo and eff_ref != f"{app_img_repo}@{digest}":
        raise CheckFailed("Cannot release: image_ref does not match app's configured image_repository@digest.")
    executor, template = resolve_executor_and_template(db, call.workspace_id, app, now=now)
    starter = run.started_by
    if starter is None or not people.People(people.members_of(db, call.workspace_id), {}).may(starter, RELEASE_PERMISSION):
        raise CheckFailed(f"{people.name_of(db, starter)} started this run, and may not ask for a release change")
    return run, app, executor, template, prov, eff_ref


def _reuse_existing_release(
    db: Session, call: Call, *, now: datetime,
) -> Optional[Tuple[PdlcRelease, ChangeProposal]]:
    rel = (
        db.query(PdlcRelease)
        .filter(PdlcRelease.workspace_id == call.workspace_id, PdlcRelease.release_run_id == call.run_id)
        .order_by(PdlcRelease.created_at.desc())
        .first()
    )
    if rel is None or rel.change_proposal_id is None:
        return None
    proposal, _ = sync_release_status(db, rel, now=now, promote_app=True)
    if proposal is None:
        return None
    if proposal.state == states.VERIFIED or proposal.state not in states.ENDED:
        return rel, proposal
    return None


def _do_release_change_sync(call: Call) -> Answer:
    try:
        commit = validate_commit_sha(str(call.inputs.get("commit") or "").strip())
        digest = validate_digest(str(call.inputs.get("digest") or "").strip())
    except (SandboxError, ProvenanceVerificationError) as exc:
        raise CheckFailed(str(exc)) from None
    raw_ref = str(call.inputs.get("image_ref") or "").strip()
    db = SessionLocal()
    try:
        now = utc_now()
        run, app, executor, template, prov, eff_ref = _resolve_validated_release_context(
            db, call, commit=commit, digest=digest, raw_ref=raw_ref, now=now,
        )
        ticket = _run_ticket(db, call, lock=True)
        reused = _reuse_existing_release(db, call, now=now)
        if reused is not None:
            rel, proposal = reused
        else:
            source_run_id = _validate_source_run_id(db, call.workspace_id, str(call.inputs.get("source_run") or ""))
            wanted = _build_release_ask(
                app, executor, template, task_id=ticket.id, step=call.step,
                commit=commit, digest=digest, image_ref=eff_ref,
            )
            try:
                proposal = ask_for_change(db, call.workspace_id, wanted, Asker(user_pk=run.started_by), now=now)
            except ChangeProblem as problem:
                raise CheckFailed(problem.message.rstrip(".")) from problem
            rel = _upsert_release_row(
                db, workspace_id=call.workspace_id, app=app, run_id=call.run_id, source_run_id=source_run_id,
                proposal=proposal, commit=commit, digest=digest, image_ref=eff_ref,
                provenance_summary=prov, released_by=run.started_by, now=now,
            )
        outcome = _capture_outcome(db, rel, proposal, ticket)
        db.commit()
        return _dispatch_outcome(outcome)
    finally:
        db.close()


def _already_release_change_sync(call: Call) -> Optional[Answer]:
    db = SessionLocal()
    try:
        rel = (
            db.query(PdlcRelease)
            .filter(PdlcRelease.workspace_id == call.workspace_id, PdlcRelease.release_run_id == call.run_id)
            .order_by(PdlcRelease.created_at.desc())
            .first()
        )
        if rel is None or rel.change_proposal_id is None:
            return None
        proposal, _ = sync_release_status(db, rel, now=utc_now(), promote_app=True)
        if proposal is None:
            return None
        ticket = (
            db.query(BoardTask)
            .filter(BoardTask.id == proposal.task_id, BoardTask.workspace_id == call.workspace_id)
            .first()
            if proposal.task_id is not None
            else None
        )
        outcome = _capture_outcome(db, rel, proposal, ticket)
        db.commit()
        return _dispatch_outcome(outcome)
    finally:
        db.close()


def _take_back_release_change_sync(call: Call) -> None:
    db = SessionLocal()
    try:
        rel = (
            db.query(PdlcRelease)
            .filter(PdlcRelease.workspace_id == call.workspace_id, PdlcRelease.release_run_id == call.run_id)
            .order_by(PdlcRelease.created_at.desc())
            .first()
        )
        if rel is None or rel.change_proposal_id is None:
            return
        now = utc_now()
        try:
            proposal = change_in(db, call.workspace_id, rel.change_proposal_id, now=now, lock=True)
        except ChangeProblem:
            return
        if proposal.state in _NOT_BEGUN and proposal.collected_at is None:
            decline(db, call.workspace_id, proposal.id, by=ACTOR, user_pk=None, now=now)
            rel.status = RELEASE_STATUS_FAILED
            db.commit()
    finally:
        db.close()


async def do_release_change(call: Call) -> Answer:
    """Ask the configured PRD-316 Executor to apply the verified build digest (PRD-321 US-302)."""
    return await asyncio.to_thread(_do_release_change_sync, call)


async def already_release_change(call: Call) -> Optional[Answer]:
    """Poll PRD-316 ``ChangeProposal`` state, sync ``PdlcRelease``, and promote app on ``VERIFIED``."""
    return await asyncio.to_thread(_already_release_change_sync, call)


async def take_back_release_change(call: Call) -> None:
    """Withdraw an uncollected release ``ChangeProposal`` when a run is stopped or cancelled."""
    await asyncio.to_thread(_take_back_release_change_sync, call)


def _release_build_definition(db: Session, workspace_id: UUID) -> Optional[WorkflowDefinition]:
    return (
        db.query(WorkflowDefinition)
        .filter(
            WorkflowDefinition.workspace_id == workspace_id,
            WorkflowDefinition.name == RELEASE_BUILD_NAME,
            WorkflowDefinition.archived_at.is_(None),
        )
        .first()
    )


def ensure_release_build_workflow(
    db: Session, workspace_id: UUID, *, saved_by: int, _retrying: bool = False,
) -> Tuple[WorkflowDefinition, bool]:
    """Ensure ``release-a-build`` exists; auto-confirm ONLY on fresh seed when ``confirm.is_alone`` holds."""
    from services.workflow_engine import confirm, store
    from services.workflow_engine.checks.here import checks_to_read

    found = _release_build_definition(db, workspace_id)
    just_created = False
    if found is None:
        try:
            saved = store.create(
                db,
                workspace_id,
                RELEASE_BUILD_WORKFLOW_YAML,
                saved_by=saved_by,
                note="Built-in PDLC Release a build workflow",
            )
        except store.NameTaken:
            raise ReleaseBuildError(
                "The 'Release a build' workflow is archived in this workspace. Restore it on the Workflows page first."
            ) from None
        except IntegrityError:
            db.rollback()
            if not _retrying:
                return ensure_release_build_workflow(db, workspace_id, saved_by=saved_by, _retrying=True)
            raise
        found = store.definition(db, workspace_id, saved.definition_id)
        just_created = True
    else:
        saved = store.version(db, found)

    checks = checks_to_read(db, workspace_id)
    if store.may_run(db, found, checks) is not None:
        return found, False

    if confirm.waits(saved, store.body_of(saved), checks):
        members = people.members_of(db, workspace_id)
        if just_created and confirm.is_alone(members, saved_by):
            store.let_run(db, workspace_id, found.id, saved.version, saved_by)
            return found, False
        return found, True
    return found, False


def _step_answer_text(steps: Mapping[str, Any], step_id: str, field: str) -> str:
    entry = steps.get(step_id)
    if not isinstance(entry, Mapping) or entry.get("state") in (None, "off"):
        return ""
    ans = entry.get("answer") or entry.get("gave") or {}
    return str(ans.get(field) or "").strip() if isinstance(ans, Mapping) else ""


def _append_unique_sha(candidates: List[str], sha: str) -> None:
    if sha and sha.lower() not in {c.lower() for c in candidates}:
        candidates.append(sha)


def _merged_and_head(db: Session, source_run: WorkflowRun) -> List[str]:
    record = source_run.record if isinstance(source_run.record, Mapping) else {}
    steps = record.get("steps") if isinstance(record.get("steps"), Mapping) else {}
    candidates: List[str] = []
    merged_as = _step_answer_text(steps, "merge", "merged_as")
    if merged_as and merges_for_real(db, source_run):
        _append_unique_sha(candidates, merged_as)
    head = next((sha for sid in _COMMIT_STEPS if (sha := _step_answer_text(steps, sid, "commit"))), "")
    _append_unique_sha(candidates, head or _fact_commit(source_run))
    return candidates


def _fact_commit(source_run: WorkflowRun) -> str:
    facts = source_run.facts if isinstance(source_run.facts, Mapping) else {}
    return str(facts.get("commit") or "").strip()


def commits_of_change(db: Session, source_run: WorkflowRun) -> List[str]:
    """The commits a build of this change may be of: the merged one, then the head it ended on. Never one it started from.

    The merged one counts only when the run's own version merges with a real merge check, not when a step just says so."""
    return [sha.lower() for sha in _merged_and_head(db, source_run)]


def _source_run_commits(db: Session, source_run: WorkflowRun) -> Tuple[Optional[str], List[str]]:
    candidates = _merged_and_head(db, source_run)
    _append_unique_sha(candidates, _fact_commit(source_run))
    return (candidates[0] if candidates else None), candidates


def _validate_commit_or_raise(raw: str) -> str:
    try:
        return validate_commit_sha(raw.strip())
    except SandboxError as exc:
        raise ReleaseBuildError(str(exc)) from None


def _validate_digest_or_raise(raw: str) -> str:
    try:
        return validate_digest(raw)
    except ProvenanceVerificationError as exc:
        raise ReleaseBuildError(str(exc)) from None


def _validate_source_run(db: Session, workspace_id: UUID, source_run: WorkflowRun) -> None:
    if source_run.workspace_id != workspace_id:
        raise ReleaseNotFoundError("Source change proof run not found in this workspace.")
    defn_name = (
        db.query(WorkflowDefinition.name)
        .filter(WorkflowDefinition.id == source_run.definition_id, WorkflowDefinition.workspace_id == workspace_id)
        .scalar()
    )
    if defn_name not in _SOURCE_WORKFLOW_NAMES:
        raise ReleaseBuildError("Source run is not a PDLC change proof workflow.")
    if source_run.state != FINISHED:
        raise ReleaseBuildError("Source change proof run has not finished yet.")
    record = source_run.record if isinstance(source_run.record, Mapping) else {}
    steps = record.get("steps") if isinstance(record.get("steps"), Mapping) else {}
    completed = any(
        isinstance(steps.get(sid), Mapping) and steps[sid].get("state") == "done"
        for sid in _SOURCE_COMPLETION_STEPS
    )
    if not completed:
        raise ReleaseBuildError("Source change proof run has no completed proof or merge step.")


def _resolve_source_app(
    db: Session, workspace_id: UUID, source_run: WorkflowRun, app: Optional[PdlcApp],
) -> PdlcApp:
    facts = source_run.facts if isinstance(source_run.facts, Mapping) else {}
    source_app_ref = str(facts.get("app") or facts.get("repo") or "")
    source_app = find_pdlc_app(db, workspace_id, source_app_ref) if source_app_ref else None
    if app is None:
        if source_app is None:
            raise ReleaseNotFoundError("Could not resolve PDLC app from source change proof run.")
        return source_app
    if app.workspace_id != workspace_id:
        raise ReleaseNotFoundError("PDLC app does not belong to this workspace.")
    if source_app is not None and app.id != source_app.id:
        raise ReleaseBuildError(f"App '{app.name}' does not match source run's app '{source_app.name}'.")
    return app


def _resolve_source_run_commit(db: Session, source_run: WorkflowRun, commit: Optional[str]) -> str:
    default_sha, allowed_shas = _source_run_commits(db, source_run)
    if not allowed_shas:
        raise ReleaseBuildError("Source run has no verified or merged commit SHA.")
    if commit and commit.strip():
        clean_commit = _validate_commit_or_raise(commit)
        if clean_commit.lower() not in {s.lower() for s in allowed_shas}:
            raise ReleaseBuildError(
                f"Commit {clean_commit[:12]} does not match source run's verified or merged commit."
            )
        return clean_commit
    return _validate_commit_or_raise(default_sha or "")


def _resolve_release_target(
    db: Session,
    workspace_id: UUID,
    *,
    source_run: Optional[WorkflowRun],
    app: Optional[PdlcApp],
    commit: Optional[str],
) -> Tuple[PdlcApp, str]:
    if source_run is None:
        if app is None or app.workspace_id != workspace_id:
            raise ReleaseNotFoundError("PDLC app not found in this workspace.")
        if not (commit or "").strip():
            raise ReleaseBuildError("Commit SHA is required.")
        return app, _validate_commit_or_raise(commit or "")
    _validate_source_run(db, workspace_id, source_run)
    resolved_app = _resolve_source_app(db, workspace_id, source_run, app)
    resolved_commit = _resolve_source_run_commit(db, source_run, commit)
    return resolved_app, resolved_commit


def _require_app_release_fields(app: PdlcApp) -> None:
    missing = [
        k for k, v in (
            ("release_executor_name", app.release_executor_name),
            ("release_template_name", app.release_template_name),
            ("release_digest_field", app.release_digest_field),
            ("release_resource", app.release_resource),
        )
        if not (v or "").strip()
    ]
    if missing:
        raise ReleaseBuildError(f"App '{app.name}' is missing release configuration: {', '.join(missing)}.")


def _record_release_started_audit(
    db: Session,
    workspace_id: UUID,
    actor_id: int,
    run: WorkflowRun,
    app: PdlcApp,
    *,
    source_run: Optional[WorkflowRun],
    commit: str,
    digest: str,
) -> None:
    AuditService(db).add(
        workspace_id,
        actor_id,
        "pdlc_release:started",
        **resource(run),
        details={
            "run_id": str(run.id),
            "source_run_id": str(source_run.id) if source_run is not None else None,
            "app_id": str(app.id),
            "app_name": app.name,
            "repo": app.repository,
            "commit": commit,
            "digest": digest,
        },
    )


def start_release_build_run(
    db: Session,
    workspace_id: UUID,
    *,
    actor_id: int,
    created_by: str,
    digest: str,
    source_run: Optional[WorkflowRun] = None,
    app: Optional[PdlcApp] = None,
    commit: Optional[str] = None,
) -> WorkflowRun:
    """Start a ``release-a-build`` workflow run and emit ``pdlc_release:started`` audit row."""
    from services.pdlc.prove_pr import WorkflowConfirmationRequiredError, is_pdlc_enabled
    from services.workflow_engine import start

    if not is_pdlc_enabled(db, workspace_id):
        raise ReleaseBuildError("PDLC is not enabled for this workspace.")
    clean_digest = _validate_digest_or_raise(digest)
    resolved_app, clean_commit = _resolve_release_target(
        db, workspace_id, source_run=source_run, app=app, commit=commit,
    )
    _require_app_release_fields(resolved_app)
    defn, waits_confirmation = ensure_release_build_workflow(db, workspace_id, saved_by=actor_id)
    if waits_confirmation:
        raise WorkflowConfirmationRequiredError(
            "The 'Release a build' workflow requires a second person to confirm version "
            f"{defn.latest_version} before runs can start.",
            definition_id=defn.id,
            version=defn.latest_version,
        )
    facts = {
        "app": str(resolved_app.id),
        "repo": str(resolved_app.repository),
        "commit": clean_commit,
        "digest": clean_digest,
        "source-run": str(source_run.id) if source_run is not None else NO_SOURCE_RUN_SENTINEL,
    }
    run = start.start(db, workspace_id, defn.id, facts, start.Starter(person=actor_id, created_by=created_by))
    run.because = {
        "source": RELEASE_BUILD_SOURCE,
        "app_id": str(resolved_app.id),
        "source_run_id": str(source_run.id) if source_run is not None else None,
        "commit": clean_commit,
        "digest": clean_digest,
    }
    _record_release_started_audit(
        db, workspace_id, actor_id, run, resolved_app, source_run=source_run, commit=clean_commit, digest=clean_digest,
    )
    db.flush()
    return run
