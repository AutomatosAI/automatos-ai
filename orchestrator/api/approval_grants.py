"""PRD-181 S2 (F060) — approval-grant API.

The human-in-the-loop surface for the durable approval grants that gate board
tasks, playbook runs, and (future) scheduled/webhook agents. A pending grant
holds its subject blocked; granting it here authorises the subject and re-queues
a blocked board task; revoking a live grant retracts the authorisation.

PRD-266 D16 (Gerard, 20 Oct, #1253) reverses PRD-196 S2's admin-only posture: an owner, admin or
editor decides an approval; revoke keeps ``require_workspace_admin`` (PRD-185 S12). PRD-292 (owner's
decision, 4 Dec 2026): questions are read by every workspace role and answered by members too;
approvals unchanged. The list (``require_workspace_question_reader``) serves ``kind=question`` to any
role and every other list, no kind included, to the approvals rule only; grant, deny (a question's
dismiss) and answer (``require_grant_answerer``) pick the rule by the grant (``answered_as_a_question``).

Every state change is audited (governance action) via the S1 nullable-user audit
path — the actor here is the human approver.

PRD-289 Wave 1 (§5.6, US-106): a card raised in a room's turn is answered (grant, deny, answer) by the person
whose mention raised it, alone (``services.rooms.approvals``); its call and its click's line run under the room's mark.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, NamedTuple, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from core.auth.dependencies import RequestContext
from core.auth.workspace_admin import (require_grant_answerer, require_grant_revoker, require_workspace_answerer,
                                       require_workspace_question_reader)
from core.database.database import get_db
from core.models.approval_grants import KIND_QUESTION, SUBJECT_BOARD_TASK, SUBJECT_WORKFLOW_STEP, ApprovalGrant, GrantStatus, answered_as_a_question
from api.approval_grant_lapses import the_card_can_run
from api.approval_grant_refusals import approval_not_question, question_not_approval  # F091-A2
from core.services.approval_grants import approval_values
from core.models.core import BoardTask
from modules.policy.ai_act import oversight_for_risk
from services import approvals_waiting, click_memory
from services.click_memory import APPROVED, DECLINED, remembers_the_decision
from services.click_results import answered_in_the_room, denied_in_the_chat, executed_summary, failed_summary, said_in_the_chat
from services.mcp_server.approvals import runs_for_its_key
from services.rooms.approval_followup import queue_room_approval_followup
from services.rooms.approvals import (answered_by_its_asker, as_the_caller_sees_them, in_its_room, revoked_by_its_asker,
                                      room_of, runs_in_its_room)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/approval-grants", tags=["approval-grants"])


def grant_with_oversight(grant: ApprovalGrant) -> Dict[str, Any]:
    """A grant dict enriched with its EU-AI-Act Art.14 oversight tier + rationale.

    PRD-196 S1 (P2-15, governance I.1): the approvals inbox card shows *why* a
    human is in the loop. Rather than let the client invent a rationale, the list
    response carries the pure ``oversight_for_risk`` mapping for the grant's risk
    tier — fail-safe to human-in-the-loop when the risk is unknown/absent
    (mirroring ``ai_act.py``'s conservative fallback).
    """
    data = grant.to_dict()
    data["oversight"] = oversight_for_risk(grant.risk_tier).to_dict()
    return data


def _grant_payload(db: Session, grant: ApprovalGrant) -> Dict[str, Any]:
    """List payload for one grant. Question-kind rows carry their blocked
    cascade (PRD-225) so the Questions tab renders the downstream work stuck
    behind the ask without a second round-trip, and ``answered_by_approvers`` (PRD-292: a card
    answered as an approval, ``answered_as_a_question`` false, which a member reads and does not answer)."""
    data = grant_with_oversight(grant)
    if getattr(grant, "kind", None) == KIND_QUESTION:
        data["answered_by_approvers"] = not answered_as_a_question(grant)
        if grant.subject_type == SUBJECT_BOARD_TASK:
            from services.ask_cascade import board_task_cascade_detail

            data["cascade"] = board_task_cascade_detail(db, grant.workspace_id, grant.subject_id)
        else:
            data["cascade"] = {"total": 0, "tasks": []}
    return data


def _actor_ref(ctx: RequestContext) -> str:
    # PRD-234: RequestContext carries the principal as ctx.user.id — the older
    # attribute lookup recorded every Governance approval as user:unknown.
    from services.board_consent import actor_ref

    return actor_ref(ctx)


def _audit(db: Session, ctx: RequestContext, action: str, grant: ApprovalGrant) -> None:
    try:
        from core.workspaces.audit import AuditService

        AuditService(db).log(
            workspace_id=str(grant.workspace_id),
            user_id=None,  # the signed-in caller, filled in by the writer
            action=action,
            resource_type="approval_grant",
            resource_id=str(grant.id),
            resource_name=f"{grant.subject_type}:{grant.subject_id}",
            details={
                "subject_type": grant.subject_type,
                "subject_id": grant.subject_id,
                "status": grant.status,
            },
        )
    except Exception:
        logger.warning("[approval_grants.api] audit failed for %s", action, exc_info=True)


@router.get("")
def list_grants(
    status: Optional[str] = None,
    kind: Optional[str] = None,
    room_id: Optional[UUID] = None,
    ctx: RequestContext = Depends(require_workspace_question_reader),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """List this workspace's approval grants, newest first (pending approvals: those still in time first).
    Filter by ``status``, ``kind``, and/or ``room_id``: the Questions tab reuses THIS route with ``kind=question``
    (PRD-225), its rows enriched with their blocked cascade. PRD-292: any role reads ``kind=question``
    (``services.question_reads``). Passing ``room_id`` verifies the caller is an active member of that room in this
    workspace (404 otherwise) and returns only grants raised in that room — still filtered by
    ``as_the_caller_sees_them`` so non-askers never read another person's card details."""
    if kind != KIND_QUESTION:  # every other list holds approvals: 403 ANSWERER_ONLY but for those who decide them
        require_workspace_answerer(ctx=ctx, db=db)
    q = db.query(ApprovalGrant).filter(ApprovalGrant.workspace_id == ctx.workspace_id,
                                       ApprovalGrant.subject_type != SUBJECT_WORKFLOW_STEP)  # PRD-320: on its run
    if room_id is not None:
        from services.rooms.access import room_for_member

        opened = room_for_member(db, ctx, room_id)
        q = q.filter(ApprovalGrant.details["caller_context"]["conversation_id"].astext == str(opened.room.id))
    if status:
        q = q.filter(ApprovalGrant.status == status)
    if kind:
        q = q.filter(ApprovalGrant.kind == kind)
    rows: List[ApprovalGrant] = q.order_by(*approvals_waiting.list_order(status, kind)).limit(200).all()
    # F091-E1: every card says whose job it is — the agent and the ticket.
    from services.grant_owners import grant_owners
    from services.question_reads import as_a_question_reader_sees_them

    owners = grant_owners(db, ctx.workspace_id, rows)
    shown = as_the_caller_sees_them(db, ctx, rows, [{**_grant_payload(db, g), "owner": owners.get(g.id)} for g in rows])  # PRD-289
    shown = approvals_waiting.with_stopped_waiting(db, ctx.workspace_id, rows, shown)  # PRD-315 2.1: expired says so
    return {"grants": as_a_question_reader_sees_them(db, ctx, shown)}  # PRD-292


def _load_grant(db: Session, ctx: RequestContext, grant_id: int) -> ApprovalGrant:
    grant = (
        db.query(ApprovalGrant)
        .filter(ApprovalGrant.id == grant_id, ApprovalGrant.workspace_id == ctx.workspace_id)
        .first()
    )
    if grant is None:
        raise HTTPException(status_code=404, detail="Approval grant not found")
    return grant


@router.post("/{grant_id}/grant", dependencies=[Depends(answered_by_its_asker)])  # PRD-289: a room card's asker
async def grant_approval(
    grant_id: int,
    ctx: RequestContext = Depends(require_grant_answerer),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Approve a pending grant (a human says yes) and re-queue any blocked subject."""
    grant = await give_the_approval(db, ctx, _load_grant(db, ctx, grant_id))
    return {"grant": grant.to_dict()}


async def give_the_approval(db: Session, ctx: RequestContext, grant: ApprovalGrant) -> ApprovalGrant:
    """A person's yes to ``grant``: the one path ``/grant`` and a held ticket's Approve
    (``api.board_ticket_holds``) both take. The caller has already checked who may answer it
    (``require_grant_answerer``, ``answered_by_its_asker``). Flips it PENDING -> GRANTED once,
    commits, resumes its subject, posts the click's line, audits it and remembers the decision."""
    # PRD-225: a question is answered, never approved — /answer is its only
    # completion path (a yes/no can't stand in for a free-text decision).
    if grant.kind == KIND_QUESTION:
        raise HTTPException(status_code=422, detail=question_not_approval(grant))
    the_card_can_run(db, grant)  # P256-FIX-N17-3: not pending, replaced or expired: 422, nothing runs

    # F193: two approvals at once (a double click, two admins) both read PENDING
    # and both resumed the call. The flip is a compare-and-set: only the approval
    # that turns PENDING into GRANTED resumes anything.
    if not _cas_grant(db, grant, actor=_actor_ref(ctx), now=datetime.now(timezone.utc)):
        raise HTTPException(status_code=422, detail=(
            f"This approval was already decided (status: {grant.status}); nothing ran again."))
    # COMMIT THE YES BEFORE RESUMING (2026-08-06 incident, grant 77).
    # SessionLocal runs autoflush=False, and the resume re-enters the
    # confirmation gate, whose consume_tool_grant() runs real SQL — an
    # uncommitted GRANTED row is still 'pending' to that query, so the gate
    # re-asked and the human's approval executed nothing. Committing first
    # makes the recorded yes visible to the gate AND durable even if the
    # resume itself crashes; the follow-up commit persists executed_result.
    db.commit()
    _audit(db, ctx, "approval_grant:granted", grant)  # before the resume, which may raise
    # PRD-193 S4: for tool_call subjects this re-dispatches the stored call
    # (consume-then-execute against the now-committed grant).
    await _requeue_subject(db, grant)
    db.commit()
    with in_its_room(db, grant):  # PRD-289 §5.6: a room's line is posted under the card's room mark
        click_msg = said_in_the_chat(db, grant)  # PRD-256 FX-009: the chat's next turn reads what the click ran
    queue_room_approval_followup(db, grant, click_msg)
    await click_memory.remember_the_click(db, ctx, grant.id, APPROVED)  # P256-FIX-N13-4: the owner's click reaches what Auto knows
    return grant


def _cas_grant(db: Session, grant: ApprovalGrant, *, actor: str, now: datetime) -> bool:
    """Flip ``grant`` PENDING -> GRANTED only while it is still PENDING (F193): the
    approval that wins resumes the call; one that lost matches 0 rows, and the
    caller answers "already decided". The in-memory row is synced either way. It
    writes ``approval_values``, as ``record_operator_consent``'s yes does: a board
    ticket's approval runs a full window from now."""
    values = approval_values(grant, granted_by=actor, now=now)
    flipped = (
        db.query(ApprovalGrant)
        .filter(ApprovalGrant.id == grant.id, ApprovalGrant.status == GrantStatus.PENDING.value)
        .update(values, synchronize_session=False)
    )
    if not flipped:
        db.rollback()
        db.refresh(grant)
        return False
    for name, value in values.items():
        setattr(grant, name, value)
    return True


def _cas_resolve_grant(
    db: Session,
    grant: ApprovalGrant,
    *,
    to_status: str,
    allowed_from: tuple,
    actor: str,
    now: datetime,
) -> bool:
    """Atomically flip ``grant.status`` to ``to_status`` ONLY while it is still
    one of ``allowed_from`` — the compare-and-swap that stops a deny / revoke
    racing a just-applied answer (or another deny / revoke) from overwriting an
    already-resolved grant (P225-RVW-18: the RVW-14 pattern extended to the two
    resolve endpoints that lacked it).

    Returns ``True`` if THIS call won the flip (the caller proceeds to
    ``_fail_subject`` / audit-as-success); ``False`` means the grant was already
    resolved, and the caller MUST 422 with no in-memory mutate, no
    ``_fail_subject`` and no audit-as-success — never an unconditional commit.
    ``UPDATE ... WHERE id AND status IN (allowed_from)`` is atomic in Postgres, so
    the race-loser matches 0 rows and is a safe no-op. ``synchronize_session=False``
    leaves the ORM row stale, so on a win the in-memory row is synced for the
    caller's ``_fail_subject`` / ``to_dict`` / audit.
    """
    flipped = (
        db.query(ApprovalGrant)
        .filter(
            ApprovalGrant.id == grant.id,
            ApprovalGrant.status.in_(list(allowed_from)),
        )
        .update(
            {
                ApprovalGrant.status: to_status,
                ApprovalGrant.revoked_at: now,
                ApprovalGrant.revoked_by: actor,
            },
            synchronize_session=False,
        )
    )
    if not flipped:
        db.rollback()
        db.refresh(grant)
        return False
    grant.status = to_status
    grant.revoked_at = now
    grant.revoked_by = actor
    return True


@router.post("/{grant_id}/deny", dependencies=[Depends(answered_by_its_asker)])  # PRD-289: a room card's asker
@remembers_the_decision(DECLINED)  # P256-FIX-N13-4: a decline is remembered too
def deny_approval(
    grant_id: int,
    ctx: RequestContext = Depends(require_grant_answerer),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Refuse a pending grant. An approval denial FAILS the subject; a question
    denial is a *dismiss* — the subject stays blocked and the asker may re-ask
    (PRD-225 baked decision), so no answer is fabricated and the trail is kept."""
    grant = _load_grant(db, ctx, grant_id)
    is_question = grant.kind == KIND_QUESTION

    # Atomic pending→denied flip. A /deny racing a just-applied /answer (dismiss in
    # the Questions tab while a Telegram reply answers) must NOT overwrite the
    # answered row to 'denied' (P225-RVW-18) — the CAS loser 422s and changes
    # nothing, so the audit log never carries BOTH answered and dismissed for one id.
    if not _cas_resolve_grant(
        db, grant,
        to_status=GrantStatus.DENIED.value,
        allowed_from=(GrantStatus.PENDING.value,),
        actor=_actor_ref(ctx),
        now=datetime.now(timezone.utc),
    ):
        raise HTTPException(status_code=422, detail=f"Grant is not pending (status: {grant.status})")

    if not is_question:
        # Only an approval denial fails the subject. A dismissed question leaves
        # the parked subject blocked — answering "use your judgment" is the
        # one-click unblock path.
        _fail_subject(db, grant)
    else:
        # F140: a run that stopped to ask has nobody left to re-ask: the owner's
        # no closes it (cancelled, its card done), never as a failure.
        from services.playbook_owner_ask import ask_marker, dismiss_stopped_run

        if ask_marker(grant) is not None:
            dismiss_stopped_run(db, grant)
    db.commit()
    with in_its_room(db, grant):  # PRD-289 §5.6 / #1805: mirror decline/dismiss into the room thread
        denied_in_the_chat(db, grant)
    _audit(db, ctx, "question:dismissed" if is_question else "approval_grant:denied", grant)
    return {"grant": grant.to_dict()}


@router.post("/{grant_id}/revoke", dependencies=[Depends(revoked_by_its_asker)])  # PRD-289: a room card's asker, under the admin gate
def revoke_approval(
    grant_id: int,
    ctx: RequestContext = Depends(require_grant_revoker),  # require_workspace_admin, and D19 for a prompt card
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Retract a granted authorisation before it expires."""
    grant = _load_grant(db, ctx, grant_id)

    # Atomic flip from pending|granted → revoked. A /revoke racing another
    # /revoke (or a deny) must apply exactly once; the CAS loser 422s and leaves
    # the winning resolution intact — no self-contradictory audited row
    # (P225-RVW-18, the RVW-14 pattern extended to revoke).
    if not _cas_resolve_grant(
        db, grant,
        to_status=GrantStatus.REVOKED.value,
        allowed_from=(GrantStatus.PENDING.value, GrantStatus.GRANTED.value),
        actor=_actor_ref(ctx),
        now=datetime.now(timezone.utc),
    ):
        raise HTTPException(status_code=422, detail=f"Grant cannot be revoked (status: {grant.status})")

    db.commit()
    _audit(db, ctx, "approval_grant:revoked", grant)
    return {"grant": grant.to_dict()}


# ---------------------------------------------------------------------------
# PRD-225 — answer a question and resume the parked subject
# ---------------------------------------------------------------------------

class AnswerRequest(BaseModel):
    """The human's answer: free text and/or one of the offered options."""

    answer_text: Optional[str] = None
    option: Optional[str] = None


@router.post("/{grant_id}/answer", dependencies=[Depends(answered_by_its_asker)])  # PRD-289: a room card's asker
async def answer_question(
    grant_id: int,
    body: AnswerRequest,
    ctx: RequestContext = Depends(require_grant_answerer),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Answer a pending question: record the answer, resume the parked subject
    through the SAME machinery a grant uses, and confirm into chat.

    ``pending → granted`` on a ``kind='question'`` row. The Q&A is appended to the
    subject's execution context (board task ``planning_data.human_qa`` or the
    tool-call resume payload) so the agent's next run reads the answer verbatim.
    """
    grant = _load_grant(db, ctx, grant_id)
    if grant.kind != KIND_QUESTION:
        raise HTTPException(
            status_code=422, detail=approval_not_question(grant, body.answer_text or body.option or ""),
        )
    if grant.status != GrantStatus.PENDING.value:
        raise HTTPException(
            status_code=422, detail=f"Question is not open (status: {grant.status})"
        )

    answer = (body.answer_text or body.option or "").strip()
    if not answer:
        raise HTTPException(status_code=422, detail="answer_text or option is required")
    # A chosen option must be one of the offered choices; free text is unconstrained.
    if body.option and not body.answer_text:
        options = grant.options if isinstance(grant.options, list) else []
        if options and body.option not in options:
            raise HTTPException(
                status_code=422, detail="option is not one of the offered choices"
            )

    await apply_question_answer(db, grant, answer_text=answer, answered_by=_actor_ref(ctx))
    _audit(db, ctx, "question:answered", grant)
    return {"grant": grant.to_dict()}


class AnswerOutcome(NamedTuple):
    """Result of :func:`apply_question_answer`, so a caller can confirm HONESTLY.

    ``applied`` — THIS call won the compare-and-swap and recorded the answer (a
    race-loser is ``False``). ``resumed`` — the parked subject was genuinely
    re-queued / resumed (a terminal or no-op subject is ``False``). The Telegram
    bridge branches its confirmation on BOTH so it never tells a human 'the agent
    is resuming' for an answer that lost the race or resumed nothing — the
    RVW-11 honesty gate reaching the second confirmation channel (P225-RVW-17).
    ``grant`` is the committed winning row either way (a bare-grant caller that
    ignores the tuple is unaffected).
    """
    grant: ApprovalGrant
    applied: bool
    resumed: bool


async def apply_question_answer(
    db: Session, grant: ApprovalGrant, *, answer_text: str, answered_by: str
) -> "AnswerOutcome":
    """Record an answer and resume the parked subject — the shared service the
    HTTP endpoint AND the Telegram bridge both call (PRD-225 US-005; the bridge
    is NOT an HTTP self-call). Assumes the caller validated kind='question' +
    status pending.

    ``pending → granted``; the Q&A is appended to the subject's execution context
    and the work resumes through the EXISTING ``_requeue_subject``. Returns an
    :class:`AnswerOutcome` — ``(grant, applied, resumed)`` — so a caller can
    confirm honestly; callers that only need the grant read ``outcome.grant``
    (the HTTP ``answer_question`` path ignores the tuple entirely and is
    unaffected).
    """
    from core.services.approval_grants import answer_pending_grant

    now = datetime.now(timezone.utc)

    # Compare-and-swap the pending→granted flip so two concurrent answers to the
    # same question cannot BOTH apply (P225-RVW-14). Authorization is chat-scoped,
    # not principal-scoped — any member of a shared authorized group chat can
    # answer, and there is no default rate limit — so a reply racing POST /answer,
    # or two '/answer' messages, is reachable. ``UPDATE ... WHERE status='pending'``
    # is atomic in Postgres: the loser's UPDATE matches 0 rows and aborts as a safe
    # no-op — one human_qa entry, one resume, one confirmation. The statement lives
    # in the grants lifecycle service; the Canvas path (PRD-245) closes a session
    # hold's row with the same one.
    flipped = answer_pending_grant(db, grant.id, answer_text=answer_text, answered_by=answered_by, now=now)
    if not flipped:
        # Lost the race — another answer already won. Record / resume / confirm
        # nothing (no duplicates); return the committed winning state, flagged
        # applied=False so the caller never claims 'resuming' for a no-op answer.
        db.rollback()
        db.refresh(grant)
        return AnswerOutcome(grant, applied=False, resumed=False)

    # Won the flip. The UPDATE used synchronize_session=False, so sync the
    # in-memory row for _record_answer_on_subject / the confirmation / the caller.
    grant.status = GrantStatus.GRANTED.value
    grant.answer_text = answer_text
    grant.answered_by = answered_by
    grant.answered_at = now
    _record_answer_on_subject(db, grant, answer_text, now)

    # Commit the answer BEFORE resuming — mirror grant_approval's 2026-08-06
    # ordering so the resume path sees a committed, non-pending row.
    db.commit()
    resumed = await _requeue_subject(db, grant)
    db.commit()

    _confirm_answer_into_chat(db, grant, resumed=resumed)
    return AnswerOutcome(grant, applied=True, resumed=resumed)


def _record_answer_on_subject(
    db: Session, grant: ApprovalGrant, answer: str, now: datetime
) -> None:
    """Append the Q&A into the subject's execution context (rebuild-don't-mutate
    the JSONB) so the agent's next run reads the human's answer verbatim."""
    entry = {
        "q": grant.question_md,
        "a": answer,
        "answered_by": grant.answered_by,
        "at": now.isoformat(),
    }
    if grant.subject_type == SUBJECT_BOARD_TASK:
        try:
            task = db.query(BoardTask).get(int(grant.subject_id))
        except (TypeError, ValueError):
            task = None
        if task is not None:
            pdata = dict(task.planning_data or {})
            qa = list(pdata.get("human_qa") or [])
            qa.append(entry)
            task.planning_data = {**pdata, "human_qa": qa}
        return
    # tool_call / playbook_run: the resume payload carries the Q&A.
    details = dict(grant.details or {})
    qa = list(details.get("human_qa") or [])
    qa.append(entry)
    grant.details = {**details, "human_qa": qa}


def _confirm_answer_into_chat(db: Session, grant: ApprovalGrant, *, resumed: bool) -> None:
    """Fail-soft chat confirmation — HONEST about the resume outcome.

    Only claim the work is resuming when it genuinely did (P225-RVW-11). A
    channel-hold answer, or a subject whose resume was a no-op, records the
    answer without a false 'resuming' the human would act on."""
    try:
        if room_of(db, grant) is not None:
            with in_its_room(db, grant):
                answered_in_the_room(db, grant, resumed=resumed)
            return
        from services.chat_messenger import deliver_background_message

        from services.playbook_owner_ask import ask_marker

        subject_label = f"{grant.subject_type.replace('_', ' ')} {grant.subject_id}"
        text = (
            f"Answered — resuming {subject_label}."
            if resumed
            else f"Answer recorded for {subject_label} — nothing to auto-resume."
        )
        if resumed and ask_marker(grant) is not None:  # F140: say what answering did
            text = "Answered — the playbook runs again from step 1 with your answer."
        deliver_background_message(
            db,
            workspace_id=grant.workspace_id,
            text=text,
            source={"origin": "question_answer", "grant_id": grant.id},
            link_type="question",
            link_id=str(grant.id),
        )
    except Exception:  # noqa: BLE001 — confirmation must never fail the answer
        logger.warning(
            "[approval_grants.api] answer confirmation failed for grant %s",
            grant.id, exc_info=True,
        )


def _executed_result_succeeded(grant: ApprovalGrant) -> bool:
    """True iff a tool_call / playbook_run resume actually did work — a stored
    action re-dispatched OK, or a board-linked re-queue fired. A grant carrying
    no re-dispatchable action records success=False (or nothing), so the answer
    confirmation stays honest about a no-op (P225-RVW-11)."""
    details = grant.details if isinstance(grant.details, dict) else {}
    result = details.get("executed_result") or {}
    return bool(result.get("success") or result.get("resumed_via"))


async def _requeue_subject(db: Session, grant: ApprovalGrant) -> bool:
    """On grant, resume the blocked subject. Returns True iff the subject
    GENUINELY resumed, so the chat confirmation never claims 'resuming' for a
    no-op (P225-RVW-11).

    - ``board_task``: return the blocked task to the dispatch queue (unchanged);
      True iff a still-blocked task was re-queued.
    - ``tool_call`` (PRD-193 S4, P2-12): re-dispatch the stored call through
      the spine — or, for board-originated asks, ride the existing board
      re-queue so the re-run completes into the now-active grant (S2). True iff
      a stored action executed / a board re-queue fired.
    - ``playbook_run`` (PRD-204 S7/S8): the watcher's corrective-action
      grants -- ``details.watch_action`` discriminates (rerun / replan /
      reassign / spawn_agent); the stored spec launches and the supervising
      watch follows the work. First real wiring of SUBJECT_PLAYBOOK_RUN.
    - a ``board_task`` question carrying PRD-245's session-ASK marker
      (``details.cli_ask``): a question the session itself asked. The answer is
      written onto the ticket and the ticket goes ``blocked`` → ``assigned``, so
      the host claims it and RESUMES the same session with the answer in its
      prompt. True iff the work actually moved. PRD-253's Plan card
      (``details.cli_plan``) resumes the same way; Reject sends it to review.
    - a ``board_task`` question carrying PRD-245's session-hold marker
      (``details.cli_permission``): the ticket is RUNNING, not parked — the
      answer is the operator's allow/deny for the held command, recorded on the
      ticket for the host's next event flush; never a re-queue. True iff the
      hold was still open (a second answer, from the Canvas card or here, is a
      no-op that says so).
    - anything else (e.g. a ``channel`` trust-gate hold): no resume path,
      returns False. ``platform_ask_human`` refuses tool_call/playbook_run
      questions up front (handlers_asks, P225-RVW-11) because ITS answer path
      no-ops for them, so a question reaches here as a board_task (resumable),
      a PRD-229 clarification park (resumable through the bridge above — filed
      by the ladder through the shared ``stage_question``, not the tool), a
      PRD-245 session hold (answered without resuming; the ticket is running),
      or a channel hold (not resumable).
    """
    from core.models.approval_grants import SUBJECT_PLAYBOOK_RUN, SUBJECT_TOOL_CALL

    if grant.subject_type == SUBJECT_TOOL_CALL:
        # PRD-229 US-005 BRIDGE: a mid-run clarification park is a tool_call grant
        # carrying an OrchestrationTask id parked on THIS ask (no stored call).
        # Bridge the answer into the task's next-run context instead of the
        # PRD-193 stored-call path — this is the missing production caller of
        # apply_answered_clarification (no parallel resume path).
        if _resume_clarification_if_parked(db, grant):
            return True
        await _resume_tool_call(db, grant)
        return _executed_result_succeeded(grant)
    if grant.subject_type == SUBJECT_PLAYBOOK_RUN:
        from services.watch_rerun import resume_playbook_run_grant

        await resume_playbook_run_grant(db, grant)
        return _executed_result_succeeded(grant)
    if grant.subject_type != SUBJECT_BOARD_TASK:
        return False
    from services.cli_host_service import (
        answer_session_ask, answer_session_hold, session_ask_marker, session_hold_marker,
    )
    from services.playbook_owner_ask import ask_marker, rerun_after_answer
    from services.session_plans import answer_session_plan, plan_marker

    # F140: a playbook run stopped to ask the owner. The answer runs the playbook
    # again from step 1 on the same card; its card is never dispatched as a task.
    if ask_marker(grant) is not None:
        return rerun_after_answer(db, grant)
    if session_hold_marker(grant) is not None:
        return answer_session_hold(db, grant)
    # PRD-245 W2: a question the SESSION asked — and PRD-253 Wave P: the Plan card
    # of a session in Plan mode. The answer goes onto the ticket and re-queues it,
    # so the host resumes that same session (a rejected plan goes to review).
    if plan_marker(grant) is not None:
        return answer_session_plan(db, grant)
    if session_ask_marker(grant) is not None:
        return answer_session_ask(db, grant)
    return _requeue_blocked_task(db, grant.workspace_id, grant.subject_id)


def _requeue_blocked_task(db: Session, workspace_id: Any, task_id: Any) -> bool:
    """Return a BLOCKED board task to the dispatch queue. True iff re-queued.

    Extracted unchanged from the board branch of ``_requeue_subject`` so the
    PRD-193 S4 board linkage (a ``tool_call`` grant carrying
    ``details.board_task_id``) resumes through the SAME code path.
    """
    try:
        task = db.query(BoardTask).get(int(task_id))
    except (TypeError, ValueError):
        return False
    if task is None or task.status != "blocked":
        return False
    # F036: a grant resumes the park it was for — never a person's stop. Night
    # 1's ticket 231 was stopped at 23:44 and came back at 23:56 off an approval
    # granted before the stop; the grant is recorded, the ticket stays put.
    from services.operator_stop import operator_stop

    if operator_stop(task):
        logger.info(
            "[approval_grants.api] grant resolved for ticket %s, but a person stopped it — not re-queued",
            task.id,
        )
        return False
    task.status = "assigned"
    task.blocked_at = None
    task.blocked_reason = None
    try:
        from services.board_dispatcher import notify_task_available

        notify_task_available(db, workspace_id=workspace_id, task_id=task.id)
    except Exception:
        logger.warning("[approval_grants.api] notify_task_available failed", exc_info=True)
    return True


def _resume_clarification_if_parked(db: Session, grant: ApprovalGrant) -> bool:
    """PRD-229 US-005 BRIDGE: if this ``tool_call`` grant is a mid-run
    clarification park, bridge the human answer into the parked OrchestrationTask's
    resume context and return True; else return False (a PRD-193 stored-call grant
    resumes through ``_resume_tool_call`` unchanged).

    A clarification park is discriminated precisely: the grant's ``subject_id`` is
    an OrchestrationTask id whose ``input_context`` is parked on THIS ask
    (``pending_ask_id(task) == grant.id``). On match,
    ``apply_answered_clarification`` sets RESUME_KEY (the Q&A) + clears PENDING_KEY,
    so the held task drops out of dispatch_ready's hold and the next 5s coordinator
    tick re-dispatches it — its prompt then carries render_resume_block's Q&A +
    preserved draft. This is the ONLY production caller; no parallel resume path."""
    import uuid as _uuid

    from core.models.orchestration import OrchestrationTask
    from services.clarification_ladder import apply_answered_clarification, pending_ask_id

    # ``OrchestrationTask.id`` is a native ``uuid`` column, so Postgres receives
    # ``= %(id)s::UUID``. A PRD-193 stored-call grant's subject_id is
    # ``"<action>:<32 hex>"``, which raises ``InvalidTextRepresentation`` — and
    # the except below cannot undo that: the transaction is ABORTED, so
    # ``_resume_tool_call``'s own queries then fail with InFailedSqlTransaction
    # and the commit at the end of the answer route raises, returning a 500 to
    # the approver for a grant that was already committed GRANTED. Ask the
    # question before the database does.
    try:
        _uuid.UUID(str(grant.subject_id))
    except (TypeError, ValueError, AttributeError):
        return False
    try:
        task = (
            db.query(OrchestrationTask)
            .filter(OrchestrationTask.id == grant.subject_id)
            .first()
        )
    except Exception:  # noqa: BLE001 — a non-orchestration subject_id is not a clarification park
        logger.debug(
            "[approval_grants.api] clarification bridge: subject_id %s is not an orchestration task",
            grant.subject_id,
        )
        # A failed statement leaves the transaction unusable for everything that
        # follows — the caller's own resume, and its commit.
        try:
            db.rollback()
        except Exception:  # noqa: BLE001
            pass
        return False
    if task is None or str(pending_ask_id(task)) != str(grant.id):
        return False
    return apply_answered_clarification(db, task)


@runs_for_its_key  # PRD-299 US-202: a server key's card resumes on that key's turn, as the key stands now
@runs_in_its_room  # PRD-289 §5.6: a room card's call resumes under the room's mark, for its asker
async def _resume_tool_call(db: Session, grant: ApprovalGrant) -> None:
    """PRD-193 S4 (P2-12): approving must complete the work, not just flip a row.

    Board-originated asks (``details.board_task_id`` present + task still
    blocked) resume via the EXISTING board re-queue — the task re-run retries
    the call and meets the now-active grant (S2), so nothing double-executes
    (locked decision 4: lean board linkage). Everything else re-dispatches the
    stored call directly through ``UnifiedToolExecutor.execute_tool`` — the
    same spine the original call would have taken, so telemetry, the policy
    seam, and outcome capture all fire; nothing is exempted by being approved.

    The outcome lands on ``details.executed_result`` (the S3 card swaps to its executed state).
    Fail LOUD but contained: an honest failure on the grant, never a fake success (dossier C.3),
    never an exception out of the endpoint. PRD-256 FX-011: an agent's send on Auto's ticket first.
    PRD-300 (23 Dec 2026): an agent's dashboard save on a ticket runs its stored call on the click, its yes
    single-use, and only then is the ticket sent back to work; its agent never has to make the same call again.
    """
    from modules.tools.discovery.agent_sends import sends_on_the_click
    from modules.tools.discovery.click_resume import resumed_context
    from modules.tools.discovery.dashboard_standing import runs_on_the_click

    if await sends_on_the_click(db, grant):
        return
    details = dict(grant.details) if isinstance(grant.details, dict) else {}
    board_task_id = details.get("board_task_id")
    on_the_click = runs_on_the_click(details.get("action") or grant.tool_name)
    if board_task_id is not None and not on_the_click and _requeue_blocked_task(db, grant.workspace_id, board_task_id):
        grant.details = {
            **details,
            "executed_result": {
                "resumed_via": "board_task_requeue",
                "board_task_id": board_task_id,
                "executed_at": datetime.now(timezone.utc).isoformat(),
            },
        }
        return

    action = details.get("action") or grant.tool_name
    params = details.get("params")
    params = dict(params) if isinstance(params, dict) else {}
    caller_context = resumed_context(details.get("caller_context"), grant.id)   # RVW-18: judged by the click

    if not action:
        grant.details = {**details, "executed_result": failed_summary("grant carries no stored action to resume")}
        return

    try:
        from modules.tools.execution.unified_executor import UnifiedToolExecutor

        executor = UnifiedToolExecutor(db)
        raw = await executor.execute_tool(
            tool_name=str(action),
            parameters=params,
            agent_id=int(grant.agent_id or 0),
            workspace_id=grant.workspace_id,
            trace_id=f"grant-resume-{grant.id}",
            caller_context=caller_context,
        )
        summary = executed_summary(raw)  # FX-009: with the ids and titles of what it made or changed
    except Exception as exc:
        logger.error(
            "[approval_grants.api] tool_call resume failed for grant %s",
            grant.id, exc_info=True,
        )
        summary = failed_summary(exc)
    grant.details = {**details, "executed_result": summary}
    if board_task_id is not None and on_the_click:
        _requeue_blocked_task(db, grant.workspace_id, board_task_id)  # its agent goes on, the save made


def _fail_subject(db: Session, grant: ApprovalGrant) -> None:
    """On deny, fail the blocked subject (the human refused the action)."""
    from core.models.approval_grants import SUBJECT_PLAYBOOK_RUN, SUBJECT_TOOL_CALL

    if grant.subject_type == SUBJECT_PLAYBOOK_RUN:
        # PRD-204 S7: no launch; the supervising watch parks for a human.
        from services.watch_rerun import fail_playbook_run_grant

        fail_playbook_run_grant(db, grant)
        return
    if grant.subject_type == SUBJECT_TOOL_CALL:
        # PRD-193 S4: a denied call is a no-op (the DENIED row is the record, the card renders it);
        # PRD-256 FX-011: an agent's send on Auto's ticket fails that ticket with the reason.
        from modules.tools.discovery.agent_sends import declined_send
        declined_send(db, grant)
        return
    if grant.subject_type != SUBJECT_BOARD_TASK:
        return
    try:
        task = db.query(BoardTask).get(int(grant.subject_id))
    except (TypeError, ValueError):
        return
    if task is None or task.status != "blocked":
        return
    task.status = "failed"
    task.error_message = "Approval denied by a human reviewer"
    task.completed_at = datetime.now(timezone.utc)
