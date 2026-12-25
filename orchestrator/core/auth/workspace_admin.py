"""PRD-185 S12: the own-workspace observability gate.

A narrow dependency layered on the shared hybrid auth — ``core/auth/hybrid.py``
must never be modified for tier checks (PRD-09 / PRD-143 precedent). It widens the
Command Center health-strip tiles from super-admin-only to the people who run a
workspace, WITHOUT widening the platform/cross-workspace analytics (those keep
``require_super_admin``).

Passes when the principal may read their OWN workspace's health tiles:

- the platform **super-admin** (they satisfy ``require_super_admin`` today), or
- an **owner/admin** of the request's workspace (owns it, or an active
  ``workspace_members`` row with role owner/admin).

Deliberately NARROWER than a generic admin check: API-key / SDK principals
(``system_role='admin'``, no workspace membership) stay refused, matching the
PRD-143 observability posture. Every tile behind this gate is already filtered by
``ctx.workspace_id``, so the gate only decides *who in a workspace* sees health —
it can never surface another tenant's data. Fail-closed: anonymous / plain-member
/ non-member principals refuse.

A paired phone or browser (PRD-266, ``auth_type`` ``device``) has no Clerk identity:
the same rule is read for its bound person by ``users.id``
(``core.auth.principal.resolve_user_pk``). The local operator's device is
``super_admin`` and passes as the operator does. A person signed in to Automatos (PRD-277,
``auth_type`` ``session``) is read the same way, by the ``users.id`` the session lane bound
(``core.auth.principal.claimed_user_pk``), never by email.

PRD-266 D16 (Gerard, 20 Oct; reverses PRD-196's owner/admin posture for these verbs):
``require_workspace_answerer`` is the same rule widened by one role. An owner, admin or
**editor** of the workspace (or the super-admin) answers its questions and grants or
denies its approvals; a viewer, an API key, an SDK key and the saas anonymous principal
do not. Revoking a grant and every health tile stay behind ``require_workspace_admin``.

PRD-292 (owner's decision, 4 Dec 2026): questions are read by every workspace role and answered by
members too; approvals unchanged. An agent's question (an approval grant of kind ``question``,
PRD-225) is read by anyone with a role in the workspace (``require_workspace_question_reader``:
owner, admin, editor, member or viewer) and answered by an owner, admin, editor or member
(``may_answer_workspace_questions``); a viewer reads it and does not answer it. Granting or denying
any other grant, and everything else ``require_workspace_answerer`` gates, stays an owner's, admin's
or editor's (``may_answer_workspace_approvals``). The grant verbs (grant, deny, answer) pick the
rule by the grant itself (``require_grant_answerer``): a question whose answer lets work run or
changes the workspace (a held command, a session's plan, a brand kit proposal, or a question on
any subject but a ticket or a step) is answered as an approval. API keys, SDK keys and the saas
anonymous principal hold no role, so every rule here refuses them, as before.
"""
from __future__ import annotations

from typing import Sequence

from fastapi import Depends, HTTPException, status

from core.auth import person as people
from core.auth.dependencies import RequestContext
from core.auth.device import DEVICE_AUTH_TYPE
from core.auth.hybrid import get_request_context_hybrid
from core.auth.principal import claimed_user_pk, resolve_user_pk
from core.auth.session_lane import SESSION_AUTH_TYPE
from core.auth.super_admin import SUPER_ADMIN_ROLE
from core.database.database import get_db
from core.models.approval_grants import ApprovalGrant, answered_as_a_question
from modules.policy.roles import WorkspaceRole

# workspace_members.role values that administer a workspace.
WORKSPACE_ADMIN_ROLES = (WorkspaceRole.OWNER.value, WorkspaceRole.ADMIN.value)
# PRD-266 D16: the workspace_members.role values that grant or deny approvals.
WORKSPACE_ANSWERER_ROLES = (*WORKSPACE_ADMIN_ROLES, WorkspaceRole.EDITOR.value)
ANSWERER_ONLY = "Only owners, admins and editors can approve or reject approvals."
# A workspace_members.role value the table allows beside WorkspaceRole's four (the first schema's
# 'member'); it holds no permission of the matrix in modules.policy.roles.
WORKSPACE_MEMBER_ROLE = "member"
# PRD-292: the roles that answer an agent's question, and the roles that read one (every role).
WORKSPACE_QUESTION_ANSWERER_ROLES = (*WORKSPACE_ANSWERER_ROLES, WORKSPACE_MEMBER_ROLE)
WORKSPACE_QUESTION_READER_ROLES = (*WORKSPACE_QUESTION_ANSWERER_ROLES, WorkspaceRole.VIEWER.value)
QUESTION_ANSWERER_ONLY = "Only owners, admins, editors and members can answer questions."
QUESTION_READER_ONLY = "Only people in this workspace can read its questions."
# PRD-294 D19: a HARNESS change to a stored prompt is decided by a system admin alone.
# PRD-300: an editor can't change a dashboard, so an editor's yes doesn't either.
DASHBOARD_CARD_ADMIN_ONLY = "Only a workspace owner or admin can decide a change to a dashboard."
A_PERSON_ANSWERS = "Only a person can answer a workflow's card. Sign in, or pair this browser in Settings, and answer again."
SYSTEM_ADMIN_ONLY = "Only a system admin, signed in as a person, can decide a change to a stored prompt."


def _is_device_member_in(db, ctx: RequestContext, roles: Sequence[str]) -> bool:
    """``_is_member_in`` for a paired device: its bound person, by ``users.id``."""
    user_pk = resolve_user_pk(db, ctx) if ctx.workspace_id is not None else None
    if user_pk is None:
        return False
    return people.owns_or_holds_role(db, people.by_user_pk(user_pk), ctx.workspace_id, roles)


def _is_session_member_in(db, ctx: RequestContext, roles: Sequence[str]) -> bool:
    """``_is_member_in`` for a signed-in person: the ``users.id`` the session lane bound, never an email."""
    user_pk = claimed_user_pk(ctx) if ctx.workspace_id is not None else None
    if user_pk is None:
        return False
    return people.owns_or_holds_role(db, people.by_user_pk(user_pk), ctx.workspace_id, roles)


def _is_member_in(db, ctx: RequestContext, roles: Sequence[str]) -> bool:
    """True when ``ctx.user`` owns ``ctx.workspace_id``, or is an active member of it
    whose role is one of ``roles``.

    Mirrors ``hybrid._user_has_workspace_access`` (owner OR active member) and
    narrows it to ``roles``. Owning the workspace always qualifies — the
    personal-workspace owner is its admin by definition. A caller with no
    ``clerk_user_id`` is read by ``users.id`` only on the device and session paths.
    Every path reads by ``users.id`` (``core.auth.person``, PRD-277 US-202).
    """
    user = getattr(ctx, "user", None)
    clerk_uid = getattr(user, "clerk_user_id", None) if user else None
    if not clerk_uid and getattr(ctx, "auth_type", None) == DEVICE_AUTH_TYPE:
        return _is_device_member_in(db, ctx, roles)
    if not clerk_uid and getattr(ctx, "auth_type", None) == SESSION_AUTH_TYPE:
        return _is_session_member_in(db, ctx, roles)
    if not clerk_uid or ctx.workspace_id is None:
        return False
    return people.owns_or_holds_role(db, people.by_clerk_id(clerk_uid), ctx.workspace_id, roles)


def _super_admin_or_member_in(db, ctx: RequestContext, roles: Sequence[str]) -> bool:
    """The platform super-admin (operator view of every workspace), or a member of
    THIS workspace in one of ``roles`` (its owner always)."""
    user = getattr(ctx, "user", None)
    if user is None:
        return False
    if getattr(user, "system_role", None) == SUPER_ADMIN_ROLE:
        return True
    return _is_member_in(db, ctx, roles)


def may_see_own_workspace_health(db, ctx: RequestContext) -> bool:
    """Pure decision: may this principal read their own workspace's health tiles?

    Split out from the dependency so it is unit-testable without FastAPI.
    """
    return _super_admin_or_member_in(db, ctx, WORKSPACE_ADMIN_ROLES)


def may_answer_workspace_approvals(db, ctx: RequestContext) -> bool:
    """Pure decision (PRD-266 D16): may this principal grant or deny the workspace's
    approvals (and take the other steps ``require_workspace_answerer`` gates)?

    Owner, admin or editor of ``ctx.workspace_id``, or the super-admin; a device by
    its bound person's role. Split out so the Needs-you counts read the same rule.
    """
    return _super_admin_or_member_in(db, ctx, WORKSPACE_ANSWERER_ROLES)


def may_answer_workspace_questions(db, ctx: RequestContext) -> bool:
    """Pure decision (PRD-292): may this principal answer the workspace's questions?

    Owner, admin, editor or member of ``ctx.workspace_id``, or the super-admin; a device or
    a signed-in person by their bound person's role. A viewer reads a question, never answers it.
    """
    return _super_admin_or_member_in(db, ctx, WORKSPACE_QUESTION_ANSWERER_ROLES)


def may_read_workspace_questions(db, ctx: RequestContext) -> bool:
    """Pure decision (PRD-292): may this principal read the workspace's questions? Anyone
    with a role in ``ctx.workspace_id`` (its owner always), or the super-admin."""
    return _super_admin_or_member_in(db, ctx, WORKSPACE_QUESTION_READER_ROLES)


def require_workspace_admin(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db=Depends(get_db),
) -> RequestContext:
    """403 unless the caller may read their own workspace's health tiles."""
    if may_see_own_workspace_health(db, ctx):
        return ctx
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Workspace admin only",
    )


def require_workspace_answerer(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db=Depends(get_db),
) -> RequestContext:
    """403 unless the caller may grant or deny this workspace's approvals (D16)."""
    if may_answer_workspace_approvals(db, ctx):
        return ctx
    raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=ANSWERER_ONLY)


def require_workspace_question_reader(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db=Depends(get_db),
) -> RequestContext:
    """403 unless the caller may read this workspace's questions (PRD-292: any workspace role).
    A route that also serves other grants checks ``may_answer_workspace_approvals`` for them."""
    if may_read_workspace_questions(db, ctx):
        return ctx
    raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=QUESTION_READER_ONLY)


def _answered_as_a_question(db, ctx: RequestContext, grant_id: int) -> bool:
    """Whether the grant ``grant_id`` names in the caller's workspace is answered by the question rule
    (``answered_as_a_question``); False when the workspace holds no such grant."""
    if ctx.workspace_id is None:
        return False
    row = (
        db.query(ApprovalGrant.kind, ApprovalGrant.subject_type, ApprovalGrant.details)
        .filter(ApprovalGrant.id == grant_id, ApprovalGrant.workspace_id == ctx.workspace_id)
        .first()
    )
    return row is not None and answered_as_a_question(row)


def is_system_admin_person(ctx: RequestContext) -> bool:
    """Pure decision (PRD-294 D19): a system admin (``caller_is_admin``) signed in as a person: a Clerk
    or session sign-in, a paired phone, or the local edition's operator. A key never is, whatever its role."""
    from core.auth.roles import caller_is_admin
    from services.themes.membership import PERSON_AUTH_TYPES, is_local_operator

    person = getattr(ctx, "auth_type", None) in PERSON_AUTH_TYPES or is_local_operator(ctx)
    user = getattr(ctx, "user", None)
    return bool(person and user is not None and caller_is_admin(user))


def _a_prompt_card(db, ctx: RequestContext, grant_id: int) -> bool:
    """Whether the grant is the Approvals card of a HARNESS change to a stored prompt (PRD-294 D19)."""
    from services.harness_prompt_change import is_prompt_card

    return is_prompt_card(db, ctx.workspace_id, grant_id)


def _a_dashboard_card(db, ctx: RequestContext, grant_id: int) -> bool:
    """Whether the grant is the card of a dashboard's save, change or delete (PRD-300 §5.9)."""
    from modules.tools.discovery.dashboard_standing import is_dashboard_card

    return is_dashboard_card(db, ctx.workspace_id, grant_id)


def refuse_a_workflows_card(db, ctx: RequestContext, grant_id: int) -> None:
    """PRD-320: 409 for the card of a workflow's step. ``from`` in the workflow says who answers it, and they do it on the
    run (``require_workflow_card_answerer``), never through a route that asks only for a workspace role."""
    from core.models.approval_grants import SUBJECT_WORKFLOW_STEP
    from core.services.approval_grants import ANSWER_ON_ITS_RUN

    if ctx.workspace_id is not None and db.query(ApprovalGrant.id).filter(
            ApprovalGrant.id == grant_id, ApprovalGrant.workspace_id == ctx.workspace_id,
            ApprovalGrant.subject_type == SUBJECT_WORKFLOW_STEP).first() is not None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=ANSWER_ON_ITS_RUN)


def require_workflow_card_answerer(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db=Depends(get_db),
) -> int:
    """The person (``users.id``) who answers a workflow's card; 403 for a request with no person behind it. Whether this card
    is theirs is asked under the run's lock (``services.workflow_engine.answers``)."""
    from core.auth.principal import resolve_user_pk
    from services.done_needs_an_artifact import a_persons_request

    person = resolve_user_pk(db, ctx) if a_persons_request(ctx) else None
    if person is None:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=A_PERSON_ANSWERS)
    return int(person)


def require_grant_answerer(
    grant_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db=Depends(get_db),
) -> RequestContext:
    """403 unless the caller may answer the grant ``grant_id`` names (grant, deny, answer).

    A HARNESS change to a stored prompt (PRD-294 D19: install-wide) is decided by a system admin
    signed in as a person, and by no one else: a workspace owner, admin or editor who is not one gets
    ``SYSTEM_ADMIN_ONLY``. The card of a dashboard's save, change or delete (PRD-300) is an owner's or
    admin's, as the act itself is. A plain question is answered by the question rule (PRD-292: owner, admin,
    editor or member). Any other grant, a question whose answer lets work run or changes the workspace
    (``core.models.approval_grants.answered_as_a_question``), and an id this workspace does not
    hold, by the approvals rule (PRD-266 D16), so the answer never says which ids exist to someone
    who may not decide them.
    """
    refuse_a_workflows_card(db, ctx, grant_id)
    if _a_prompt_card(db, ctx, grant_id):
        if is_system_admin_person(ctx):
            return ctx
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=SYSTEM_ADMIN_ONLY)
    if _a_dashboard_card(db, ctx, grant_id):
        if _super_admin_or_member_in(db, ctx, WORKSPACE_ADMIN_ROLES):
            return ctx
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=DASHBOARD_CARD_ADMIN_ONLY)
    if _answered_as_a_question(db, ctx, grant_id):
        if may_answer_workspace_questions(db, ctx):
            return ctx
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=QUESTION_ANSWERER_ONLY)
    return require_workspace_answerer(ctx=ctx, db=db)


def require_grant_revoker(
    grant_id: int,
    ctx: RequestContext = Depends(require_workspace_admin),
    db=Depends(get_db),
) -> RequestContext:
    """403 unless the caller may revoke the grant ``grant_id`` names: a workspace owner or admin
    (``require_workspace_admin``, PRD-185 S12) and, for a HARNESS change to a stored prompt (PRD-294
    D19), a system admin signed in as a person too, so no one else withdraws that card."""
    refuse_a_workflows_card(db, ctx, grant_id)
    if _a_prompt_card(db, ctx, grant_id) and not is_system_admin_person(ctx):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=SYSTEM_ADMIN_ONLY)
    return ctx
