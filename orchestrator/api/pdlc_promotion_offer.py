"""What the environments answer says about Promote: the build each environment would take, its approval, and what this person may do.

READ-ONLY prefill for the Promote form. The rules are the ones ``promote_pdlc_environment`` applies, called here, so what is offered
is what that route takes. It checks all of them again when a person presses the button."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timezone
from typing import Any, Dict, List, Optional
from uuid import UUID

from fastapi import HTTPException
from sqlalchemy.orm import Session

from api.pdlc_environments import (
    PromoteEnvironmentRequest,
    _askers_and_authors,
    _assert_grant_bound_and_unused,
    _assert_source_run_matches_app,
    _given_by_an_asker,
    _load_source_run,
    _requires_independent_prod_approval,
    _verify_scorecard_green,
)
from core.auth.a_person import only_a_person, the_person
from core.auth.dependencies import RequestContext
from core.auth.workspace_admin import may_answer_workspace_approvals
from core.auth.workspace_permission import workspace_permission_granted
from core.models.approval_grants import KIND_APPROVAL, SUBJECT_PDLC_PROMOTION, ApprovalGrant, GrantStatus
from core.models.pdlc_apps import PdlcApp
from core.models.pdlc_environments import PdlcAppEnvironment
from core.models.pdlc_releases import PdlcRelease
from core.models.workflow_definitions import WorkflowRun
from core.services.approval_grants import is_authorising, is_lapsed
from services.pdlc.build_to_approve import (
    Build,
    NotOffered,
    change_not_found,
    checks_not_passed,
    find_build,
    not_offered,
    nowhere_to_deploy,
    offered,
    other_commit,
    rollout_of,
)
from services.pdlc.change_build import commit_is_of_change
from services.pdlc.env_presets import needs_approval

APPROVAL_NONE = "none"
APPROVAL_PENDING = "pending"
APPROVAL_GRANTED = "granted"
APPROVAL_EXPIRED = "expired"
APPROVAL_USED = "used"
APPROVAL_BY_AN_ASKER = "given_by_an_asker"  # by who asked for it or worked on the change, where a second person is needed
APPROVAL_NOT_SHOWN = "not_shown"  # to someone who may not read this workspace's approvals
_TOLD_OF = (GrantStatus.GRANTED.value, GrantStatus.PENDING.value, GrantStatus.EXPIRED.value)


@dataclass(frozen=True)
class _Approval:
    state: str
    grant: Optional[ApprovalGrant] = None


def _way_out(approval: _Approval) -> Optional[str]:
    """How to get from the build an approval holds on to, to the newer one. None when no approval holds this build."""
    if approval.state == APPROVAL_PENDING:
        return (
            "To get the newer one, turn that request down in the Command Center, under Governance, Approvals, and then choose Check again."
        )
    if approval.state != APPROVAL_GRANTED or approval.grant is None:
        return None
    if approval.grant.expires_at is None:
        return "The newer one is offered once this approval is used."
    until = approval.grant.expires_at.astimezone(timezone.utc)
    return f"The newer one is offered once this approval is used or runs out, on {until.day} {until:%B %Y at %H:%M} UTC."


class _Offers:
    """One request's offers."""

    def __init__(self, db: Session, ctx: RequestContext, app: PdlcApp) -> None:
        self.db, self.ctx, self.app = db, ctx, app
        self.workspace_id: UUID = ctx.workspace_id
        self.person = the_person(db, ctx)
        self.two_people = _requires_independent_prod_approval(db, self.workspace_id)
        self.may_run = workspace_permission_granted(db, ctx, "playbooks:execute")
        self.may_manage = workspace_permission_granted(db, ctx, "workspace:manage")
        self.may_answer = may_answer_workspace_approvals(db, ctx)

    # --- the build

    def _checked_change(self, release: PdlcRelease) -> WorkflowRun:
        """The change of ``release``, as the gates of an environment that needs approval want it."""
        try:
            run = _load_source_run(self.db, self.workspace_id, release.source_run_id)
            if run is None:
                raise change_not_found()
            _assert_source_run_matches_app(self.db, self.app, run)
            if not commit_is_of_change(self.db, run, release.commit_sha):
                raise other_commit()
            _verify_scorecard_green(self.db, self.workspace_id, run, release.commit_sha)
        except HTTPException as exc:
            raise (checks_not_passed() if exc.status_code == 409 else change_not_found()) from None
        return run

    def _any_change(self, release: PdlcRelease) -> Optional[WorkflowRun]:
        """Where no approval is needed the route takes a build with no change. A change of another app is left out."""
        try:
            run = _load_source_run(self.db, self.workspace_id, release.source_run_id)
            if run is not None:
                _assert_source_run_matches_app(self.db, self.app, run)
        except HTTPException:
            return None
        return run

    def build_for(self, env: PdlcAppEnvironment, grants: List[ApprovalGrant]) -> Build:
        """The newest build, or where an approval waits or was given for an older one, that one."""
        if (why := nowhere_to_deploy(self.db, self.workspace_id, env)) is not None:
            raise why
        if not needs_approval(env):
            return find_build(self.db, self.workspace_id, self.app, change_for=self._any_change, released_only=False)
        alive = [grant for grant in grants if not is_lapsed(grant) and grant.status != GrantStatus.EXPIRED.value]
        return find_build(
            self.db, self.workspace_id, self.app, change_for=self._checked_change,
            pinned=(lambda build: _way_out(self.approval_of(env, build, grants))) if alive else None,
            approved=list(dict.fromkeys(str(grant.details.get("image_digest")) for grant in alive)),
        )

    # --- its approval

    def grants_for(self, env: PdlcAppEnvironment) -> List[ApprovalGrant]:
        """The approvals asked or given for this app and environment, the newest first. None to who may not read approvals."""
        if not self.may_answer or not needs_approval(env):
            return []
        details = ApprovalGrant.details
        return (
            self.db.query(ApprovalGrant)
            .filter(
                ApprovalGrant.workspace_id == self.workspace_id,
                ApprovalGrant.subject_type == SUBJECT_PDLC_PROMOTION,
                ApprovalGrant.subject_id == str(self.app.id),
                ApprovalGrant.kind == KIND_APPROVAL,
                ApprovalGrant.status.in_(_TOLD_OF),
                details["app_id"].astext == str(self.app.id),
                details["env_name"].astext == env.env_name,
                details["blueprint_id"].astext.is_(None),  # one for an automation counts only on that automation's card
            )
            .order_by(ApprovalGrant.id.desc())
            .all()
        )

    def _refused_by_the_route(self, grant: ApprovalGrant, env: PdlcAppEnvironment, build: Build) -> bool:
        body = PromoteEnvironmentRequest(
            image_digest=build.digest, commit_sha=build.commit_sha,
            source_run_id=build.run.id if build.run is not None else None, release_id=build.release.id,
        )
        try:
            _assert_grant_bound_and_unused(self.db, self.workspace_id, grant, self.app, env, body, build.digest, build.commit_sha)
        except HTTPException:
            return True
        return False

    def _stands(self, grant: ApprovalGrant, env: PdlcAppEnvironment, build: Build) -> str:
        if is_lapsed(grant) or grant.status == GrantStatus.EXPIRED.value:
            return APPROVAL_EXPIRED
        if grant.status == GrantStatus.PENDING.value:
            return APPROVAL_PENDING
        if not is_authorising(grant) or self._refused_by_the_route(grant, env, build):
            return APPROVAL_USED  # bound to this very build, so the route has only one thing left against it
        return APPROVAL_BY_AN_ASKER if self.two_people and _given_by_an_asker(grant, build.run) else APPROVAL_GRANTED

    def approval_of(self, env: PdlcAppEnvironment, build: Build, grants: List[ApprovalGrant]) -> _Approval:
        """One that can be used, else one that waits, else what became of the last one."""
        if not self.may_answer:
            return _Approval(APPROVAL_NOT_SHOWN)
        stands = [
            _Approval(self._stands(grant, env, build), grant) for grant in grants
            if grant.details.get("image_digest") == build.digest and grant.details.get("commit_sha") == build.commit_sha
        ]
        for state in (APPROVAL_GRANTED, APPROVAL_PENDING):
            if (found := next((each for each in stands if each.state == state), None)) is not None:
                return found
        return _Approval(stands[0].state) if stands else _Approval(APPROVAL_NONE)

    # --- this person

    def why_not_promote(self, env: PdlcAppEnvironment, build: Optional[Build], grant: Optional[ApprovalGrant]) -> Optional[str]:
        if self.person is None:
            return only_a_person()
        if not self.may_run:
            return "You may look here, but not promote. Ask an owner, admin or editor of this workspace."
        if not needs_approval(env):
            return None
        if not self.may_manage:
            return f"Only an owner or admin of this workspace can promote to {env.env_name}."
        run = build.run if build is not None else None
        if self.two_people and str(self.person) in _askers_and_authors(grant, run):
            return (
                f"This workspace wants a second person for {env.env_name}. You asked for this approval or worked on the change, so "
                "somebody else has to promote it."
            )
        return None

    def offer_for(self, env: PdlcAppEnvironment) -> Dict[str, Any]:
        grants = self.grants_for(env)
        build: Optional[Build] = None
        approval = _Approval(APPROVAL_NONE)
        try:
            build = self.build_for(env, grants)
            shown = offered(build, verb="Promote")
        except NotOffered as why:
            shown = not_offered(why)
        needed = needs_approval(env)
        if build is not None and needed:
            approval = self.approval_of(env, build, grants)
        why_not = self.why_not_promote(env, build, approval.grant)
        rollout, says = rollout_of(env, self.app, "Promoting")
        return {
            "build": shown, "rollout": rollout, "rollout_says": says,
            "approval": {
                "needed": needed, "state": approval.state, "needs_another_person": needed and self.two_people,
                "approval_grant_id": approval.grant.id if approval.grant is not None else None,
                "expires_at": approval.grant.expires_at.isoformat() if approval.grant is not None and approval.grant.expires_at else None,
            },
            "viewer": {
                "may_ask": needed and self.person is not None and self.may_run, "may_promote": why_not is None, "reason": why_not,
            },
        }


def promotion_offers(
    db: Session, ctx: RequestContext, app: PdlcApp, rows: List[PdlcAppEnvironment],
) -> Dict[UUID, Dict[str, Any]]:
    """By environment id: ``build`` (or why there is none), ``approval``, what promoting does, and what ``viewer`` may do."""
    offers = _Offers(db, ctx, app)
    return {env.id: offers.offer_for(env) for env in rows}


__all__ = ["promotion_offers"]
