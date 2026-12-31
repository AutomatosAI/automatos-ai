"""What the environments answer says about Promote: the build each environment would take, and whether its approval is there.

READ-ONLY prefill for the Promote form. The rules are the ones ``promote_pdlc_environment`` applies, called here, so what is offered
is what that route takes. It checks all of them again when a person presses the button."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from uuid import UUID

from fastapi import HTTPException
from sqlalchemy.orm import Session

from api.pdlc_environments import (
    PromoteEnvironmentRequest,
    _assert_grant_bound_and_unused,
    _assert_source_run_matches_app,
    _is_self_approval,
    _load_source_run,
    _requires_independent_prod_approval,
    _verify_scorecard_green,
)
from core.auth.a_person import the_person
from core.auth.dependencies import RequestContext
from core.auth.workspace_admin import may_answer_workspace_approvals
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
    head_commit_of,
    not_offered,
    nowhere_to_deploy,
    offered,
    other_commit,
)

APPROVAL_NONE = "none"
APPROVAL_PENDING = "pending"
APPROVAL_GRANTED = "granted"
APPROVAL_FOR_SOMEONE_ELSE = "granted_for_someone_else"  # granted, and this person may not use it: they asked, or made the change
APPROVAL_NOT_SHOWN = "not_shown"  # to someone who may not read this workspace's approvals
_NOBODY = 0  # no person has this id: asks whether the approval counts for anyone at all


def _needs_approval(env: PdlcAppEnvironment) -> bool:
    return bool(env.require_human_approval) or env.env_name == "prod"


class _Offers:
    """One request's offers. Every environment with the same rule takes the same build, so each is looked up once."""

    def __init__(self, db: Session, ctx: RequestContext, app: PdlcApp) -> None:
        self.db, self.ctx, self.app = db, ctx, app
        self.workspace_id: UUID = ctx.workspace_id
        self._found: Dict[bool, Build | NotOffered] = {}

    def _checked_change(self, release: PdlcRelease) -> WorkflowRun:
        """The change of ``release``, as the gates of an environment that needs approval want it."""
        try:
            run = _load_source_run(self.db, self.workspace_id, release.source_run_id)
            if run is None:
                raise change_not_found()
            _assert_source_run_matches_app(self.app, run)
            if head_commit_of(run) != release.commit_sha.lower():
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
                _assert_source_run_matches_app(self.app, run)
        except HTTPException:
            return None
        return run

    def build_for(self, env: PdlcAppEnvironment) -> Build:
        gated = _needs_approval(env)
        if gated not in self._found:
            rule = self._checked_change if gated else self._any_change
            try:
                self._found[gated] = find_build(self.db, self.workspace_id, self.app, change_for=rule)
            except NotOffered as why:
                self._found[gated] = why
        found = self._found[gated]
        if isinstance(found, NotOffered):
            raise found
        if (why := nowhere_to_deploy(self.db, self.workspace_id, env)) is not None:
            raise why
        return found

    def _approvals_of(self, env: PdlcAppEnvironment, build: Build) -> List[ApprovalGrant]:
        """The approvals asked or given for exactly this app, environment, digest and commit, still in time, the newest first."""
        details = ApprovalGrant.details
        rows = (
            self.db.query(ApprovalGrant)
            .filter(
                ApprovalGrant.workspace_id == self.workspace_id,
                ApprovalGrant.subject_type == SUBJECT_PDLC_PROMOTION,
                ApprovalGrant.subject_id == str(self.app.id),
                ApprovalGrant.kind == KIND_APPROVAL,
                ApprovalGrant.status.in_((GrantStatus.GRANTED.value, GrantStatus.PENDING.value)),
                details["app_id"].astext == str(self.app.id),
                details["blueprint_id"].astext.is_(None),  # one for an automation counts only on that automation's card
                details["env_name"].astext == env.env_name,
                details["image_digest"].astext == build.digest,
                details["commit_sha"].astext == build.commit_sha,
            )
            .order_by(ApprovalGrant.id.desc())
            .all()
        )
        return [row for row in rows if not is_lapsed(row)]

    def _usable(self, grant: ApprovalGrant, env: PdlcAppEnvironment, build: Build, *, independent: bool) -> bool:
        """Whether the promote route takes this approval from someone, once."""
        if not is_authorising(grant) or (independent and _is_self_approval(grant, _NOBODY, build.run)):
            return False
        body = PromoteEnvironmentRequest(
            image_digest=build.digest, commit_sha=build.commit_sha,
            source_run_id=build.run.id if build.run is not None else None, release_id=build.release.id,
        )
        try:
            _assert_grant_bound_and_unused(self.db, self.workspace_id, grant, self.app, env, body, build.digest, build.commit_sha)
        except HTTPException:
            return False
        return True

    def approval_for(self, env: PdlcAppEnvironment, build: Build) -> Dict[str, Any]:
        independent = _requires_independent_prod_approval(self.db, self.workspace_id)
        if not may_answer_workspace_approvals(self.db, self.ctx):
            return _approval(APPROVAL_NOT_SHOWN, None, independent)
        rows = self._approvals_of(env, build)
        granted = next((row for row in rows if self._usable(row, env, build, independent=independent)), None)
        if granted is not None:
            person = the_person(self.db, self.ctx)
            theirs = independent and person is not None and _is_self_approval(granted, person, build.run)
            return _approval(APPROVAL_FOR_SOMEONE_ELSE if theirs else APPROVAL_GRANTED, granted, independent)
        pending = next((row for row in rows if row.status == GrantStatus.PENDING.value), None)
        return _approval(APPROVAL_PENDING if pending is not None else APPROVAL_NONE, pending, independent)


def _approval(state: str, grant: Optional[ApprovalGrant], independent: bool) -> Dict[str, Any]:
    return {
        "needed": True, "state": state, "approval_grant_id": grant.id if grant is not None else None,
        "expires_at": grant.expires_at.isoformat() if grant is not None and grant.expires_at else None,
        "needs_another_person": independent,
    }


def promotion_offers(
    db: Session, ctx: RequestContext, app: PdlcApp, rows: List[PdlcAppEnvironment],
) -> Dict[UUID, Dict[str, Any]]:
    """By environment id: ``build`` (or why there is none), and ``approval`` (``needed`` false where it takes none)."""
    offers = _Offers(db, ctx, app)
    answer: Dict[UUID, Dict[str, Any]] = {}
    for env in rows:
        approval: Dict[str, Any] = {"needed": _needs_approval(env), "state": APPROVAL_NONE}
        try:
            build = offers.build_for(env)
        except NotOffered as why:
            answer[env.id] = {"build": not_offered(why), "approval": approval}
            continue
        answer[env.id] = {
            "build": offered(build), "approval": offers.approval_for(env, build) if approval["needed"] else approval,
        }
    return answer


__all__ = ["promotion_offers"]
