"""Which build a person is asked to approve or promote, so that nobody has to type its codes.

READ-ONLY prefill (no ``flush``, ``commit`` or row lock). The approve and promote routes check everything again, on the digest and
the commit the person was shown. What is offered here goes through those routes' own rules: ``change_build`` for whether a build
belongs to a change, and ``release_standing`` (through the provenance check) for whether it may still be used."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple
from uuid import UUID

from sqlalchemy import func
from sqlalchemy.orm import Session

from core.models.approval_grants import ApprovalGrant
from core.models.pdlc_apps import PdlcApp
from core.models.pdlc_blueprints import (
    BLUEPRINT_STATUS_AWAITING_PROD_APPROVAL,
    BLUEPRINT_STATUS_DRAFT,
    BLUEPRINT_STATUS_STAGED,
    PdlcAutomationBlueprint,
)
from core.models.pdlc_environments import (
    BRIDGE_MODE_CLUSTER_AGENT,
    BRIDGE_MODE_GITOPS_PR,
    PdlcAppEnvironment,
    PdlcEnvironmentPromotion,
)
from core.models.pdlc_releases import PdlcRelease
from core.models.workflow_definitions import WorkflowRun
from services.native_github import github_app_credential
from services.pdlc.blueprint_composer import BlueprintError
from services.pdlc.blueprint_lifecycle import (
    _assert_separation_of_duties,
    _load_and_verify_source_run,
    _load_env_row,
    _requires_independent_approval,
)
from services.pdlc.change_build import commit_is_of_change
from services.pdlc.cluster_agent_service import ClusterAgentError, find_online_cluster_agent
from services.pdlc.gitops_bridge import (
    NO_GITHUB_APP,
    BuildNotUsableError,
    GitOpsBridgeError,
    validate_gitops_branch,
    validate_gitops_repo_slug,
    validate_immutable_image_ref,
    verify_provenance_for_promotion,
)
from services.pdlc.release_build import commits_of_change
from services.pdlc.release_standing import HELD, NOT_MADE, NOT_RELEASED_YET, RELEASING, UNSIGNED, WITHDRAWN
from services.pdlc.scorecard import build_verification_scorecard

# The newest signed builds of one app that are looked at. Each one costs a scorecard, on a page that people open often.
MAX_BUILDS_LOOKED_AT = 10
_APPROVABLE = frozenset({BLUEPRINT_STATUS_STAGED, BLUEPRINT_STATUS_AWAITING_PROD_APPROVAL})

# What a yes does to the app itself (``_create_prod_promotion``, ``_prepare_bridge_for_promotion``).
ROLLOUT_DEPLOYS_NOW = "deploys_now"
ROLLOUT_PULL_REQUEST = "pull_request"
ROLLOUT_NEEDS_REPOSITORY = "needs_repository"
ROLLOUT_NOT_BY_AUTOMATOS = "not_by_automatos"

_NEWER: Dict[str, str] = {
    WITHDRAWN: "A newer build failed or was rolled back.",
    NOT_MADE: "A newer build was not released.",
    UNSIGNED: "A newer build is waiting to be signed.",
    RELEASING: "A newer build is still being released.",
    HELD: "The release of a newer build is held until somebody looks at it.",
}
_NEWER_WITHOUT_APPROVAL = "There is a newer build, but an approval was asked or given for this one."
_NEWER_NOT_USABLE = "A newer build cannot be used yet."


class NotOffered(Exception):
    """There is nothing to approve yet. ``reason`` is shown to the person as it is, with the next step in it."""

    def __init__(self, code: str, reason: str) -> None:
        super().__init__(reason)
        self.code, self.reason = code, reason


def no_signed_build() -> NotOffered:
    return NotOffered(
        "no_signed_build",
        "There is no signed build of this change yet. Start a signed release first: open the change under PDLC and choose Start signed release.",
    )


def other_commit() -> NotOffered:
    return NotOffered(
        "other_commit",
        "The newest signed build is not of the final or merged version of its change. Start a new signed release from the change under "
        "PDLC.",
    )


def checks_not_passed() -> NotOffered:
    return NotOffered(
        "checks_not_passed",
        "The change has not passed all its checks yet. Open the change under PDLC to see what is missing.",
    )


def change_not_found() -> NotOffered:
    return NotOffered(
        "change_not_found",
        "Automatos cannot find the change this build came from in this app. Start a signed release from the change under PDLC.",
    )


@dataclass(frozen=True)
class Build:
    """One signed build that the write path accepts, with the change it came from (None where no change is needed)."""

    release: PdlcRelease
    digest: str
    commit_sha: str
    run: Optional[WorkflowRun]
    newer: Optional[str] = None  # why a newer build is not this one, as a sentence
    way_out: Optional[str] = None  # how to get to the newer one, where the person can do something about it
    not_released: Optional[str] = None  # said where a build is tried before it is released


ChangeRule = Callable[[PdlcRelease], Optional[WorkflowRun]]


def offered(build: Build, *, verb: str = "Approve") -> Dict[str, Any]:
    """The build as the screens show it, with the exact values that are sent back when the person says yes."""
    return {
        "available": True, "reason_code": None, "reason": None,
        "image_digest": build.digest, "commit_sha": build.commit_sha,
        "source_run_id": str(build.run.id) if build.run is not None else None,
        "release_id": str(build.release.id),
        "built_at": build.release.created_at.isoformat() if build.release.created_at else None,
        "change_title": build.run.title if build.run is not None else None,
        "newer_build_note": _newer_note(build, verb), "not_released_note": build.not_released,
    }


def _newer_note(build: Build, verb: str) -> Optional[str]:
    if build.newer is None:
        return None
    note = f"{build.newer} This one is older. {verb} it only if you want that version."
    return f"{note} {build.way_out}" if build.way_out else note


def not_offered(why: NotOffered) -> Dict[str, Any]:
    return {
        "available": False, "reason_code": why.code, "reason": why.reason,
        "image_digest": None, "commit_sha": None, "source_run_id": None, "release_id": None,
        "built_at": None, "change_title": None, "newer_build_note": None, "not_released_note": None,
    }


def _signed_releases(
    db: Session, workspace_id: UUID, app_id: UUID, commits: Optional[Sequence[str]], digest: Optional[str] = None,
) -> List[PdlcRelease]:
    query = db.query(PdlcRelease).filter(
        PdlcRelease.workspace_id == workspace_id,
        PdlcRelease.app_id == app_id,
        PdlcRelease.provenance_verified.is_(True),
    )
    if commits is not None:
        query = query.filter(func.lower(PdlcRelease.commit_sha).in_(commits))
    if digest is not None:
        query = query.filter(PdlcRelease.image_digest == digest)
    return query.order_by(PdlcRelease.created_at.desc(), PdlcRelease.id.desc()).limit(MAX_BUILDS_LOOKED_AT).all()


def _checked_build(db: Session, workspace_id: UUID, app: PdlcApp, release: PdlcRelease, released_only: bool) -> Build:
    """The build with the digest as the write path pins it, once that path's provenance check says yes to this very release."""
    try:
        digest, _ref = validate_immutable_image_ref(app, release.image_digest)
    except GitOpsBridgeError:
        raise NotOffered(
            "no_image_location",
            "This app does not say where its builds are kept. Add its image repository in the app's settings, then come back.",
        ) from None
    try:
        verified = verify_provenance_for_promotion(
            db, workspace_id, app, digest=digest, commit_sha=release.commit_sha, release_id=release.id, released_only=released_only,
        )
    except BuildNotUsableError as why:
        raise NotOffered(why.code, str(why)) from None
    except GitOpsBridgeError:
        raise no_signed_build() from None
    return Build(release, digest, release.commit_sha.lower(), None, not_released=NOT_RELEASED_YET.get(verified.get("standing", "")))


def _releases_to_try(
    db: Session, workspace_id: UUID, app_id: UUID, commits: Optional[Sequence[str]], approved: Sequence[str],
) -> Iterator[PdlcRelease]:
    """The newest ones, and after them those of the ``approved`` images, however many newer releases there are."""
    newest = _signed_releases(db, workspace_id, app_id, commits)
    yield from newest
    if len(newest) < MAX_BUILDS_LOOKED_AT:
        return
    seen = {release.id for release in newest}
    for digest in approved[:MAX_BUILDS_LOOKED_AT]:  # each by itself, so that many releases of one do not hide the other
        yield from (release for release in _signed_releases(db, workspace_id, app_id, commits, digest) if release.id not in seen)


def _each_build(
    db: Session, workspace_id: UUID, app: PdlcApp, change_for: ChangeRule, commits: Optional[Sequence[str]],
    released_only: bool, approved: Sequence[str],
) -> Iterator[Tuple[Optional[Build], Optional[NotOffered]]]:
    for release in _releases_to_try(db, workspace_id, app.id, commits, approved):
        try:
            build = _checked_build(db, workspace_id, app, release, released_only)
            yield replace(build, run=change_for(release)), None
        except NotOffered as why:
            yield None, why


def find_build(
    db: Session, workspace_id: UUID, app: PdlcApp, *, change_for: ChangeRule, commits: Optional[Sequence[str]] = None,
    pinned: Optional[Callable[[Build], Optional[str]]] = None, released_only: bool = True, approved: Sequence[str] = (),
) -> Build:
    """The newest signed build of ``app`` that ``change_for`` accepts, or the newest of those that are ``pinned`` by an approval.
    ``pinned`` answers with how to get to the newer build, or None for one that nothing holds. ``approved`` are the digests that an
    approval names: those are looked at too when newer releases fill the page.

    Raises ``NotOffered`` with what stopped the newest one."""
    refusal: Optional[NotOffered] = None
    newest: Optional[Build] = None
    for build, why in _each_build(db, workspace_id, app, change_for, commits, released_only, approved):
        if build is None:
            refusal = refusal or (why if newest is None else None)
            continue
        way_out = pinned(build) if pinned is not None else None
        if newest is not None and way_out is not None:
            return replace(build, newer=_NEWER_WITHOUT_APPROVAL, way_out=way_out)
        if newest is None:
            newest = replace(build, newer=_NEWER.get(refusal.code, _NEWER_NOT_USABLE)) if refusal is not None else build
            if pinned is None or way_out is not None:
                return newest
    if newest is None:
        raise refusal or no_signed_build()
    return newest


def rollout_of(env: PdlcAppEnvironment, app: PdlcApp, doing: str = "Approving") -> Tuple[str, str]:
    """What a promotion to ``env`` does to the app: a code, and the sentence that the card (``Approving``) and Promote both show."""
    settings = env.bridge_config if isinstance(env.bridge_config, Mapping) else {}
    if env.deploy_bridge_mode == BRIDGE_MODE_CLUSTER_AGENT:
        return ROLLOUT_DEPLOYS_NOW, f"{doing} puts this build of {app.name} into {env.env_name} right away, on the connected cluster."
    if env.deploy_bridge_mode != BRIDGE_MODE_GITOPS_PR:
        return ROLLOUT_NOT_BY_AUTOMATOS, (
            f"Automatos does not put {app.name} into {env.env_name} itself: it only records the promotion. Your own deployment has to "
            "bring this build there."
        )
    if str(settings.get("gitops_repository") or "").strip():
        return ROLLOUT_PULL_REQUEST, (
            f"{doing} opens a pull request that puts this build of {app.name} into {env.env_name}. The app changes there when somebody "
            "merges it."
        )
    return ROLLOUT_NEEDS_REPOSITORY, (
        f"{doing} does not change {app.name} itself in {env.env_name}. To release it there, an engineer has to add the repository that "
        "holds its deployment settings to the environment."
    )


def nowhere_to_deploy(db: Session, workspace_id: UUID, env: PdlcAppEnvironment) -> Optional[NotOffered]:
    """Why a promotion to ``env`` would be refused whatever the build is, or None."""
    settings = env.bridge_config if isinstance(env.bridge_config, Mapping) else {}
    try:
        if env.deploy_bridge_mode == BRIDGE_MODE_CLUSTER_AGENT:
            find_online_cluster_agent(
                db, workspace_id, cluster_slug=settings.get("cluster_slug"), target_namespace=env.namespace,
            )
        elif env.deploy_bridge_mode == BRIDGE_MODE_GITOPS_PR:
            validate_gitops_repo_slug(str(settings.get("gitops_repository") or ""))
            validate_gitops_branch(str(settings.get("gitops_branch") or "main"))
            if github_app_credential(db, workspace_id) is None:
                return NotOffered("github_not_connected", NO_GITHUB_APP)
    except ClusterAgentError:
        return NotOffered(
            "cluster_not_connected",
            f"The cluster that runs {env.env_name} is not connected, or may not run this app. Check it under Deploy Targets, then try again.",
        )
    except GitOpsBridgeError:
        return NotOffered(
            "no_deploy_repository",
            f"Automatos does not know which repository holds the deployment settings of {env.env_name}. Ask an engineer to add it to "
            "this environment.",
        )
    return None


# --- the approval card of an automation -------------------------------------------------------------------------------------------


def _change_of_blueprint(db: Session, workspace_id: UUID, app: PdlcApp, run_id: Optional[UUID]) -> WorkflowRun:
    """The change, if ``approve_prod_blueprint`` accepts it."""
    if run_id is None:
        raise change_not_found()
    try:
        return _load_and_verify_source_run(db, workspace_id, app, run_id)
    except BlueprintError as exc:
        raise (checks_not_passed() if exc.status_code == 409 else change_not_found()) from None


def _blueprint_not_ready(
    db: Session, workspace_id: UUID, app: PdlcApp, bp: PdlcAutomationBlueprint, prod_env: Optional[PdlcAppEnvironment],
) -> Optional[NotOffered]:
    if bp.status == BLUEPRINT_STATUS_DRAFT:
        return NotOffered(
            "not_staged",
            "This automation has to run in staging first. Open the app under PDLC, choose Review Staging, and then come back.",
        )
    if bp.status not in _APPROVABLE:
        return NotOffered("not_in_use", "This automation was replaced or did not work, so it cannot be approved. Make a new one.")
    if prod_env is None:
        return NotOffered(
            "no_production", "This app has no production environment yet. Add one under the app's Environments, then come back.",
        )
    deploys = rollout_of(prod_env, app)[0] in (ROLLOUT_DEPLOYS_NOW, ROLLOUT_PULL_REQUEST)
    return nowhere_to_deploy(db, workspace_id, prod_env) if deploys else None


def _find_for_blueprint(
    db: Session, workspace_id: UUID, app: PdlcApp, bp: PdlcAutomationBlueprint, prod_env: Optional[PdlcAppEnvironment],
) -> Build:
    if (why := _blueprint_not_ready(db, workspace_id, app, bp, prod_env)) is not None:
        raise why
    if bp.source_run_id is not None:  # the change the automation was made for: only a build of that one will do
        run = _change_of_blueprint(db, workspace_id, app, bp.source_run_id)
        return find_build(db, workspace_id, app, change_for=lambda _release: run, commits=commits_of_change(db, run))

    def change_for(release: PdlcRelease) -> WorkflowRun:
        found = _change_of_blueprint(db, workspace_id, app, release.source_run_id)
        if not commit_is_of_change(db, found, release.commit_sha):
            raise other_commit()
        return found

    return find_build(db, workspace_id, app, change_for=change_for)


def _change_on_card(db: Session, workspace_id: UUID, bp: PdlcAutomationBlueprint, found: Optional[Build]) -> Optional[WorkflowRun]:
    if found is not None:
        return found.run
    return (
        db.query(WorkflowRun).filter(WorkflowRun.id == bp.source_run_id, WorkflowRun.workspace_id == workspace_id).first()
        if bp.source_run_id is not None else None
    )


def approval_card_fields(
    db: Session, workspace_id: UUID, app: PdlcApp, bp: PdlcAutomationBlueprint,
) -> Dict[str, Any]:
    """What the card of an automation that is not on yet says about the build, and about what saying yes does to the app."""
    prod_env = _load_env_row(db, workspace_id, app.id, "prod")
    found: Optional[Build] = None
    try:
        found = _find_for_blueprint(db, workspace_id, app, bp, prod_env)
        build = offered(found)
    except NotOffered as why:
        build = not_offered(why)
    run = _change_on_card(db, workspace_id, bp, found)
    rollout, says = rollout_of(prod_env, app) if prod_env is not None else (None, None)
    return {
        "build": build, "approved_build": None, "pull_request": None, "image_digest": build["image_digest"],
        "app_rollout": rollout, "app_rollout_says": says,
        "needs_another_person": _requires_independent_approval(db, workspace_id, run),
        "scorecard_verified": run is not None and bool(build_verification_scorecard(db, workspace_id, run).get("is_verified_good")),
    }


def approved_card_fields(db: Session, workspace_id: UUID, bp: PdlcAutomationBlueprint) -> Dict[str, Any]:
    """The same for an automation that is on: the build its approval was for, and nothing left to say yes to."""
    grant = (
        db.query(ApprovalGrant)
        .filter(ApprovalGrant.id == bp.prod_approval_grant_id, ApprovalGrant.workspace_id == workspace_id)
        .first()
        if bp.prod_approval_grant_id is not None else None
    )
    last = (
        db.query(PdlcEnvironmentPromotion)
        .filter(PdlcEnvironmentPromotion.blueprint_id == bp.id, PdlcEnvironmentPromotion.workspace_id == workspace_id)
        .order_by(PdlcEnvironmentPromotion.created_at.desc())
        .first()
    )
    details = grant.details if grant is not None and isinstance(grant.details, Mapping) else {}
    digest, commit = details.get("image_digest"), details.get("commit_sha")
    run = _change_on_card(db, workspace_id, bp, None)
    return {
        "build": None, "approved_build": {"image_digest": digest, "commit_sha": commit} if digest and commit else None,
        "pull_request": last.gitops_pr_url if last is not None and last.image_digest == digest else None,
        "image_digest": digest, "app_rollout": None, "app_rollout_says": None, "needs_another_person": False,
        "scorecard_verified": run is not None and bool(build_verification_scorecard(db, workspace_id, run).get("is_verified_good")),
    }


def why_not_approve(
    db: Session, workspace_id: UUID, actor_id: int, bp: PdlcAutomationBlueprint, run_id: Optional[UUID],
) -> Optional[str]:
    """Why the approve route would refuse this person because of what they did before, in its own words. None when it would not."""
    run = (
        db.query(WorkflowRun).filter(WorkflowRun.id == run_id, WorkflowRun.workspace_id == workspace_id).first()
        if run_id is not None else None
    )
    if run is None:
        return None
    try:
        _assert_separation_of_duties(db, workspace_id, actor_id, bp, run, None)
    except BlueprintError as why:
        return str(why)
    return None


__all__ = [
    "Build", "NotOffered", "approval_card_fields", "approved_card_fields", "change_not_found", "checks_not_passed", "find_build",
    "no_signed_build", "not_offered", "nowhere_to_deploy", "offered", "other_commit", "rollout_of", "why_not_approve",
]
