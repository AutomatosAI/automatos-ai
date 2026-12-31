"""Which build a person is asked to approve or promote, so that nobody has to type its codes.

READ-ONLY prefill (no ``flush``, ``commit`` or row lock). The approve and promote routes check everything again, on the digest and
the commit the person was shown. What is offered here goes through those routes' own rules, and is narrower in two places: a release
that failed or was rolled back is never suggested, and the build's commit has to be the head commit of its change."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional
from uuid import UUID

from sqlalchemy import func
from sqlalchemy.orm import Session

from core.models.pdlc_apps import PdlcApp
from core.models.pdlc_blueprints import (
    BLUEPRINT_STATUS_ACTIVE,
    BLUEPRINT_STATUS_AWAITING_PROD_APPROVAL,
    BLUEPRINT_STATUS_DRAFT,
    BLUEPRINT_STATUS_STAGED,
    PdlcAutomationBlueprint,
)
from core.models.pdlc_environments import BRIDGE_MODE_CLUSTER_AGENT, BRIDGE_MODE_GITOPS_PR, PdlcAppEnvironment
from core.models.pdlc_releases import RELEASE_STATUS_FAILED, RELEASE_STATUS_ROLLED_BACK, PdlcRelease
from core.models.workflow_definitions import WorkflowRun
from services.pdlc.blueprint_composer import BlueprintError
from services.pdlc.blueprint_lifecycle import (
    _load_and_verify_source_run,
    _load_env_row,
    _requires_independent_approval,
)
from services.pdlc.cluster_agent_service import ClusterAgentError, find_online_cluster_agent
from services.pdlc.gitops_bridge import (
    GitOpsBridgeError,
    validate_gitops_branch,
    validate_gitops_repo_slug,
    validate_immutable_image_ref,
    verify_provenance_for_promotion,
)
from services.pdlc.release_state import read_release_live_state
from services.pdlc.scorecard import _resolve_repo_pull_shas

# The newest signed builds of one app that are looked at. Each one costs a scorecard, on a page that people open often.
MAX_BUILDS_LOOKED_AT = 10
_WITHDRAWN = frozenset({RELEASE_STATUS_FAILED, RELEASE_STATUS_ROLLED_BACK})
_APPROVABLE = frozenset({BLUEPRINT_STATUS_STAGED, BLUEPRINT_STATUS_AWAITING_PROD_APPROVAL, BLUEPRINT_STATUS_ACTIVE})

# What approving an automation does to the app itself (``_create_prod_promotion``).
ROLLOUT_DEPLOYS_NOW = "deploys_now"
ROLLOUT_PULL_REQUEST = "pull_request"
ROLLOUT_RECORD_ONLY = "record_only"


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
        "The newest signed build is not of the final version of its change. Start a new signed release from the change under PDLC.",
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
    newer_skipped: Optional[str]


ChangeRule = Callable[[PdlcRelease], Optional[WorkflowRun]]


def offered(build: Build) -> Dict[str, Any]:
    """The build as the screens show it, with the exact values that are sent back when the person says yes."""
    return {
        "available": True, "reason_code": None, "reason": None,
        "image_digest": build.digest, "commit_sha": build.commit_sha,
        "source_run_id": str(build.run.id) if build.run is not None else None,
        "release_id": str(build.release.id),
        "built_at": build.release.created_at.isoformat() if build.release.created_at else None,
        "change_title": build.run.title if build.run is not None else None,
        "newer_build_skipped": build.newer_skipped,
    }


def not_offered(why: NotOffered) -> Dict[str, Any]:
    return {
        "available": False, "reason_code": why.code, "reason": why.reason,
        "image_digest": None, "commit_sha": None, "source_run_id": None, "release_id": None,
        "built_at": None, "change_title": None, "newer_build_skipped": None,
    }


def head_commit_of(run: WorkflowRun) -> Optional[str]:
    """The commit a change ended on, read as its scorecard reads it."""
    head = _resolve_repo_pull_shas(run)[3]
    return head.lower() if head else None


def _signed_releases(db: Session, workspace_id: UUID, app_id: UUID, commit_sha: Optional[str]) -> List[PdlcRelease]:
    query = db.query(PdlcRelease).filter(
        PdlcRelease.workspace_id == workspace_id,
        PdlcRelease.app_id == app_id,
        PdlcRelease.provenance_verified.is_(True),
    )
    if commit_sha is not None:
        query = query.filter(func.lower(PdlcRelease.commit_sha) == commit_sha.lower())
    return query.order_by(PdlcRelease.created_at.desc(), PdlcRelease.id.desc()).limit(MAX_BUILDS_LOOKED_AT).all()


def _signed_digest(db: Session, workspace_id: UUID, app: PdlcApp, release: PdlcRelease) -> str:
    """The digest as the write path pins it, once that path's provenance check says yes to this very release."""
    try:
        digest, _ref = validate_immutable_image_ref(app, release.image_digest)
    except GitOpsBridgeError:
        raise NotOffered(
            "no_image_location",
            "This app does not say where its builds are kept. Add its image repository in the app's settings, then come back.",
        ) from None
    try:
        verify_provenance_for_promotion(
            db, workspace_id, app, digest=digest, commit_sha=release.commit_sha, release_id=release.id,
        )
    except GitOpsBridgeError:
        raise no_signed_build() from None
    return digest


def find_build(
    db: Session, workspace_id: UUID, app: PdlcApp, *, change_for: ChangeRule, commit_sha: Optional[str] = None,
) -> Build:
    """The newest signed build of ``app`` that ``change_for`` accepts. Raises ``NotOffered`` with what stopped the newest one."""
    first_refusal: Optional[NotOffered] = None
    withdrawn: set[str] = set()  # an image that was rolled back is not offered again through an older release of it
    for release in _signed_releases(db, workspace_id, app.id, commit_sha):
        try:
            if release.image_digest in withdrawn or read_release_live_state(db, release)[2] in _WITHDRAWN:
                withdrawn.add(release.image_digest)
                raise NotOffered(
                    "build_withdrawn",
                    "The signed build of this change failed to release or was rolled back. Start a new signed release first.",
                )
            digest = _signed_digest(db, workspace_id, app, release)
            run = change_for(release)
        except NotOffered as why:
            first_refusal = first_refusal or why
            continue
        return Build(release, digest, release.commit_sha.lower(), run, first_refusal.reason if first_refusal else None)
    raise first_refusal or no_signed_build()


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
    """The change, if ``approve_prod_blueprint`` accepts it and nothing in it names another app."""
    if run_id is None:
        raise change_not_found()
    try:
        run = _load_and_verify_source_run(db, workspace_id, app, run_id)
    except BlueprintError as exc:
        raise (checks_not_passed() if exc.status_code == 409 else change_not_found()) from None
    named = str((run.facts or {}).get("app") or "").strip()
    if _is_uuid(named) and named != str(app.id):  # two apps can share one repository
        raise change_not_found()
    return run


def _is_uuid(raw: str) -> bool:
    try:
        UUID(raw)
    except ValueError:
        return False
    return True


def _blueprint_not_ready(
    db: Session, workspace_id: UUID, bp: PdlcAutomationBlueprint, prod_env: Optional[PdlcAppEnvironment],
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
    return None if _rollout(prod_env) == ROLLOUT_RECORD_ONLY else nowhere_to_deploy(db, workspace_id, prod_env)


def _rollout(prod_env: Optional[PdlcAppEnvironment]) -> str:
    if prod_env is None:
        return ROLLOUT_RECORD_ONLY
    if prod_env.deploy_bridge_mode == BRIDGE_MODE_CLUSTER_AGENT:
        return ROLLOUT_DEPLOYS_NOW
    settings = prod_env.bridge_config if isinstance(prod_env.bridge_config, Mapping) else {}
    has_repository = bool(str(settings.get("gitops_repository") or "").strip())
    return ROLLOUT_PULL_REQUEST if prod_env.deploy_bridge_mode == BRIDGE_MODE_GITOPS_PR and has_repository else ROLLOUT_RECORD_ONLY


def _find_for_blueprint(
    db: Session, workspace_id: UUID, app: PdlcApp, bp: PdlcAutomationBlueprint, prod_env: Optional[PdlcAppEnvironment],
) -> Build:
    if (why := _blueprint_not_ready(db, workspace_id, bp, prod_env)) is not None:
        raise why
    if bp.source_run_id is not None:  # the change the automation was made for: only a build of its head commit will do
        run = _change_of_blueprint(db, workspace_id, app, bp.source_run_id)
        if (head := head_commit_of(run)) is None:
            raise checks_not_passed()
        return find_build(db, workspace_id, app, change_for=lambda _release: run, commit_sha=head)

    def change_for(release: PdlcRelease) -> WorkflowRun:
        found = _change_of_blueprint(db, workspace_id, app, release.source_run_id)
        if head_commit_of(found) != release.commit_sha.lower():
            raise other_commit()
        return found

    return find_build(db, workspace_id, app, change_for=change_for)


def approval_card_fields(
    db: Session, workspace_id: UUID, app: PdlcApp, bp: PdlcAutomationBlueprint,
) -> Dict[str, Any]:
    """What an automation's approval card says about the build, and about what saying yes does to the app."""
    prod_env = _load_env_row(db, workspace_id, app.id, "prod")
    run: Optional[WorkflowRun] = None
    try:
        found = _find_for_blueprint(db, workspace_id, app, bp, prod_env)
        build, run = offered(found), found.run
    except NotOffered as why:
        build = not_offered(why)
    return {
        "build": build,
        "app_rollout": _rollout(prod_env),
        "needs_another_person": _requires_independent_approval(db, workspace_id, run),
    }


__all__ = [
    "Build", "NotOffered", "approval_card_fields", "change_not_found", "checks_not_passed", "find_build",
    "head_commit_of", "no_signed_build", "not_offered", "nowhere_to_deploy", "offered", "other_commit",
]
