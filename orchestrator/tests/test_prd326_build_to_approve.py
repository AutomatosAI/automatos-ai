"""PRD-326 (US-104, US-202): the build that the approval card and Promote offer, so that nobody types its codes.

The scorecard, the provenance and the approvals here are real rows that the real gates read. The rule under test: what is offered is
what the approve and the promote routes accept, and never a build they would refuse, of another app, workspace or commit."""

from __future__ import annotations

import asyncio
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import event

from api import pdlc_environments
from consumers.chatbot.turn_parts import turn_parts
from core import editions
from core.auth.dependencies import RequestContext, UserContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.approval_grants import SUBJECT_CHANGE_PROPOSAL, SUBJECT_PDLC_PROMOTION, ApprovalGrant
from core.models.change_proposals import ChangeProposal
from core.models.core import BoardTask
from core.models.pdlc_approvals import PdlcApprovalSetting
from core.models.pdlc_apps import PdlcApp
from core.models.pdlc_environments import PdlcAppEnvironment, PdlcEnvironmentPromotion
from core.models.pdlc_releases import PdlcRelease
from core.models.workflow_definitions import WorkflowDefinition, WorkflowRun, WorkflowVersion
from core.models.workspaces import Workspace
from core.services.approval_grants import create_grant, grant_grant
from core.workspaces.audit import AuditService
from modules.tools.discovery.handlers_pdlc_concierge import PDLC_CONCIERGE_HANDLERS
from modules.tools.execution.blueprint_approval_card import sanitize_blueprint_approval
from services.pdlc.gitops_bridge import GitOpsBridgeError
from services.pdlc.pr_review_bot import ReviewBotConfig, ReviewVerdict
from services.pdlc.release_standing import NOT_RELEASED_YET
from services.pdlc.review_attestation import build_review_attestation
from services.pdlc.test_integrity import VERDICT_ALLOW
from services.pdlc.timeline import build_change_timeline
from tests.test_prd325_w2_scorecard_and_integrity import _patch_editions, _sample_spec_markdown
from tests.test_prd326_w2a_blueprints import (  # noqa: F401 -- the guard is a fixture
    _compose_and_stage,
    _deliverables_table_guard,
    _make_client,
    _seed_app_and_envs,
    _seed_gmail_connection,
    _seed_locked_spec,
)

pytest_plugins = ("tests.helpers_prd320",)

HEAD, OTHER_COMMIT, MERGED = "b" * 40, "c" * 40, "d" * 40
DIGEST, NEWER_DIGEST = "sha256:" + "1" * 64, "sha256:" + "2" * 64
BLUEPRINTS = "/api/v1/pdlc/blueprints"
TICKET_TO_MERGE = (Path(__file__).parents[1] / "services/pdlc/take-ticket-to-merge.yaml").read_text()
AGENT_SAYS_IT_MERGED = """name: take-ticket-to-merge
title: Take ticket
steps:
  - {id: merge, title: Merge it, agent: Reviewer, does: Say that it is merged., gives: {merged_as: text}}
"""


@pytest.fixture(autouse=True)
def _signing_key(monkeypatch):
    _patch_editions(monkeypatch)


@pytest.fixture(autouse=True)
def _one_person_may_do_it_all(world, _signing_key, monkeypatch):
    """The workspace starts with the flexible policy. A test that wants two people calls ``_two_people``."""
    now = editions.current()
    monkeypatch.setattr(editions, "current", lambda: replace(now, independent_approval_lock=editions.LOCK_OFF))
    _policy(world, "flexible")
    monkeypatch.setattr("services.pdlc.build_to_approve.github_app_credential", lambda _db, _workspace_id: object())


def _policy(world, policy: str) -> None:
    with world.sessions() as db:
        row = db.query(PdlcApprovalSetting).filter(PdlcApprovalSetting.workspace_id == world.id).first()
        if row is None:
            db.add(PdlcApprovalSetting(workspace_id=world.id, policy=policy))
        else:
            row.policy = policy
        db.commit()


def _change(world, app: PdlcApp, *, head: str = HEAD, checks: str = "passed", started_by: str = "editor", app_fact: Optional[str] = None,
            merged_as: str = "", workflow: str = TICKET_TO_MERGE) -> uuid.UUID:
    """A finished change whose scorecard is really green: a passed check, a verified criterion and a signed review of its head."""
    now = datetime.now(timezone.utc)
    with world.sessions() as db:
        definition = db.query(WorkflowDefinition).filter_by(workspace_id=world.id, name="take-ticket-to-merge").first()
        if definition is None:
            definition = WorkflowDefinition(workspace_id=world.id, name="take-ticket-to-merge", title="Take ticket", latest_version=1)
            db.add(definition)
            db.flush()
            db.add(WorkflowVersion(definition_id=definition.id, version=1, source=workflow, digest="f" * 64))
        done = {
            "load-spec": {"has_spec": True, "spec_markdown": _sample_spec_markdown()},
            "final-head": {"commit": head},
            "final-check": {"outcome": checks, "passed": checks == "passed"},
            "verify-r1": {"commit": head, "ac_results": [{"ac_id": "AC-01", "status": "passed"}]},
            "risk": {"tier": "routine", "is_sensitive": False},
            **({"merge": {"merged_as": merged_as}} if merged_as else {}),
        }
        run = WorkflowRun(
            workspace_id=world.id, definition_id=definition.id, version=1, title="Email on arrival", about="docs", state="finished",
            started_by=world.people[started_by], started_at=now - timedelta(minutes=5), ended_at=now,
            facts={"repo": app.repository, "pull": 42, "base": "main", "base_sha": "a" * 40, "app": str(app.id) if app_fact is None else app_fact},
            because={"source": "pdlc_ticket_to_merge", "authors": []}, agents={},
            record={
                "steps": {name: {"state": "done", "answer": answer, "completed_at": now.isoformat()} for name, answer in done.items()},
                "test_integrity": {
                    "verdict": VERDICT_ALLOW, "passed": True, "escalates_to_sensitive": False, "base_check_cmd": "pytest -q",
                    "base_config_sha256": "0" * 64, "pr_attempted_harness_override": False, "finding_codes": [], "findings": [],
                    "elapsed_ms": 1.0,
                },
            },
        )
        db.add(run)
        db.flush()
        attestation = build_review_attestation(
            forge="github", repo=app.repository, pull=42, commit=head, branch="main", run_id=str(uuid.uuid4()), diff_text="+doc",
            config=ReviewBotConfig(), findings=(), inline_count=0, demoted_count=0, telemetry=None,
            verdict=ReviewVerdict(event="COMMENT", conclusion="success", blocking_count=0, total_count=0, summary="review"),
        )
        AuditService(db).add(
            world.id, None, "pdlc.pr_review.attested", resource_type="pr_review",
            resource_id=f"github:{app.repository}#42@{head[:12]}", resource_name=f"{app.repository}#42",
            details=attestation, actor_type="system",
        )
        db.commit()
        return run.id


def _release(world, app: PdlcApp, run_id: Optional[uuid.UUID], *, minutes_ago: int = 10, **more: Any) -> uuid.UUID:
    values: Dict[str, Any] = {
        "workspace_id": world.id, "commit_sha": HEAD, "image_digest": DIGEST, "provenance_verified": True, "status": "released", **more,
    }
    with world.sessions() as db:
        row = PdlcRelease(
            app_id=app.id, source_run_id=run_id, created_at=datetime.now(timezone.utc) - timedelta(minutes=minutes_ago), **values,
        )
        db.add(row)
        db.commit()
        return row.id


def _proposed(world, state: str, *, collected: bool = False, card: str = "pending", runs_out: int = 60) -> uuid.UUID:
    """The change a release, or its rollback, was asked for with, as it stands now. Its approval card runs out in ``runs_out`` minutes."""
    with world.sessions() as db:
        task = BoardTask(workspace_id=world.id, title="Release ticket", status="inbox")
        db.add(task)
        db.flush()
        row = ChangeProposal(
            workspace_id=world.id, task_id=task.id, executor_id="prod-k8s", state=state, asked={"template": "t", "resource": "r"},
            history=[], signatures=[], collected_at=datetime.now(timezone.utc) if collected else None,
        )
        db.add(row)
        db.flush()
        ends = datetime.now(timezone.utc) + timedelta(minutes=runs_out)
        grant = create_grant(db, world.id, subject_type=SUBJECT_CHANGE_PROPOSAL, subject_id=str(row.id))
        grant.status, grant.expires_at = card, ends
        db.flush()
        row.approval_grant_id, row.approval_ends_at = grant.id, int(ends.timestamp()) if state == "signed" else None
        db.commit()
        return row.id


def _set_bridge(world, app: PdlcApp, env_name: str, mode: str, **settings: str) -> None:
    with world.sessions() as db:
        env = db.query(PdlcAppEnvironment).filter_by(workspace_id=world.id, app_id=app.id, env_name=env_name).one()
        env.deploy_bridge_mode = mode
        env.bridge_config = {**(env.bridge_config or {}), **settings}
        db.commit()


# --- the approval card of an automation -------------------------------------------------------------------------------------------


@pytest.fixture
def app(world) -> PdlcApp:
    made = _seed_app_and_envs(world)
    for env_name in ("dev", "stg", "prod"):
        _set_bridge(world, made, env_name, "custom_executor")
    return made


@pytest.fixture
def staged(world, app):
    """An automation that ran in staging, for a green change. The test says which builds there are."""
    _seed_gmail_connection(world, scope_tier="write_approved", alias="ops-sender")
    run_id = _change(world, app)
    composed, _staged = _compose_and_stage(_make_client(world, "admin"), app, _seed_locked_spec(world, app), run_id)
    return SimpleNamespace(id=composed["blueprint"]["id"], run_id=run_id, composed=composed)


def _card(world, blueprint_id: str, who: str = "admin2") -> Dict[str, Any]:
    answer = _make_client(world, who).get(f"{BLUEPRINTS}/{blueprint_id}")
    assert answer.status_code == 200, answer.text
    return answer.json()["approval_card"]


def _approve_what_is_shown(world, card: Dict[str, Any], who: str = "admin2"):
    build = card["build"]
    body = {key: build[key] for key in ("image_digest", "commit_sha", "source_run_id", "release_id")}
    return _make_client(world, who).post(f"{BLUEPRINTS}/{card['blueprint_id']}/approve-prod", json={**body, "confirm_approve": True})


def test_the_card_offers_the_build_and_the_approve_route_takes_it_as_it_is(world, app, staged):
    release_id = _release(world, app, staged.run_id)
    card = _card(world, staged.id)
    build = card["build"]
    assert build["available"] is True and build["reason"] is None and build["newer_build_note"] is None
    assert (build["image_digest"], build["commit_sha"]) == (DIGEST, HEAD) == (card["image_digest"], HEAD)
    assert (build["source_run_id"], build["release_id"]) == (str(staged.run_id), str(release_id))
    assert build["change_title"] == "Email on arrival" and build["built_at"]
    assert card["scorecard_verified"] is True and card["app_rollout"] == "not_by_automatos" and card["needs_another_person"] is False
    assert "only records the promotion" in card["app_rollout_says"] and card["viewer"] == {"may_approve": True, "reason": None}

    approved = _approve_what_is_shown(world, card)
    assert approved.status_code == 200, approved.text
    after = approved.json()["approval_card"]
    assert after["build"] is None and after["status"] == "active"  # approved: nothing is left to say yes to
    assert after["approved_build"] == {"image_digest": DIGEST, "commit_sha": HEAD}
    later = _card(world, staged.id)
    assert later["image_digest"] == DIGEST and later["build"] is None and later["scorecard_verified"] is True
    with world.sessions() as db:
        promotion = db.query(PdlcEnvironmentPromotion).filter_by(workspace_id=world.id, app_id=app.id).one()
        assert (promotion.image_digest, promotion.commit_sha) == (DIGEST, HEAD)


def test_the_card_offers_nothing_until_there_is_a_signed_build(world, app, staged):
    card = _card(world, staged.id)
    assert card["build"]["available"] is False and card["build"]["reason_code"] == "no_signed_build"
    assert card["build"]["reason"].startswith("There is no signed build of this change yet. Start a signed release first")
    assert card["image_digest"] is None and card["build"]["image_digest"] is None and card["build"]["commit_sha"] is None


def test_an_automation_that_did_not_run_in_staging_is_not_offered_a_build(world, app):
    run_id = _change(world, app)
    _release(world, app, run_id)
    composed = _make_client(world, "admin").post(f"{BLUEPRINTS}/compose", json={
        "app_id": str(app.id), "spec_deliverable_id": str(_seed_locked_spec(world, app)), "source_run_id": str(run_id),
        "trigger_event": "shipment.received", "webhook_profile": "ddef_hmac",
        "connector_action": "composio.gmail.gmail_send_email", "stg_allowlist": ["qa@acme.test"],
    }).json()
    assert composed["approval_card"]["build"]["reason_code"] == "not_staged"


@pytest.mark.parametrize("more, code", [
    ({"commit_sha": OTHER_COMMIT}, "no_signed_build"),
    ({"provenance_verified": False}, "no_signed_build"),
    ({"status": "pending"}, "release_unsigned"),
    ({"status": "awaiting_approval"}, "release_unsigned"),
    ({"status": "releasing"}, "release_running"),
    ({"status": "rolled_back"}, "build_withdrawn"),
    ({"status": "failed"}, "build_withdrawn"),
])
def test_a_build_of_another_commit_unverified_not_released_or_withdrawn_is_never_offered(world, app, staged, more, code):
    _release(world, app, staged.run_id, **more)
    build = _card(world, staged.id)["build"]
    assert build["available"] is False and build["reason_code"] == code and build["image_digest"] is None


def test_a_build_of_another_app_or_another_workspace_is_never_offered(world, app, staged):
    other_app = _seed_app_and_envs(world, name="other-app", repo="acme/other")
    _release(world, other_app, staged.run_id)
    with world.sessions() as db:
        stranger = Workspace(id=uuid.uuid4(), name="Stranger", slug=f"stranger-{uuid.uuid4().hex[:8]}")
        db.add(stranger)
        db.commit()
        stranger_id = stranger.id
    try:
        _release(world, app, None, workspace_id=stranger_id)
        assert _card(world, staged.id)["build"]["reason_code"] == "no_signed_build"
        assert _offer(world, app, "dev")["build"]["reason_code"] == "no_signed_build"
    finally:
        with world.sessions() as db:
            db.query(PdlcRelease).filter(PdlcRelease.workspace_id == stranger_id).delete()
            db.query(Workspace).filter(Workspace.id == stranger_id).delete()
            db.commit()


def test_a_change_that_is_not_green_is_not_offered_and_the_approve_route_refuses_it_too(world, app):
    _seed_gmail_connection(world, scope_tier="write_approved", alias="ops-sender")
    run_id = _change(world, app, checks="failed")
    release_id = _release(world, app, run_id)
    composed, _staged = _compose_and_stage(_make_client(world, "admin"), app, _seed_locked_spec(world, app), run_id)
    card = _card(world, composed["blueprint"]["id"])
    assert card["build"]["reason_code"] == "checks_not_passed" and card["scorecard_verified"] is False
    typed = {"image_digest": DIGEST, "commit_sha": HEAD, "source_run_id": str(run_id), "release_id": str(release_id)}
    assert _approve_what_is_shown(world, {**card, "build": typed}).status_code == 409


def test_the_newest_build_wins_and_a_withdrawn_newer_one_is_named(world, app, staged):
    _release(world, app, staged.run_id, minutes_ago=30)
    newer = _release(world, app, staged.run_id, minutes_ago=5, image_digest=NEWER_DIGEST)
    assert _card(world, staged.id)["build"]["image_digest"] == NEWER_DIGEST
    with world.sessions() as db:
        db.get(PdlcRelease, newer).status = "rolled_back"
        db.commit()
    build = _card(world, staged.id)["build"]
    assert build["image_digest"] == DIGEST and build["newer_build_note"] == (
        "A newer build failed or was rolled back. This one is older. Approve it only if you want that version.")
    # Going back to the build before it is how a rollback is followed up: that one stays open on both routes.
    assert _promote(world, app, "prod", build, approval_grant_id=_grant(world, app)).status_code == 201
    assert _promote(world, app, "dev", _offer(world, app, "dev")["build"]).status_code == 201
    # The same image in an older release is still the image that was rolled back.
    _release(world, app, staged.run_id, minutes_ago=1, status="rolled_back")
    assert _card(world, staged.id)["build"]["reason_code"] == "build_withdrawn"


def test_the_card_says_what_happens_to_the_app_and_that_somebody_else_must_approve(world, app, staged):
    _release(world, app, staged.run_id)
    _policy(world, "separate")
    _set_bridge(world, app, "prod", "gitops_pr", gitops_repository="acme/gitops")
    card = _card(world, staged.id)
    assert card["app_rollout"] == "pull_request" and card["needs_another_person"] is True and card["build"]["available"] is True
    theirs = _card(world, staged.id, who="admin")["viewer"]
    assert theirs["may_approve"] is False and "You made this change, or set up or staged this automation" in theirs["reason"]
    refused = _approve_what_is_shown(world, card, who="admin")  # prefill relaxed nothing: they staged it
    assert refused.status_code == 403 and refused.json()["detail"] == theirs["reason"]
    looks = _card(world, staged.id, who="viewer")
    assert looks["viewer"] == {"may_approve": False, "reason": "Only an owner or admin of this workspace can approve this automation."}

    _set_bridge(world, app, "prod", "cluster_agent")
    card = _card(world, staged.id)
    assert card["app_rollout"] == "deploys_now" and card["build"]["reason_code"] == "cluster_not_connected"

    _set_bridge(world, app, "prod", "gitops_pr", gitops_repository="")
    card = _card(world, staged.id)
    assert card["app_rollout"] == "needs_repository" and card["app_rollout_says"].startswith(
        "Approving does not change acme-factory-sim itself in prod.") and "an engineer has to add the repository" in card["app_rollout_says"]
    assert card["build"]["available"] is True  # the automation can still be turned on


def test_the_codes_reach_the_card_in_the_chat(world, app, staged):
    """The chat drops text that looks like a key, and every digest and commit does."""
    _release(world, app, staged.run_id)
    card = _card(world, staged.id)
    result = {"success": True, "blueprint": staged.composed["blueprint"], "approval_card": card}
    parts = turn_parts(SimpleNamespace(), SimpleNamespace(outcomes=[("platform_pdlc_get_blueprint", {}, result)]))
    part = next(each for each in parts if each["type"] == "blueprint_approval@1")
    not_there = ("reason", "reason_code", "not_released_note")  # what is approved here is always released
    assert part["build"] == {key: value for key, value in card["build"].items() if key not in not_there}
    assert part["image_digest"] == DIGEST and part["app_rollout_says"] == card["app_rollout_says"]
    assert (part["app_rollout"], part["needs_another_person"]) == ("not_by_automatos", False)

    odd = {**card, "app_rollout": "anything", "build": {**card["build"], "commit_sha": "sk-live-not-a-commit"}}
    parts = turn_parts(SimpleNamespace(), SimpleNamespace(outcomes=[("platform_pdlc_get_blueprint", {}, {**result, "approval_card": odd})]))
    assert "sk-live-not-a-commit" not in str(parts)
    part = next(each for each in parts if each["type"] == "blueprint_approval@1")
    assert not (part.get("build") or {}).get("available") and not part.get("app_rollout")


# --- Promote ----------------------------------------------------------------------------------------------------------------------


def _envs_client(world, who: str) -> TestClient:
    served = FastAPI()
    served.include_router(pdlc_environments.router)

    def _db():
        with world.sessions() as db:
            yield db

    served.dependency_overrides[get_db] = _db
    served.dependency_overrides[get_request_context_hybrid] = lambda: RequestContext(
        workspace_id=world.id, auth_type="session",
        user=UserContext(id=world.email(who), email=world.email(who), system_role="user",
                         raw_claims={"source": "auth_session", "user_id": world.people[who]}),
    )
    return TestClient(served)


def _offer(world, app: PdlcApp, env_name: str, who: str = "admin2") -> Dict[str, Any]:
    answer = _envs_client(world, who).get(f"/api/v1/pdlc/apps/{app.id}/environments")
    assert answer.status_code == 200, answer.text
    return next(env for env in answer.json()["environments"] if env["env_name"] == env_name)["promotion_offer"]


def _promote(world, app: PdlcApp, env_name: str, build: Dict[str, Any], who: str = "admin2", **more: Any):
    body = {key: build[key] for key in ("image_digest", "commit_sha", "source_run_id", "release_id") if build[key]}
    return _envs_client(world, who).post(f"/api/v1/pdlc/apps/{app.id}/environments/{env_name}/promote", json={**body, **more})


def _grant(world, app: PdlcApp, *, granted_by: Optional[str] = "admin2", asked_by: str = "editor", **details: Any) -> int:
    with world.sessions() as db:
        row = create_grant(
            db, world.id, subject_type=SUBJECT_PDLC_PROMOTION, subject_id=str(app.id),
            details={"app_id": str(app.id), "env_name": "prod", "image_digest": DIGEST, "commit_sha": HEAD,
                     "requested_by": world.people[asked_by], **details},
        )
        if granted_by is not None:
            grant_grant(row, granted_by=f"user:{world.people[granted_by]}")
        db.commit()
        return row.id


@pytest.fixture
def built(world, app) -> uuid.UUID:
    """A green change with a signed build of it."""
    run_id = _change(world, app)
    _release(world, app, run_id)
    return run_id


def test_an_environment_without_approval_takes_the_offered_build(world, app, built):
    offer = _offer(world, app, "dev")
    assert (offer["approval"]["needed"], offer["approval"]["state"]) == (False, "none")
    assert offer["viewer"] == {"may_ask": False, "may_promote": True, "reason": None}
    assert offer["rollout"] == "not_by_automatos" and "only records the promotion" in offer["rollout_says"]
    _set_bridge(world, app, "dev", "gitops_pr", gitops_repository="acme/gitops")
    assert _offer(world, app, "dev")["rollout_says"].startswith("Promoting opens a pull request")
    _set_bridge(world, app, "dev", "custom_executor")
    assert (offer["build"]["image_digest"], offer["build"]["commit_sha"]) == (DIGEST, HEAD)
    done = _promote(world, app, "dev", offer["build"])
    assert done.status_code == 201, done.text
    assert done.json()["image_digest"] == DIGEST


def test_production_asks_waits_promotes_and_asks_again(world, app, built):
    offer = _offer(world, app, "prod")
    assert offer["build"]["available"] is True and offer["build"]["source_run_id"] == str(built)
    assert offer["approval"]["state"] == "none" and offer["approval"]["approval_grant_id"] is None
    assert _promote(world, app, "prod", offer["build"]).status_code == 403  # no approval, no promotion

    asked = _promote(world, app, "prod", offer["build"], request_approval=True)
    assert asked.status_code == 201, asked.text
    grant_id = asked.json()["approval_grant_id"]
    waiting = _offer(world, app, "prod")["approval"]
    assert (waiting["state"], waiting["approval_grant_id"]) == ("pending", grant_id)

    with world.sessions() as db:
        grant_grant(db.get(ApprovalGrant, grant_id), granted_by=f"user:{world.people['admin']}")
        db.commit()
    offer = _offer(world, app, "prod")
    assert (offer["approval"]["state"], offer["approval"]["approval_grant_id"]) == ("granted", grant_id)
    done = _promote(world, app, "prod", offer["build"], approval_grant_id=grant_id)
    assert done.status_code == 201, done.text
    assert _offer(world, app, "prod")["approval"] == {
        "needed": True, "state": "used", "needs_another_person": False, "approval_grant_id": None, "expires_at": None}


@pytest.mark.parametrize("details", [
    {"image_digest": NEWER_DIGEST}, {"commit_sha": OTHER_COMMIT}, {"env_name": "stg"}, {"app_id": str(uuid.uuid4())},
    {"blueprint_id": str(uuid.uuid4())},
])
@pytest.mark.parametrize("granted_by", ["admin2", None])
def test_an_approval_or_a_request_for_something_else_is_not_offered(world, app, built, details, granted_by):
    _grant(world, app, granted_by=granted_by, **details)
    assert _offer(world, app, "prod")["approval"]["state"] == "none"


@pytest.mark.parametrize("granted_by", ["admin2", None])
def test_an_approval_or_a_request_that_ran_out_is_not_offered(world, app, built, granted_by):
    grant_id = _grant(world, app, granted_by=granted_by)
    assert _offer(world, app, "prod")["approval"]["state"] == ("granted" if granted_by else "pending")
    with world.sessions() as db:
        db.get(ApprovalGrant, grant_id).expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
        db.commit()
    assert _offer(world, app, "prod")["approval"]["state"] == "expired"


def test_with_two_people_the_asker_is_told_that_somebody_else_promotes(world, app, built):
    _policy(world, "separate")
    grant_id = _grant(world, app, asked_by="admin", granted_by="admin2")
    theirs, others = _offer(world, app, "prod", "admin"), _offer(world, app, "prod", "admin2")
    assert (theirs["approval"]["state"], theirs["approval"]["needs_another_person"]) == ("granted", True)
    assert theirs["viewer"]["may_promote"] is False and "somebody else has to promote it" in theirs["viewer"]["reason"]
    assert others["viewer"] == {"may_ask": True, "may_promote": True, "reason": None}
    assert _promote(world, app, "prod", theirs["build"], "admin", approval_grant_id=grant_id).status_code == 403
    assert others["approval"]["state"] == "granted"
    done = _promote(world, app, "prod", others["build"], "admin2", approval_grant_id=grant_id)
    assert done.status_code == 201, done.text


def test_an_approval_by_who_asked_for_it_counts_for_nobody_with_two_people_and_says_so(world, app, built):
    _grant(world, app, asked_by="admin", granted_by="admin")
    assert _offer(world, app, "prod")["approval"]["state"] == "granted"
    _policy(world, "separate")
    assert _offer(world, app, "prod")["approval"]["state"] == "given_by_an_asker"


def test_someone_who_only_looks_is_not_told_about_approvals(world, app, built):
    _grant(world, app)
    offer = _offer(world, app, "prod", "viewer")
    assert offer["approval"]["state"] == "not_shown" and offer["approval"]["approval_grant_id"] is None
    assert offer["viewer"]["may_ask"] is False and "Ask an owner, admin or editor" in offer["viewer"]["reason"]
    editor = _offer(world, app, "prod", "editor")
    assert editor["approval"]["state"] == "granted" and editor["viewer"] == {
        "may_ask": True, "may_promote": False, "reason": "Only an owner or admin of this workspace can promote to prod."}


def test_production_is_not_offered_what_its_gates_refuse(world, app):
    assert _offer(world, app, "prod")["build"]["reason_code"] == "no_signed_build"
    _release(world, app, None, minutes_ago=50)  # signed, of no change: dev takes it, production does not
    assert _offer(world, app, "dev")["build"]["available"] is True
    assert _offer(world, app, "prod")["build"]["reason_code"] == "change_not_found"
    _release(world, app, _change(world, app, checks="failed"), minutes_ago=40)
    assert _offer(world, app, "prod")["build"]["reason_code"] == "checks_not_passed"
    _release(world, app, _change(world, app, app_fact=str(uuid.uuid4())), minutes_ago=30)
    assert _offer(world, app, "prod")["build"]["reason_code"] == "change_not_found"
    assert _offer(world, app, "dev")["build"]["source_run_id"] is None  # a change of another app would be refused
    _release(world, app, _change(world, app, head=OTHER_COMMIT), minutes_ago=20)
    assert _offer(world, app, "prod")["build"]["reason_code"] == "other_commit"


@pytest.mark.parametrize("mode, code", [("gitops_pr", "no_deploy_repository"), ("cluster_agent", "cluster_not_connected")])
def test_an_environment_with_nowhere_to_deploy_says_so_and_the_others_do_not(world, app, built, mode, code):
    _set_bridge(world, app, "prod", mode, gitops_repository="")
    offer = _offer(world, app, "prod")
    assert offer["build"]["available"] is False and offer["build"]["reason_code"] == code
    assert _offer(world, app, "stg")["build"]["available"] is True


# --- the rules that the routes and the offers share --------------------------------------------------------------------------------


@pytest.fixture
def merged(world, app):
    """The normal case: the change was merged, and its release was made from the merge commit."""
    _seed_gmail_connection(world, scope_tier="write_approved", alias="ops-sender")
    run_id = _change(world, app, merged_as=MERGED)
    release_id = _release(world, app, run_id, commit_sha=MERGED)
    composed, _staged = _compose_and_stage(_make_client(world, "admin"), app, _seed_locked_spec(world, app), run_id)
    return SimpleNamespace(run_id=run_id, release_id=release_id, blueprint_id=composed["blueprint"]["id"])


def test_a_merged_change_is_offered_approved_and_promoted(world, app, merged):
    card = _card(world, merged.blueprint_id)
    assert (card["build"]["commit_sha"], card["build"]["release_id"]) == (MERGED, str(merged.release_id))
    assert _approve_what_is_shown(world, card).status_code == 200

    offer = _offer(world, app, "prod")
    assert offer["build"]["commit_sha"] == MERGED
    grant_id = _grant(world, app, commit_sha=MERGED)
    done = _promote(world, app, "prod", offer["build"], approval_grant_id=grant_id)
    assert done.status_code == 201, done.text


def test_both_routes_refuse_a_signed_build_of_an_unrelated_commit(world, app, merged):
    """It is signed and released, and the change is green. It is just not a build of that change."""
    stray = _release(world, app, merged.run_id, commit_sha=OTHER_COMMIT, image_digest=NEWER_DIGEST)
    typed = {"image_digest": NEWER_DIGEST, "commit_sha": OTHER_COMMIT, "source_run_id": str(merged.run_id), "release_id": str(stray)}
    approve = _approve_what_is_shown(world, {"blueprint_id": merged.blueprint_id, "build": typed})
    grant_id = _grant(world, app, commit_sha=OTHER_COMMIT, image_digest=NEWER_DIGEST)
    promote = _promote(world, app, "prod", typed, approval_grant_id=grant_id)
    for refused in (approve, promote):
        assert refused.status_code == 409 and "not of the final or merged version of this change" in refused.json()["detail"]


def test_approve_refuses_the_change_of_another_app_in_the_same_repository(world, app, merged):
    twin = _seed_app_and_envs(world, name="twin", repo="acme/twin")
    theirs = _change(world, app, app_fact=str(twin.id))  # it names the other app, and the repository of this one
    release_id = _release(world, app, theirs)
    typed = {"image_digest": DIGEST, "commit_sha": HEAD, "source_run_id": str(theirs), "release_id": str(release_id)}
    assert _approve_what_is_shown(world, {"blueprint_id": merged.blueprint_id, "build": typed}).status_code == 403


@pytest.mark.parametrize("forward, rollback, code", [
    ("requested", None, "release_unsigned"),
    ("drafted", None, "release_unsigned"),
    ("signed", None, "release_running"),
    ("applied", None, "release_running"),
    ("held", None, "release_held"),
    ("rolling_back", None, "build_withdrawn"),
    ("rolled_back", None, "build_withdrawn"),
    ("rollback_blocked", None, "build_withdrawn"),
    ("declined", None, "release_not_made"),
    ("verified", "requested", "build_withdrawn"),
    ("verified", "signed", "build_withdrawn"),
    ("verified", "applying", "build_withdrawn"),
    ("verified", "verified", "build_withdrawn"),
])
def test_every_route_refuses_what_is_not_released_or_is_being_taken_back(world, app, staged, forward, rollback, code):
    _release(world, app, staged.run_id, change_proposal_id=_proposed(world, forward),
             rollback_proposal_id=_proposed(world, rollback) if rollback else None)
    card = _card(world, staged.id)
    assert card["build"]["reason_code"] == code
    typed = {"image_digest": DIGEST, "commit_sha": HEAD, "source_run_id": str(staged.run_id), "release_id": None}
    said = {
        "approve": _approve_what_is_shown(world, {**card, "build": typed}),
        "prod": _promote(world, app, "prod", typed, approval_grant_id=_grant(world, app)),
        "ask": _promote(world, app, "prod", typed, request_approval=True),
    }
    assert _offer(world, app, "prod")["build"]["reason_code"] == code
    dev, promoted = _offer(world, app, "dev")["build"], _promote(world, app, "dev", typed)
    if code in NOT_RELEASED_YET:  # a build is tried in dev and staging before it is released
        assert dev["available"] is True and dev["not_released_note"].startswith("Not released yet: ") and promoted.status_code == 201
    else:
        assert dev["reason_code"] == code
        said["dev"] = promoted
    assert {name: (each.status_code, each.json()["detail"]) for name, each in said.items()} == dict.fromkeys(
        said, (422, card["build"]["reason"]))


@pytest.mark.parametrize("forward, rollback", [("verified", None), ("verified", "declined"), ("verified", "refused")])
def test_a_build_that_is_out_and_was_not_taken_back_can_be_used(world, app, staged, forward, rollback):
    _release(world, app, staged.run_id, change_proposal_id=_proposed(world, forward),
             rollback_proposal_id=_proposed(world, rollback) if rollback else None)
    card = _card(world, staged.id)
    assert card["build"]["not_released_note"] is None and _approve_what_is_shown(world, card).status_code == 200


def test_a_step_that_only_says_it_merged_is_no_proof_of_a_merge(world, app):
    """The run's own version decides what its merge step is. Here it is an agent, and an agent can write any commit."""
    run_id = _change(world, app, merged_as=MERGED, workflow=AGENT_SAYS_IT_MERGED)
    release_id = _release(world, app, run_id, commit_sha=MERGED)
    assert _offer(world, app, "prod")["build"]["reason_code"] == "other_commit"
    typed = {"image_digest": DIGEST, "commit_sha": MERGED, "source_run_id": str(run_id), "release_id": str(release_id)}
    refused = _promote(world, app, "prod", typed, approval_grant_id=_grant(world, app, commit_sha=MERGED))
    assert refused.status_code == 409 and "not of the final or merged version" in refused.json()["detail"]


@pytest.mark.parametrize("named", ["acme-factory-sim", "acme/factory-sim", "ACME/Factory-Sim"])
def test_a_change_may_name_its_app_by_name_or_repository_unless_two_apps_share_it(world, app, named):
    run_id = _change(world, app, app_fact=named)
    release_id = _release(world, app, run_id)
    offered = _offer(world, app, "prod")["build"]
    assert offered["source_run_id"] == str(run_id)
    assert _promote(world, app, "prod", offered, approval_grant_id=_grant(world, app)).status_code == 201

    with world.sessions() as db:
        db.add(PdlcApp(workspace_id=world.id, name=app.name, repository=app.repository, folder="services/other", level=app.level))
        db.commit()
    assert _offer(world, app, "prod")["build"]["reason_code"] == "change_not_found"
    typed = {**offered, "release_id": str(release_id)}
    assert _promote(world, app, "prod", typed, approval_grant_id=_grant(world, app)).status_code == 403
    _release(world, app, by_id := _change(world, app), minutes_ago=1)
    assert _offer(world, app, "prod")["build"]["source_run_id"] == str(by_id)  # its own id leaves no doubt


def test_a_pull_request_for_staging_takes_a_build_that_is_not_released_yet(world, app, built, monkeypatch):
    """The bridge that opens it checks the build once more, by the same rule for the environment."""
    def reached(*_args: Any, **_more: Any) -> None:
        raise GitOpsBridgeError("the forge was reached")

    monkeypatch.setattr("services.pdlc.gitops_bridge.find_workspace_github_app", reached)
    _release(world, app, built, minutes_ago=1, image_digest=NEWER_DIGEST, change_proposal_id=_proposed(world, "applied"))
    for env_name in ("stg", "prod"):
        _set_bridge(world, app, env_name, "gitops_pr", gitops_repository="acme/gitops")
    typed = {**_offer(world, app, "prod")["build"], "image_digest": NEWER_DIGEST, "release_id": None}
    assert _promote(world, app, "stg", typed).json()["detail"] == "the forge was reached"
    grant_id = _grant(world, app, image_digest=NEWER_DIGEST)
    assert "still being released" in _promote(world, app, "prod", typed, approval_grant_id=grant_id).json()["detail"]


def test_production_needs_an_approval_even_when_its_row_says_otherwise(world, app, built):
    with world.sessions() as db:
        db.query(PdlcAppEnvironment).filter_by(app_id=app.id, env_name="prod").one().require_human_approval = False
        db.commit()
    offer = _offer(world, app, "prod")
    assert offer["approval"]["needed"] is True and _promote(world, app, "prod", offer["build"]).status_code == 403


def test_nobody_is_asked_about_a_build_that_would_be_refused(world, app, built):
    typed = _offer(world, app, "prod")["build"]
    refusals = {
        "change": _promote(world, app, "prod", {**typed, "source_run_id": None}, request_approval=True),
        "commit": _promote(world, app, "prod", {**typed, "commit_sha": OTHER_COMMIT}, request_approval=True),
        "build": _promote(world, app, "prod", {**typed, "image_digest": NEWER_DIGEST}, request_approval=True),
    }
    assert {name: each.status_code for name, each in refusals.items()} == {"change": 400, "commit": 409, "build": 422}
    with world.sessions() as db:
        assert db.query(ApprovalGrant).filter_by(workspace_id=world.id, subject_type=SUBJECT_PDLC_PROMOTION).count() == 0


def test_a_rolled_back_image_does_not_come_back_through_its_older_release_nor_through_a_renewal(world, app, staged):
    older = _release(world, app, staged.run_id, minutes_ago=30)
    card = _card(world, staged.id)
    assert card["build"]["release_id"] == str(older) and _approve_what_is_shown(world, card).status_code == 200
    renewed = _approve_what_is_shown(world, card)
    assert renewed.status_code == 200 and renewed.json()["renewed"] is True
    _release(world, app, staged.run_id, minutes_ago=5, status="rolled_back")
    assert _approve_what_is_shown(world, card).status_code == 422


def test_a_second_release_that_nobody_signed_does_not_take_back_the_first(world, app, staged):
    older = _release(world, app, staged.run_id, minutes_ago=30)
    _release(world, app, staged.run_id, minutes_ago=5, change_proposal_id=_proposed(world, "declined"))
    build = _card(world, staged.id)["build"]
    assert build["release_id"] == str(older) and build["newer_build_note"].startswith("A newer build was not released.")


def test_a_newer_build_that_waits_to_be_signed_is_named(world, app, staged):
    _release(world, app, staged.run_id, minutes_ago=30)
    _release(world, app, staged.run_id, minutes_ago=5, image_digest=NEWER_DIGEST, status="awaiting_approval")
    build = _card(world, staged.id)["build"]
    assert build["image_digest"] == DIGEST and build["newer_build_note"].startswith("A newer build is waiting to be signed.")


@pytest.mark.parametrize("granted_by", ["admin2", None])
def test_a_build_with_an_approval_comes_before_a_newer_one_without(world, app, built, granted_by):
    grant_id = _grant(world, app, granted_by=granted_by)
    _release(world, app, built, minutes_ago=1, image_digest=NEWER_DIGEST)
    offer = _offer(world, app, "prod")
    assert offer["build"]["image_digest"] == DIGEST and offer["approval"]["approval_grant_id"] == grant_id
    note = offer["build"]["newer_build_note"]
    assert note.startswith("There is a newer build, but an approval was asked or given for this one. This one is older.")
    assert ("used or runs out, on " if granted_by else "turn that request down in the Command Center") in note
    assert _offer(world, app, "stg")["build"]["image_digest"] == NEWER_DIGEST  # no approval is needed there
    with world.sessions() as db:
        db.get(ApprovalGrant, grant_id).expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
        db.commit()
    offer = _offer(world, app, "prod")
    assert offer["build"]["image_digest"] == NEWER_DIGEST and offer["build"]["newer_build_note"] is None


def test_a_build_with_an_approval_is_found_behind_any_number_of_newer_ones(world, app, built):
    grant_id = _grant(world, app)
    for minutes in range(1, 13):
        _release(world, app, built, minutes_ago=0, image_digest=f"sha256:{minutes:064x}")
    offer = _offer(world, app, "prod")
    assert offer["build"]["image_digest"] == DIGEST and offer["approval"]["approval_grant_id"] == grant_id
    assert offer["build"]["newer_build_note"].startswith("There is a newer build, but an approval was asked or given for this one.")


def test_asking_for_an_approval_that_is_not_needed_any_more_promotes_nothing(world, app, built):
    """The setting was turned off after the page was opened: the button that said "Ask for approval" must not deploy."""
    build = _offer(world, app, "stg")["build"]
    assert _offer(world, app, "stg")["approval"]["needed"] is False
    for more in ({}, {"approval_grant_id": _grant(world, app, env_name="stg")}):
        asked = _promote(world, app, "stg", build, request_approval=True, **more)
        assert asked.status_code == 409 and "nobody was asked and nothing was promoted" in asked.json()["detail"]
    with world.sessions() as db:
        assert db.query(PdlcEnvironmentPromotion).filter_by(workspace_id=world.id).count() == 0


def test_a_rollback_that_gets_stuck_still_takes_the_image_back(world, app, staged):
    """Two releases of one image: the older is rolled back after the newer one was made. That the rollback then fails changes nothing."""
    older = _proposed(world, "rolling_back")
    _release(world, app, staged.run_id, minutes_ago=30, change_proposal_id=older)
    _release(world, app, staged.run_id, minutes_ago=20)
    assert _card(world, staged.id)["build"]["reason_code"] == "build_withdrawn"
    with world.sessions() as db:
        db.get(ChangeProposal, older).state = "rollback_blocked"
        db.commit()
    assert _card(world, staged.id)["build"]["reason_code"] == "build_withdrawn"
    _release(world, app, staged.run_id, minutes_ago=-1)  # released again since
    assert _card(world, staged.id)["build"]["available"] is True


@pytest.mark.parametrize("problem, said", [
    (ValueError("It has no address."), "Failed to activate staging companion workflow: It has no address."),
    (RuntimeError("SELECT secret FROM table"), "Failed to activate staging companion workflow. The server's log says why."),
    (KeyError("internal"), "Failed to activate staging companion workflow. The server's log says why."),
])
def test_only_what_is_written_for_the_person_reaches_the_person(problem, said):
    from services.pdlc.blueprint_lifecycle import _could_not_activate

    refusal = _could_not_activate("staging", problem)
    assert (str(refusal), refusal.status_code) == (said, 409)


def test_asking_twice_even_at_once_leaves_one_request_for_each_person(world, app, built):
    build = _offer(world, app, "prod")["build"]

    def ask(who: str) -> int:
        answer = _promote(world, app, "prod", build, who, request_approval=True)
        assert answer.status_code == 201, answer.text
        return answer.json()["approval_grant_id"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        ids = set(pool.map(ask, ["admin"] * 4))
    assert ids == {ask("admin")} and ask("admin2") not in ids
    with world.sessions() as db:
        assert db.query(ApprovalGrant).filter_by(workspace_id=world.id, subject_type=SUBJECT_PDLC_PROMOTION).count() == 2
        lapsed = ids.pop()
        db.get(ApprovalGrant, lapsed).expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
        db.commit()
    assert _offer(world, app, "prod")["approval"]["state"] == "pending"  # the other person's still waits
    assert ask("admin") != lapsed  # one that ran out is not given back: nobody can answer it any more


def test_the_card_gives_the_id_of_its_approval_only_to_who_may_answer_approvals(world, app, staged):
    _release(world, app, staged.run_id)
    assert _approve_what_is_shown(world, _card(world, staged.id)).status_code == 200
    seen = {who: _card(world, staged.id, who=who)["approval_grant_id"] for who in ("admin2", "editor", "viewer")}
    assert seen["admin2"] is not None and seen["editor"] == seen["admin2"] and seen["viewer"] is None
    for who, named in {"editor": True, "viewer": False}.items():
        client = _make_client(world, who)
        listed = client.get(BLUEPRINTS).json()
        for record in (client.get(f"{BLUEPRINTS}/{staged.id}").json()["blueprint"], listed["blueprints"][0]):
            assert (record["prod_approval_grant_id"] == seen["admin2"]) is named
            assert (f"prod_approval_grant_id: {seen['admin2']}" in record["blueprint_yaml"]) is named
        assert listed["viewer"] == {
            "may_approve": False, "reason": "Only an owner or admin of this workspace can approve this automation."}
    assert _make_client(world, "admin2").get(BLUEPRINTS).json()["viewer"] == {"may_approve": True, "reason": None}
    with world.sessions() as db:  # and in a chat, where anybody may read along, never
        said = asyncio.run(PDLC_CONCIERGE_HANDLERS["platform_pdlc_get_blueprint"](
            db, world.id, {"_driving_user_id": world.people["admin2"], "blueprint_id": staged.id},
        ))
    assert said["success"] is True and said["blueprint"]["prod_approval_grant_id"] is None
    assert said["approval_card"]["approval_grant_id"] is None


def test_the_card_of_an_automation_that_is_on_keeps_its_pull_request(world, app, staged):
    _release(world, app, staged.run_id)
    assert _approve_what_is_shown(world, _card(world, staged.id)).status_code == 200
    assert _card(world, staged.id)["pull_request"] is None
    link = "https://github.com/acme/gitops/pull/9"
    with world.sessions() as db:
        db.query(PdlcEnvironmentPromotion).filter_by(workspace_id=world.id, app_id=app.id).one().gitops_pr_url = link
        db.commit()
    card = _card(world, staged.id)
    assert card["pull_request"] == link and sanitize_blueprint_approval(card)["pull_request"] == link
    assert sanitize_blueprint_approval({**card, "pull_request": "javascript:alert(1)"})["pull_request"] is None


def test_the_scorecard_mark_comes_from_the_scorecard(world, app, staged):
    card = _card(world, staged.id)
    assert card["build"]["available"] is False and card["scorecard_verified"] is True


def test_the_timeline_names_the_button_of_the_card(world, app, staged):
    with world.sessions() as db:
        stages = build_change_timeline(db, world.id, db.get(WorkflowRun, staged.run_id))["stages"]
    assert next(stage for stage in stages if stage["key"] == "prod_approval")["label"] == "Approve automation"


def test_looking_writes_and_locks_nothing(world, app, staged):
    _release(world, app, staged.run_id)
    _grant(world, app)
    said = []
    engine = world.sessions.kw["bind"]

    def listen(_conn, _cursor, statement, *_rest):
        said.append(statement.lstrip().upper())

    event.listen(engine, "before_cursor_execute", listen)
    try:
        assert _card(world, staged.id)["build"]["available"] and _offer(world, app, "prod")["approval"]["state"] == "granted"
    finally:
        event.remove(engine, "before_cursor_execute", listen)
    assert said and not [each for each in said if not each.startswith("SELECT") or "FOR UPDATE" in each]
