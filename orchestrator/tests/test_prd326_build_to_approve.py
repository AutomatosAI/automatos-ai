"""PRD-326 (US-104, US-202): the build that the approval card and Promote offer, so that nobody types its codes.

The scorecard, the provenance and the approvals here are real rows that the real gates read. The rule under test: what is offered is
what the approve and the promote routes accept, and never a build they would refuse, of another app, workspace or commit."""

from __future__ import annotations

import uuid
from dataclasses import replace
from datetime import datetime, timedelta, timezone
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
from core.models.approval_grants import SUBJECT_PDLC_PROMOTION, ApprovalGrant
from core.models.pdlc_approvals import PdlcApprovalSetting
from core.models.pdlc_apps import PdlcApp
from core.models.pdlc_environments import PdlcAppEnvironment, PdlcEnvironmentPromotion
from core.models.pdlc_releases import PdlcRelease
from core.models.workflow_definitions import WorkflowDefinition, WorkflowRun
from core.models.workspaces import Workspace
from core.services.approval_grants import create_grant, grant_grant
from core.workspaces.audit import AuditService
from services.pdlc.pr_review_bot import ReviewBotConfig, ReviewVerdict
from services.pdlc.review_attestation import build_review_attestation
from services.pdlc.test_integrity import VERDICT_ALLOW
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

HEAD, OTHER_COMMIT = "b" * 40, "c" * 40
DIGEST, NEWER_DIGEST = "sha256:" + "1" * 64, "sha256:" + "2" * 64
BLUEPRINTS = "/api/v1/pdlc/blueprints"


@pytest.fixture(autouse=True)
def _signing_key(monkeypatch):
    _patch_editions(monkeypatch)


@pytest.fixture(autouse=True)
def _one_person_may_do_it_all(world, _signing_key, monkeypatch):
    """The workspace starts with the flexible policy. A test that wants two people calls ``_two_people``."""
    now = editions.current()
    monkeypatch.setattr(editions, "current", lambda: replace(now, independent_approval_lock=editions.LOCK_OFF))
    _policy(world, "flexible")


def _policy(world, policy: str) -> None:
    with world.sessions() as db:
        row = db.query(PdlcApprovalSetting).filter(PdlcApprovalSetting.workspace_id == world.id).first()
        if row is None:
            db.add(PdlcApprovalSetting(workspace_id=world.id, policy=policy))
        else:
            row.policy = policy
        db.commit()


def _change(world, app: PdlcApp, *, head: str = HEAD, checks: str = "passed", started_by: str = "editor", app_fact: str = "") -> uuid.UUID:
    """A finished change whose scorecard is really green: a passed check, a verified criterion and a signed review of its head."""
    now = datetime.now(timezone.utc)
    with world.sessions() as db:
        definition = db.query(WorkflowDefinition).filter_by(workspace_id=world.id, name="take-ticket-to-merge").first()
        if definition is None:
            definition = WorkflowDefinition(workspace_id=world.id, name="take-ticket-to-merge", title="Take ticket", latest_version=1)
            db.add(definition)
            db.flush()
        done = {
            "load-spec": {"has_spec": True, "spec_markdown": _sample_spec_markdown()},
            "final-head": {"commit": head},
            "final-check": {"outcome": checks, "passed": checks == "passed"},
            "verify-r1": {"commit": head, "ac_results": [{"ac_id": "AC-01", "status": "passed"}]},
            "risk": {"tier": "routine", "is_sensitive": False},
        }
        run = WorkflowRun(
            workspace_id=world.id, definition_id=definition.id, version=1, title="Email on arrival", about="docs", state="finished",
            started_by=world.people[started_by], started_at=now - timedelta(minutes=5), ended_at=now,
            facts={"repo": app.repository, "pull": 42, "base": "main", "base_sha": "a" * 40, "app": app_fact or str(app.id)},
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
    assert build["available"] is True and build["reason"] is None and build["newer_build_skipped"] is None
    assert (build["image_digest"], build["commit_sha"]) == (DIGEST, HEAD) == (card["image_digest"], HEAD)
    assert (build["source_run_id"], build["release_id"]) == (str(staged.run_id), str(release_id))
    assert build["change_title"] == "Email on arrival" and build["built_at"]
    assert card["scorecard_verified"] is True and card["app_rollout"] == "record_only" and card["needs_another_person"] is False

    approved = _approve_what_is_shown(world, card)
    assert approved.status_code == 200, approved.text
    after = approved.json()["approval_card"]
    assert after["image_digest"] == DIGEST and after["build"] is None  # approved: nothing is left to say yes to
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
    ({"status": "rolled_back"}, "build_withdrawn"),
    ({"status": "failed"}, "build_withdrawn"),
])
def test_a_build_of_another_commit_unverified_or_withdrawn_is_never_offered(world, app, staged, more, code):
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
    assert build["image_digest"] == DIGEST and "rolled back" in build["newer_build_skipped"]
    # The same image in an older release is still the image that was rolled back.
    _release(world, app, staged.run_id, minutes_ago=1, status="rolled_back")
    assert _card(world, staged.id)["build"]["reason_code"] == "build_withdrawn"


def test_the_card_says_what_happens_to_the_app_and_that_somebody_else_must_approve(world, app, staged):
    _release(world, app, staged.run_id)
    _policy(world, "separate")
    _set_bridge(world, app, "prod", "gitops_pr", gitops_repository="acme/gitops")
    card = _card(world, staged.id)
    assert card["app_rollout"] == "pull_request" and card["needs_another_person"] is True and card["build"]["available"] is True
    assert _approve_what_is_shown(world, card, who="admin").status_code == 403  # prefill relaxed nothing: they staged it

    _set_bridge(world, app, "prod", "cluster_agent")
    card = _card(world, staged.id)
    assert card["app_rollout"] == "deploys_now" and card["build"]["reason_code"] == "cluster_not_connected"


def test_the_codes_reach_the_card_in_the_chat(world, app, staged):
    """The chat drops text that looks like a key, and every digest and commit does."""
    _release(world, app, staged.run_id)
    card = _card(world, staged.id)
    result = {"success": True, "blueprint": staged.composed["blueprint"], "approval_card": card}
    parts = turn_parts(SimpleNamespace(), SimpleNamespace(outcomes=[("platform_pdlc_get_blueprint", {}, result)]))
    part = next(each for each in parts if each["type"] == "blueprint_approval@1")
    assert part["build"] == {key: value for key, value in card["build"].items() if key not in ("reason", "reason_code")}
    assert part["image_digest"] == DIGEST
    assert (part["app_rollout"], part["needs_another_person"]) == ("record_only", False)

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
    assert offer["approval"] == {"needed": False, "state": "none"}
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
    assert _offer(world, app, "prod")["approval"]["state"] == "none"  # used once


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
    assert _offer(world, app, "prod")["approval"]["state"] == "none"


def test_with_two_people_the_asker_is_told_that_somebody_else_promotes(world, app, built):
    _policy(world, "separate")
    grant_id = _grant(world, app, asked_by="admin", granted_by="admin2")
    theirs, others = _offer(world, app, "prod", "admin"), _offer(world, app, "prod", "admin2")
    assert (theirs["approval"]["state"], theirs["approval"]["needs_another_person"]) == ("granted_for_someone_else", True)
    assert _promote(world, app, "prod", theirs["build"], "admin", approval_grant_id=grant_id).status_code == 403
    assert others["approval"]["state"] == "granted"
    done = _promote(world, app, "prod", others["build"], "admin2", approval_grant_id=grant_id)
    assert done.status_code == 201, done.text


def test_an_approval_by_who_asked_for_it_counts_for_nobody_with_two_people(world, app, built):
    _grant(world, app, asked_by="admin", granted_by="admin")
    assert _offer(world, app, "prod")["approval"]["state"] == "granted"
    _policy(world, "separate")
    assert _offer(world, app, "prod")["approval"]["state"] == "none"


def test_someone_who_only_looks_is_not_told_about_approvals(world, app, built):
    _grant(world, app)
    offer = _offer(world, app, "prod", "viewer")
    assert offer["approval"]["state"] == "not_shown" and offer["approval"]["approval_grant_id"] is None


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
