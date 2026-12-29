"""PRD-323 Wave 2: `/api/v1/pdlc/reviews/*` API and opt-in webhook trigger tests (Postgres)."""

from __future__ import annotations

import base64
import json
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Dict, List
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import api.pdlc_reviews as reviews_api
from config import config
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.connector_webhooks import STATUS_PROCESSED, ConnectorWebhookEvent
from core.models.core import User
from core.models.workflow_definitions import WorkflowDefinition, WorkflowRun
from core.models.workspaces import Workspace
from core.workspaces.models import WorkspaceMember
from services import connector_signals
from services.pdlc import pr_review_bot, pr_review_triggers
from services.pdlc.prove_pr import PullRequestMetadata, WorkflowConfirmationRequiredError
from services.workflow_engine.checks import github as gh_checks

HEAD_SHA = "a" * 40
OTHER_SHA = "b" * 40
BASE_SHA = "c" * 40


def _make_workspace_and_user(db: Any, *, role: str = "editor") -> tuple[Workspace, User]:
    ws = Workspace(id=uuid4(), name=f"rev-ws-{uuid4().hex[:6]}", slug=f"rev-{uuid4().hex[:8]}")
    db.add(ws)
    suffix = uuid4().hex[:8]
    user = User(
        username=f"rev_{suffix}",
        clerk_user_id=f"clerk_rev_{suffix}",
        email=f"rev-{suffix}@example.test",
        name="Reviewer User",
    )
    db.add(user)
    db.flush()
    db.add(WorkspaceMember(workspace_id=ws.id, user_id=user.id, role=role))
    db.commit()
    return ws, user


def _client_for(db: Any, ws: Workspace, user: User | None, *, auth_type: str = "clerk") -> TestClient:
    app = FastAPI()
    app.include_router(reviews_api.router)
    ctx_user = (
        SimpleNamespace(id=user.id, clerk_user_id=user.clerk_user_id, email=user.email, system_role="user")
        if user is not None else None
    )
    ctx = RequestContext(user=ctx_user, workspace_id=ws.id, auth_type=auth_type)
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    app.dependency_overrides[get_db] = lambda: db
    return TestClient(app)


def _seed_def(db: Any, workspace_id: UUID, name: str = "review-pull-request") -> WorkflowDefinition:
    defn = WorkflowDefinition(
        id=uuid4(), workspace_id=workspace_id, name=name, title=name, latest_version=1,
    )
    db.add(defn)
    db.flush()
    return defn


def _seed_run(
    db: Any,
    workspace_id: UUID,
    defn: WorkflowDefinition,
    *,
    started_by: int,
    repo: str = "acme/demo",
    pull: int = 4,
    commit: str = HEAD_SHA,
    branch: str = "main",
    state: str = "finished",
    outcome: str | None = "done",
    started_at: datetime | None = None,
    record: Dict[str, Any] | None = None,
) -> WorkflowRun:
    run = WorkflowRun(
        id=uuid4(),
        workspace_id=workspace_id,
        definition_id=defn.id,
        version=1,
        title="Review a pull request",
        about=f"PR #{pull} in {repo}",
        facts={"repo": repo, "pull": pull, "commit": commit, "branch": branch},
        agents={},
        state=state,
        outcome=outcome,
        started_by=started_by,
        started_at=started_at or datetime.now(timezone.utc),
        record=record or {},
    )
    db.add(run)
    db.flush()
    return run


def test_review_runs_list_metrics_filter_and_workspace_isolation(db_session: Any) -> None:
    ws_a, user_a = _make_workspace_and_user(db_session, role="viewer")
    ws_b, user_b = _make_workspace_and_user(db_session, role="viewer")
    now = datetime.now(timezone.utc)
    findings_json = json.dumps({
        "summary": "Found auth issue",
        "findings": [
            {"path": "app.py", "line": 12, "side": "RIGHT", "severity": "major", "title": "Missing auth", "body": "Add auth"},
            {"path": "app.py", "line": 20, "side": "RIGHT", "severity": "minor", "title": "Edge case", "body": "Handle None"},
        ],
    })
    def_a = _seed_def(db_session, ws_a.id)
    other_def = _seed_def(db_session, ws_a.id, name="prove-pull-request")
    def_b = _seed_def(db_session, ws_b.id)
    run1 = _seed_run(
        db_session, ws_a.id, def_a, started_by=user_a.id, repo="acme/demo", pull=4, started_at=now,
        record={"steps": {
            "review": {"gave": {"summary": "Found auth issue", "findings-json": findings_json, "blocking": True}},
            "post-review": {"gave": {"inline_count": 3, "demoted_count": 1, "resolved_stale_count": 2, "html_url": "https://gh/r1", "event": "COMMENT"}},
            "review-check": {"gave": {"html_url": "https://gh/c1"}},
        }},
    )
    run2 = _seed_run(
        db_session, ws_a.id, def_a, started_by=user_a.id, repo="acme/other", pull=9, state="running", outcome=None,
        started_at=now - timedelta(minutes=5),
        record={"steps": {"review": {"gave": {"findings-json": "{broken-json"}}}},
    )
    _seed_run(db_session, ws_a.id, other_def, started_by=user_a.id, repo="acme/demo", pull=10, started_at=now)
    other_ws_run = _seed_run(db_session, ws_b.id, def_b, started_by=user_b.id, repo="acme/demo", pull=11, started_at=now)
    db_session.commit()

    client = _client_for(db_session, ws_a, user_a)
    resp = client.get("/api/v1/pdlc/reviews/runs?limit=10")
    assert resp.status_code == 200
    body = resp.json()
    assert [it["run_id"] for it in body["runs"]] == [str(run1.id), str(run2.id)]
    assert body["runs"][0]["findings_count"] == 2
    assert body["runs"][0]["blocking"] is True
    assert body["runs"][1]["blocking"] is False
    assert body["runs"][1]["summary"] == ""
    assert body["runs"][1]["event"] == ""
    assert body["metrics"] == {
        "total_reviews": 2,
        "completed_reviews": 1,
        "blocking_reviews": 1,
        "total_inline_comments": 3,
        "total_demoted_comments": 1,
        "inline_anchor_rate": 0.75,
        "total_resolved_stale": 2,
    }

    # SQL repo filter isolates acme/other; 0 comments yields inline_anchor_rate=None
    filtered = client.get("/api/v1/pdlc/reviews/runs?repo=acme/other")
    assert filtered.status_code == 200
    assert [it["run_id"] for it in filtered.json()["runs"]] == [str(run2.id)]
    assert filtered.json()["metrics"]["inline_anchor_rate"] is None

    # Detail endpoint returns parsed findings for complete run and [] for broken/running run
    detail1 = client.get(f"/api/v1/pdlc/reviews/runs/{run1.id}")
    assert detail1.status_code == 200 and len(detail1.json()["findings"]) == 2
    detail2 = client.get(f"/api/v1/pdlc/reviews/runs/{run2.id}")
    assert detail2.status_code == 200 and detail2.json()["findings"] == []

    assert client.get(f"/api/v1/pdlc/reviews/runs/{other_ws_run.id}").status_code == 404
    assert client.get(f"/api/v1/pdlc/reviews/runs/{uuid4()}").status_code == 404
    assert client.get("/api/v1/pdlc/reviews/runs?repo=../evil").status_code == 422


def test_start_review_endpoint_pdlc_gate_rbac_sdk_and_errors(
    db_session: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, editor = _make_workspace_and_user(db_session, role="editor")
    meta = PullRequestMetadata(
        repo="acme/demo", pull=4, commit=HEAD_SHA, branch="main",
        is_fork=False, pr_url="https://github.com/acme/demo/pull/4", authors=("alice",),
    )

    async def _fake_fetch(_ws: UUID, _repo: str, _pull: int) -> PullRequestMetadata:
        return meta

    def _fake_start(db: Any, wid: UUID, **kw: Any) -> WorkflowRun:
        defn = db.query(WorkflowDefinition).filter(WorkflowDefinition.workspace_id == wid, WorkflowDefinition.name == "review-pull-request").first()
        if defn is None:
            defn = _seed_def(db, wid)
        return _seed_run(db, wid, defn, started_by=kw["started_by"], repo=kw["repo"], pull=kw["pull"], commit=kw["commit"], state="running", outcome=None)

    monkeypatch.setattr(reviews_api, "is_pdlc_enabled", lambda _db, _wid: False)
    client = _client_for(db_session, ws, editor)
    assert client.post("/api/v1/pdlc/reviews/start", json={"repo": "acme/demo", "pull": 4}).status_code == 403

    monkeypatch.setattr(reviews_api, "is_pdlc_enabled", lambda _db, _wid: True)
    monkeypatch.setattr(reviews_api, "fetch_pr_metadata", _fake_fetch)
    monkeypatch.setattr(reviews_api, "start_pr_review", _fake_start)

    res_url = client.post("/api/v1/pdlc/reviews/start", json={"pr_url": "https://github.com/acme/demo/pull/4"})
    assert res_url.status_code == 201 and res_url.json()["state"] == "running"
    assert client.post("/api/v1/pdlc/reviews/start", json={"repo": "acme/demo", "pull": 4}).status_code == 201
    assert client.post("/api/v1/pdlc/reviews/start", json={}).status_code == 422
    assert client.post("/api/v1/pdlc/reviews/start", json={"pr_url": "https://evil.example/a/b/pull/1"}).status_code == 422

    def _confirm_err(*_a: Any, **_kw: Any) -> WorkflowRun:
        raise WorkflowConfirmationRequiredError("Needs second person", definition_id=uuid4(), version=1)

    monkeypatch.setattr(reviews_api, "start_pr_review", _confirm_err)
    res_409 = client.post("/api/v1/pdlc/reviews/start", json={"repo": "acme/demo", "pull": 4})
    assert res_409.status_code == 409 and res_409.json()["detail"]["needs_confirmation"] is True

    sdk_client = _client_for(db_session, ws, None, auth_type="api_key")
    assert sdk_client.post("/api/v1/pdlc/reviews/start", json={"repo": "acme/demo", "pull": 4}).status_code == 403


def test_config_and_validate_config_endpoints(db_session: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    ws, viewer = _make_workspace_and_user(db_session, role="viewer")
    seen_params: List[Dict[str, Any]] = []
    gh_reply: Dict[str, Any] = {"success": False, "status_code": 404, "error": "Not Found"}

    class _FakeExec:
        async def execute(self, *, action: str, params: Dict[str, Any], **_kw: Any) -> Dict[str, Any]:
            assert action == "GITHUB_GET_REPOSITORY_CONTENT"
            seen_params.append(dict(params))
            return gh_reply

    @asynccontextmanager
    async def _ctx(_wid: UUID):
        yield _FakeExec()

    monkeypatch.setattr(gh_checks, "_executor", _ctx)
    client = _client_for(db_session, ws, viewer)

    r_def = client.get("/api/v1/pdlc/reviews/config?repo=acme/demo")
    assert r_def.status_code == 200 and r_def.json()["source"] == "default"
    assert "ref" not in seen_params[-1]

    raw_yaml = "enabled: true\nlenses: [correctness, sre]\nmax_comments: 8\nblock_on: blocker\n"
    gh_reply = {"success": True, "data": {"encoding": "base64", "size": len(raw_yaml), "content": base64.b64encode(raw_yaml.encode()).decode()}}
    r_repo = client.get("/api/v1/pdlc/reviews/config?repo=acme/demo")
    assert r_repo.status_code == 200 and r_repo.json()["source"] == "repo" and r_repo.json()["config"]["max_comments"] == 8

    gh_reply = {"success": True, "data": {"encoding": "base64", "size": pr_review_bot.MAX_CONFIG_BYTES + 1, "content": ""}}
    assert client.get("/api/v1/pdlc/reviews/config?repo=acme/demo").status_code == 422

    gh_reply = {"success": True, "data": {"encoding": "base64", "size": 13, "content": base64.b64encode(b"enabled: yes\n").decode()}}
    assert client.get("/api/v1/pdlc/reviews/config?repo=acme/demo").status_code == 422

    assert client.post("/api/v1/pdlc/reviews/validate-config", json={"yaml": raw_yaml}).status_code == 200
    assert client.post("/api/v1/pdlc/reviews/validate-config", json={"config": {"min_severity": "major", "max_comments": 5}}).status_code == 200
    assert client.post("/api/v1/pdlc/reviews/validate-config", json={}).status_code == 422
    assert client.post("/api/v1/pdlc/reviews/validate-config", json={"yaml": raw_yaml, "config": {}}).status_code == 422
    assert client.post("/api/v1/pdlc/reviews/validate-config", json={"yaml": "enabled: yes\n"}).status_code == 422
    assert client.post("/api/v1/pdlc/reviews/validate-config", json={"config": {"check_name": "automatos/approved (main)"}}).status_code == 422
    assert client.post("/api/v1/pdlc/reviews/validate-config", json={"config": {"ignore_paths": ["x" * 70_000]}}).status_code == 422
    assert client.post("/api/v1/pdlc/reviews/validate-config", json={"yaml": "enabled: false\nenabled: true\n"}).status_code == 422

    # Normalized YAML exceeding MAX_CONFIG_BYTES raises ReviewConfigError / returns 422
    big_cfg = pr_review_bot.ReviewBotConfig(ignore_paths=("a" * 700,) * 50)
    with pytest.raises(pr_review_bot.ReviewConfigError):
        pr_review_bot.serialize_review_config(big_cfg)
    assert client.post(
        "/api/v1/pdlc/reviews/validate-config",
        json={"config": {"ignore_paths": ["a" * 700] * 50}},
    ).status_code == 422


def test_non_finite_and_overflow_finding_line_numbers(db_session: Any) -> None:
    _, findings = pr_review_bot.parse_review_findings('{"findings":[{"path":"app.py","title":"Issue","line":1e309}]}')
    assert len(findings) == 1 and findings[0].line == 0

    ws, user = _make_workspace_and_user(db_session, role="viewer")
    defn = _seed_def(db_session, ws.id)
    run = _seed_run(
        db_session, ws.id, defn, started_by=user.id,
        record={"steps": {"review": {"gave": {"findings-json": '{"findings":[{"path":"app.py","title":"Issue","line":1e309}]}'}}}},
    )
    db_session.commit()
    client = _client_for(db_session, ws, user)
    assert client.get("/api/v1/pdlc/reviews/runs").status_code == 200
    detail = client.get(f"/api/v1/pdlc/reviews/runs/{run.id}")
    assert detail.status_code == 200 and detail.json()["findings"][0]["line"] == 0


@pytest.mark.asyncio
async def test_auto_pr_review_actions(db_session: Any) -> None:
    from modules.tools.discovery.handlers_pr_reviews import PR_REVIEW_HANDLERS

    ws, user = _make_workspace_and_user(db_session, role="viewer")
    defn = _seed_def(db_session, ws.id)
    _seed_run(db_session, ws.id, defn, started_by=user.id, repo="acme/demo", pull=7)
    db_session.commit()

    listed = await PR_REVIEW_HANDLERS["platform_list_pr_reviews"](db_session, ws.id, {"repo": "acme/demo", "limit": 5})
    assert listed["success"] is True and len(listed["runs"]) == 1 and listed["metrics"]["total_reviews"] == 1
    bad_repo = await PR_REVIEW_HANDLERS["platform_list_pr_reviews"](db_session, ws.id, {"repo": "../evil"})
    assert bad_repo["success"] is False

    valid = await PR_REVIEW_HANDLERS["platform_validate_pr_review_config"](
        db_session, ws.id, {"yaml": "enabled: true\nmax_comments: 6\n"},
    )
    assert valid["success"] is True and valid["valid"] is True and valid["config"]["max_comments"] == 6
    invalid = await PR_REVIEW_HANDLERS["platform_validate_pr_review_config"](
        db_session, ws.id, {"yaml": "enabled: false\nenabled: true\n"},
    )
    assert invalid["success"] is False and invalid["valid"] is False


@pytest.mark.asyncio
async def test_webhook_triggers_auth_opt_in_fork_draft_dedup_and_enterprise(
    db_session: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws, editor = _make_workspace_and_user(db_session, role="editor")
    _, viewer = _make_workspace_and_user(db_session, role="viewer")
    started: List[Dict[str, Any]] = []
    config_refs_seen: List[str] = []

    pr_data: Dict[str, Any] = {
        "state": "open", "merged": False, "draft": False,
        "head": {"sha": HEAD_SHA, "repo": {"full_name": "acme/demo"}},
        "base": {"ref": "feature-x", "sha": BASE_SHA, "repo": {"full_name": "acme/demo", "default_branch": "main"}},
    }
    base_cfg_yaml = "enabled: true\ntriggers: [mention, reviewer_assigned]\n"
    cfg_resp: Dict[str, Any] = {
        "success": True,
        "data": {"encoding": "base64", "size": len(base_cfg_yaml), "content": base64.b64encode(base_cfg_yaml.encode()).decode()},
    }

    viewer_login_box: Dict[str, str] = {"login": "automatos-bot[bot]"}

    class _FakeExec:
        async def execute(self, *, action: str, params: Dict[str, Any], **_kw: Any) -> Dict[str, Any]:
            if action == "GITHUB_GET_A_PULL_REQUEST":
                return {"success": True, "data": pr_data}
            if action == "GITHUB_GET_REPOSITORY_CONTENT":
                config_refs_seen.append(str(params.get("ref") or ""))
                return cfg_resp
            if action == "GITHUB_LIST_PR_REVIEW_THREADS":
                return {"success": True, "data": {"viewer": {"login": viewer_login_box["login"], "__typename": "User"}}}
            return {"success": False, "error": f"unexpected {action}"}

    @asynccontextmanager
    async def _ctx(_wid: UUID):
        yield _FakeExec()

    runnable_ver: Any = SimpleNamespace(version=1, saved_by=editor.id, confirmed_by=editor.id)

    def _fake_start(db: Any, wid: UUID, def_id: UUID, facts: Dict[str, Any], by: Any) -> WorkflowRun:
        started.append({"facts": facts, "by": by})
        defn = db.query(WorkflowDefinition).filter(WorkflowDefinition.id == def_id).first()
        return _seed_run(db, wid, defn, started_by=by.person, repo=facts["repo"], pull=facts["pull"], commit=facts["commit"], state="running", outcome=None)

    monkeypatch.setattr(gh_checks, "_executor", _ctx)
    monkeypatch.setattr(pr_review_triggers, "checks_to_read", lambda _db, _wid: {})
    monkeypatch.setattr(pr_review_triggers.store, "may_run", lambda _d, _w, _c: runnable_ver)
    monkeypatch.setattr(pr_review_triggers.start, "start", _fake_start)
    monkeypatch.setattr(connector_signals, "allows_autonomous_webhook_triggers", lambda: True)

    def _mention_sig(assoc: str) -> Dict[str, Any]:
        return connector_signals.map_to_signal(
            "github", "issue_comment",
            {
                "action": "created", "repository": {"full_name": "acme/demo"},
                "issue": {"number": 4, "pull_request": {"url": "https://api.github.com/repos/acme/demo/pulls/4"}},
                "comment": {"user": {"login": "alice", "type": "User"}, "author_association": assoc, "body": "@automatos review"},
            },
            delivery_id=f"deliv-m-{assoc}",
        )

    def _rr_sig(login: str, rtype: str) -> Dict[str, Any]:
        return connector_signals.map_to_signal(
            "github", "pull_request",
            {
                "action": "review_requested", "repository": {"full_name": "acme/demo"},
                "pull_request": {"number": 4, "title": "Fix"},
                "requested_reviewer": {"login": login, "type": rtype},
            },
            delivery_id=f"deliv-r-{login}",
        )

    mention_member = _mention_sig("MEMBER")
    rr_bot = _rr_sig("automatos-bot[bot]", "Bot")
    assert mention_member["payload"]["author_association"] == "MEMBER"
    assert rr_bot["payload"]["requested_reviewer_login"] == "automatos-bot[bot]"

    # 1. Skips when workflow not installed
    assert await pr_review_triggers.maybe_route_pr_review_signal(db_session, ws.id, mention_member) is None
    _seed_def(db_session, ws.id)
    db_session.commit()

    # 2. Blocks untrusted external commenter, human review_requested, and unrelated third-party bots
    assert await pr_review_triggers.maybe_route_pr_review_signal(db_session, ws.id, _mention_sig("NONE")) is None
    assert await pr_review_triggers.maybe_route_pr_review_signal(db_session, ws.id, _rr_sig("bob", "User")) is None
    assert await pr_review_triggers.maybe_route_pr_review_signal(db_session, ws.id, _rr_sig("other-review-app[bot]", "Bot")) is None
    assert started == []

    # 3. Blocks enterprise edition unconditionally
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise", raising=False)
    monkeypatch.setattr(connector_signals, "allows_autonomous_webhook_triggers", lambda: False)
    assert await pr_review_triggers.maybe_route_pr_review_signal(db_session, ws.id, mention_member) is None
    monkeypatch.setattr(connector_signals, "allows_autonomous_webhook_triggers", lambda: True)

    # 4. Blocks missing or non-opted-in base-branch config
    cfg_resp = {"success": False, "status_code": 404, "error": "Not Found"}
    assert await pr_review_triggers.maybe_route_pr_review_signal(db_session, ws.id, mention_member) is None
    only_poll = "enabled: true\ntriggers: [poll]\n"
    cfg_resp = {"success": True, "data": {"encoding": "base64", "size": len(only_poll), "content": base64.b64encode(only_poll.encode()).decode()}}
    assert await pr_review_triggers.maybe_route_pr_review_signal(db_session, ws.id, mention_member) is None

    # 5. Blocks draft, fork, and closed PRs
    cfg_resp = {"success": True, "data": {"encoding": "base64", "size": len(base_cfg_yaml), "content": base64.b64encode(base_cfg_yaml.encode()).decode()}}
    pr_data["draft"] = True
    assert await pr_review_triggers.maybe_route_pr_review_signal(db_session, ws.id, mention_member) is None
    pr_data["draft"] = False
    pr_data["head"]["repo"]["full_name"] = "fork/demo"
    assert await pr_review_triggers.maybe_route_pr_review_signal(db_session, ws.id, mention_member) is None
    pr_data["head"]["repo"]["full_name"] = "acme/demo"
    pr_data["state"] = "closed"
    assert await pr_review_triggers.maybe_route_pr_review_signal(db_session, ws.id, mention_member) is None
    pr_data["state"] = "open"

    # 6. Blocks unauthorized starter (viewer cannot execute, None never falls back to 1)
    runnable_ver = SimpleNamespace(version=1, saved_by=None, confirmed_by=None)
    assert await pr_review_triggers.maybe_route_pr_review_signal(db_session, ws.id, mention_member) is None
    runnable_ver = SimpleNamespace(version=1, saved_by=viewer.id, confirmed_by=viewer.id)
    assert await pr_review_triggers.maybe_route_pr_review_signal(db_session, ws.id, mention_member) is None

    # 7. Reads config strictly from default_branch ("main", NEVER "feature-x"/BASE_SHA/HEAD_SHA) & dedups paused/running
    runnable_ver = SimpleNamespace(version=1, saved_by=editor.id, confirmed_by=editor.id)
    run_id = await pr_review_triggers.maybe_route_pr_review_signal(db_session, ws.id, mention_member)
    assert run_id is not None and len(started) == 1
    assert "main" in config_refs_seen and "feature-x" not in config_refs_seen
    assert BASE_SHA not in config_refs_seen and HEAD_SHA not in config_refs_seen
    db_session.commit()

    # Negative check: non-default contributor branch config cannot authorize when default branch returns 404
    cfg_resp = {"success": False, "status_code": 404, "error": "Not Found"}
    config_refs_seen.clear()
    assert await pr_review_triggers.maybe_route_pr_review_signal(db_session, ws.id, rr_bot) is None
    assert config_refs_seen == ["main"]
    cfg_resp = {"success": True, "data": {"encoding": "base64", "size": len(base_cfg_yaml), "content": base64.b64encode(base_cfg_yaml.encode()).decode()}}

    dup_id = await pr_review_triggers.maybe_route_pr_review_signal(db_session, ws.id, rr_bot)
    assert dup_id == run_id and len(started) == 1

    run_row = db_session.query(WorkflowRun).filter(WorkflowRun.id == run_id).first()
    run_row.state = "paused"
    db_session.commit()
    assert await pr_review_triggers.maybe_route_pr_review_signal(db_session, ws.id, rr_bot) == run_id
    assert len(started) == 1


@pytest.mark.asyncio
async def test_handle_process_webhook_job_runs_trigger_post_commit_non_fatally(
    db_session: Any, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from core.models.credentials import Credential, CredentialType

    ws, _ = _make_workspace_and_user(db_session, role="editor")
    ctype = CredentialType(name=f"gh_test_{uuid4().hex[:8]}", display_name="GitHub Test", schema_definition=[])
    db_session.add(ctype)
    db_session.flush()
    cred = Credential(name="gh-conn", workspace_id=ws.id, credential_type_id=ctype.id, encrypted_data="{}")
    db_session.add(cred)
    db_session.flush()
    ev_id = uuid4()
    db_session.add(ConnectorWebhookEvent(
        id=ev_id, workspace_id=ws.id, connection_id=cred.id, provider="github",
        event_type="issue_comment", delivery_id=f"deliv-err-{uuid4().hex[:6]}",
        payload_json={
            "action": "created", "repository": {"full_name": "acme/demo"},
            "issue": {"number": 4, "pull_request": {"url": "https://api.github.com/repos/acme/demo/pulls/4"}},
            "comment": {"user": {"login": "alice", "type": "User"}, "author_association": "MEMBER", "body": "@automatos review"},
        },
    ))
    db_session.commit()

    monkeypatch.setattr(connector_signals, "allows_autonomous_webhook_triggers", lambda: True)
    monkeypatch.setattr(connector_signals, "create_triage_ticket_for_signal", lambda _d, _w, _s: 99)
    monkeypatch.setattr(connector_signals, "_run_job_sync", lambda _j: connector_signals.process_webhook_event_sync(db_session, str(ev_id)))

    seen_db_arg: List[Any] = []

    async def _boom(db_arg: Any, _wid: Any, _sig: Any) -> Any:
        seen_db_arg.append(db_arg)
        raise RuntimeError("transient GitHub 502")

    monkeypatch.setattr(pr_review_triggers, "maybe_route_pr_review_signal", _boom)
    res = await connector_signals.handle_process_webhook_job(SimpleNamespace(payload={"event_id": str(ev_id)}))
    row = db_session.query(ConnectorWebhookEvent).filter(ConnectorWebhookEvent.id == ev_id).first()
    assert row.status == STATUS_PROCESSED
    assert res["processed"] is True and res["ticket_id"] == 99 and res["review_run_id"] is None
    assert seen_db_arg == [None]
