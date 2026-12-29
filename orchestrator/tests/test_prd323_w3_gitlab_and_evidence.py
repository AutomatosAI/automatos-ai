"""PRD-323 Wave 3 tests: GitLab MR parity + PRD-313 Evidence Plane attestation."""
from __future__ import annotations

import base64
import json
from contextlib import asynccontextmanager
from typing import Any, Dict, List
from unittest.mock import patch
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.models.workspaces import Workspace
from core.models.workflow_definitions import FINISHED, WorkflowDefinition, WorkflowRun
from core.workspaces import audit_signing
from services.native_gitlab import (
    GitLabConfigError,
    NativeGitLabClient,
    parse_gitlab_mr_url,
    validate_discussion_id,
    validate_gitlab_project_path,
    validate_gitlab_server,
)
from services.pdlc.pr_review_bot import (
    ReviewBotConfig,
    ReviewFinding,
    compute_finding_fingerprint,
    compute_review_verdict,
    format_fingerprint_marker,
)
from services.pdlc.pr_review_runner import REVIEW_MR_WORKFLOW_NAME, REVIEW_PR_WORKFLOW_NAME, review_pr_workflow_yaml
from services.pdlc.review_attestation import (
    ATTESTATION_ACTION,
    ATTESTATION_SCHEMA,
    build_review_attestation,
    get_review_attestation,
    record_review_attestation,
    verify_attestation_digest,
)
from services.workflow_engine.checks.base import Call, CheckFailed
from services.workflow_engine.checks.catalogue import CATALOGUE
from services.workflow_engine.checks import gitlab_review

SHA_HEAD = "a" * 40
SHA_BASE = "b" * 40
SHA_START = "c" * 40
SAMPLE_DIFF = (
    "--- app/main.py (modified)\n"
    "@@ -10,3 +10,5 @@ def handler():\n"
    "     x = 1\n"
    "+    eval(user_input)\n"
    "+    return x\n"
)


# ---------------------------------------------------------------------------
# 1. Native GitLab validation & SSRF / URL hardening
# ---------------------------------------------------------------------------


def test_gitlab_validators_enforce_https_and_safe_paths() -> None:
    assert validate_gitlab_server(None) == "https://gitlab.com"
    assert validate_gitlab_server("https://GITLAB.EXAMPLE.COM/") == "https://gitlab.example.com"
    assert validate_gitlab_project_path("acme/platform/payments") == "acme/platform/payments"
    parsed = parse_gitlab_mr_url("https://gitlab.example.com/acme/sub/payments/-/merge_requests/42")
    assert parsed.server == "https://gitlab.example.com"
    assert parsed.project_path == "acme/sub/payments"
    assert parsed.mr_iid == 42

    for bad_server in (
        "http://gitlab.com", "https://user:pass@gitlab.com", "https://gitlab.com?x=1",
        "https://gitlab.com/../evil", "https://gitlab.example.com:99999", "https://gitlab.com/a;param",
    ):
        with pytest.raises(GitLabConfigError):
            validate_gitlab_server(bad_server)
    for bad_path in ("single", "a/../b", "a/b/c/d/e/f/g", "a/bad path"):
        with pytest.raises(GitLabConfigError):
            validate_gitlab_project_path(bad_path)
    with pytest.raises(GitLabConfigError):
        parse_gitlab_mr_url("https://github.com/acme/demo/pull/4")
    with pytest.raises(GitLabConfigError):
        validate_discussion_id("../evil")


@pytest.mark.asyncio
async def test_gitlab_pinned_client_blocks_ssrf_and_redirects() -> None:
    dummy_tok = "dummy-gl-tok"
    for blocked in ("https://127.0.0.1", "https://169.254.169.254"):
        client = NativeGitLabClient(token=dummy_tok, server=blocked)
        with pytest.raises(GitLabConfigError, match="SSRF"):
            await client.get_current_user()

    redir_http = httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(302, headers={"Location": "https://evil.test"})))
    redir_client = NativeGitLabClient(token=dummy_tok, server="https://gitlab.com", client=redir_http)
    with pytest.raises(GitLabConfigError, match="redirect"):
        await redir_client.get_current_user()


def test_gitlab_credential_lookup_resolves_seeded_gitlab_api(db_session) -> None:
    from core.credentials.encryption import get_encryption_service
    from core.models.credentials import Credential, CredentialType
    from services.native_gitlab import _resolve_gitlab_credential_sync

    ws = Workspace(id=uuid4(), name="GL Cred WS", slug=f"glc-{uuid4().hex[:8]}")
    db_session.add(ws)
    ct = db_session.query(CredentialType).filter(CredentialType.name == "gitlab_api").first()
    if ct is None:
        ct = CredentialType(name="gitlab_api", display_name="GitLab", category="development", schema_definition=[])
        db_session.add(ct)
    db_session.flush()
    expected_tok = "glpat-" + "0" * 20
    enc = get_encryption_service().encrypt(json.dumps({"access_token": expected_tok, "server": "https://gitlab.example.com/"}))
    db_session.add(Credential(workspace_id=ws.id, credential_type_id=ct.id, name="GL Prod", encrypted_data=enc, is_active=True))
    db_session.commit()

    with patch("core.database.database.SessionLocal", return_value=db_session):
        orig_close = db_session.close
        db_session.close = lambda: None  # type: ignore[method-assign]
        try:
            token, server = _resolve_gitlab_credential_sync(ws.id)
        finally:
            db_session.close = orig_close  # type: ignore[method-assign]
    assert token == expected_tok and server == "https://gitlab.example.com"


def test_unsigned_attestation_is_not_marked_verified(db_session, monkeypatch) -> None:
    ws = Workspace(id=uuid4(), name="Unsigned WS", slug=f"uns-{uuid4().hex[:8]}")
    db_session.add(ws)
    db_session.commit()
    monkeypatch.setattr("config.config.AUDIT_SIGNING_KEY", "")
    audit_signing._signs.cache_clear()
    audit_signing._key.cache_clear()

    run_id = uuid4()
    att = build_review_attestation(
        forge="github", repo="acme/demo", pull=3, commit=SHA_HEAD, branch="main", run_id=str(run_id),
        diff_text=SAMPLE_DIFF, config=ReviewBotConfig(), verdict=compute_review_verdict([], block_on="none"),
        findings=[], inline_count=0, demoted_count=0,
    )
    record_review_attestation(db_session, ws.id, att)
    fetched = get_review_attestation(db_session, ws.id, run_id)
    assert fetched is not None
    assert fetched["digest_valid"] is True
    assert fetched["signature_status"] == audit_signing.NOT_SIGNED
    assert fetched["verified"] is False


@pytest.mark.asyncio
async def test_gitlab_commit_status_refuses_reserved_approved_prefix() -> None:
    client = NativeGitLabClient(token="glpat-secret", server="https://gitlab.com")
    with pytest.raises(GitLabConfigError, match="automatos/approved"):
        await client.set_commit_status(
            "acme/demo", SHA_HEAD, state="success", name="automatos/approved (main)", description="spoof",
        )
    with pytest.raises(GitLabConfigError):
        await client.set_commit_status(
            "acme/demo", SHA_HEAD, state="bogus", name="automatos/pr-review", description="bad state",
        )


# ---------------------------------------------------------------------------
# 2. PRD-313 Evidence Plane attestation (signed & tamper detection)
# ---------------------------------------------------------------------------


def test_review_attestation_signed_write_verify_and_tamper_detection(db_session, monkeypatch) -> None:
    ws = Workspace(id=uuid4(), name="Attest WS", slug=f"attest-{uuid4().hex[:8]}")
    other_ws = Workspace(id=uuid4(), name="Other WS", slug=f"other-{uuid4().hex[:8]}")
    db_session.add_all([ws, other_ws])
    db_session.commit()

    monkeypatch.setattr("config.config.AUDIT_SIGNING_KEY", "k" * 48)
    audit_signing._signs.cache_clear()
    audit_signing._key.cache_clear()

    cfg = ReviewBotConfig(block_on="blocker", auto_resolve=True)
    findings = [
        ReviewFinding(
            path="app/main.py",
            line=11,
            side="RIGHT",
            severity="blocker",
            title="RCE via eval",
            body="Do not eval",
            fingerprint=compute_finding_fingerprint("app/main.py", "RCE via eval", "RIGHT"),
        ),
    ]
    verdict = compute_review_verdict(findings, block_on=cfg.block_on, summary="Found blocker")
    run_id = uuid4()
    att = build_review_attestation(
        forge="github",
        repo="acme/payments",
        pull=7,
        commit=SHA_HEAD,
        branch="main",
        run_id=str(run_id),
        diff_text=SAMPLE_DIFF,
        config=cfg,
        verdict=verdict,
        findings=findings,
        inline_count=1,
        demoted_count=0,
        resolved_thread_ids=["PRRT_1", "PRRT_2", "PRRT_1"],
        review_id="9901",
        review_url="https://github.com/acme/payments/pull/7#pullrequestreview-9901",
        telemetry={"model": "qwen/qwen4-35b-a3b", "provider": "openrouter", "prompt_tokens": 1200, "completion_tokens": 250, "cost_usd": 0.0012},
    )
    assert att["schema_version"] == ATTESTATION_SCHEMA
    assert att["resolved_thread_ids"] == ["PRRT_1", "PRRT_2"]
    assert att["verdict"]["inline_anchor_rate"] == 1.0
    assert verify_attestation_digest(att) is True

    # Tampering with any field breaks digest verification
    tampered = {**att, "verdict": {**att["verdict"], "blocking": False}}
    assert verify_attestation_digest(tampered) is False

    recorded = record_review_attestation(db_session, ws.id, att)
    assert recorded is not None
    event_id, digest = recorded
    assert digest == att["attestation_sha256"]

    fetched = get_review_attestation(db_session, ws.id, run_id)
    assert fetched is not None
    assert fetched["event_id"] == event_id
    assert fetched["action"] == ATTESTATION_ACTION
    assert fetched["signature_present"] is True
    assert fetched["signature_status"] == audit_signing.INTACT
    assert fetched["digest_valid"] is True
    assert fetched["verified"] is True
    assert fetched["attestation"]["diff_sha256"] == att["diff_sha256"]
    assert fetched["attestation"]["telemetry"]["model"] == "qwen/qwen4-35b-a3b"

    # Strict cross-workspace isolation
    assert get_review_attestation(db_session, other_ws.id, run_id) is None


# ---------------------------------------------------------------------------
# 3. GitLab MR checks end-to-end (diff, inline discussions, stale resolve, status)
# ---------------------------------------------------------------------------


def test_gitlab_catalogue_and_bundled_workflow_registered(db_session) -> None:
    from sqlalchemy import text
    from core.models.core import Agent, User
    from services.pdlc.pr_review_runner import start_pr_review

    for name in ("gitlab.mr-diff", "gitlab.post-review", "gitlab.resolve-discussion", "gitlab.review-check"):
        assert name in CATALOGUE
    yml = review_pr_workflow_yaml("gitlab")
    assert REVIEW_MR_WORKFLOW_NAME in yml and "gitlab.mr-diff" in yml and "gitlab.post-review" in yml
    assert REVIEW_PR_WORKFLOW_NAME in review_pr_workflow_yaml("github")

    ws = Workspace(id=uuid4(), name="GL WF WS", slug=f"glwf-{uuid4().hex[:8]}")
    user = User(username=f"gl-{uuid4().hex[:6]}", email=f"gl-{uuid4().hex[:6]}@ex.test", is_active=True)
    db_session.add_all([ws, user])
    db_session.flush()
    db_session.add(Agent(name="Reviewer", agent_type="custom", status="active", workspace_id=ws.id, configuration={}))
    db_session.execute(
        text("INSERT INTO workspace_members (workspace_id, user_id, role, is_active) VALUES (:ws, :uid, 'owner', true)"),
        {"ws": str(ws.id), "uid": user.id},
    )
    db_session.commit()
    run = start_pr_review(
        db_session, ws.id, repo="acme/platform/payments", pull=12, commit=SHA_HEAD,
        branch="main", started_by=user.id, created_by="test", forge="gitlab",
    )
    assert run.facts["repo"] == "acme/platform/payments" and run.facts["pull"] == 12


def _make_gitlab_mock_transport(
    calls: List[tuple[str, str, Any]], stale_fp: str, spoof_fp: str,
) -> httpx.MockTransport:
    get_routes: Dict[str, Any] = {
        "/api/v4/user": (200, {"username": "automatos-bot"}),
        "/merge_requests/12": (200, {
            "iid": 12, "sha": SHA_HEAD, "target_branch": "main",
            "web_url": "https://gitlab.com/acme/payments/-/merge_requests/12",
            "diff_refs": {"base_sha": SHA_BASE, "start_sha": SHA_START, "head_sha": SHA_HEAD},
        }),
        "/merge_requests/12/diffs": (200, [
            {"old_path": "app/main.py", "new_path": "app/main.py", "diff": "@@ -10,3 +10,5 @@ def handler():\n     x = 1\n+    eval(user_input)\n+    return x\n"},
        ]),
        "/repository/files/.automatos-review.yaml": (200, {
            "encoding": "base64",
            "content": base64.b64encode(b"enabled: true\nauto_resolve: true\nmin_severity: minor\nblock_on: blocker\n").decode(),
        }),
        "/repository/files/AGENTS.md": (200, {
            "encoding": "base64",
            "content": base64.b64encode(b"Never call eval on untrusted input.\n").decode(),
        }),
        "/repository/files/CLAUDE.md": (404, {"message": "404 File Not Found"}),
        "/merge_requests/12/discussions": (200, [
            {
                "id": "1111222233334444",
                "notes": [{"resolvable": True, "resolved": False, "author": {"username": "automatos-bot"}, "body": f"Stale {format_fingerprint_marker(stale_fp)}"}],
            },
            {
                "id": "5555666677778888",
                "notes": [{"resolvable": True, "resolved": False, "author": {"username": "human-spoof"}, "body": f"Spoof {format_fingerprint_marker(spoof_fp)}"}],
            },
        ]),
    }
    post_routes: Dict[str, Any] = {
        "/merge_requests/12/discussions": (201, {"id": "abcdef0123456789"}),
        "/merge_requests/12/notes": (201, {"id": 7788}),
        f"/statuses/{SHA_HEAD}": (201, {"id": 501, "target_url": "https://gitlab.com/acme/payments/-/merge_requests/12"}),
    }

    def handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        body = json.loads(req.content.decode()) if req.content else None
        calls.append((req.method, path, body))
        if req.method == "PUT" and "/discussions/1111222233334444" in path:
            return httpx.Response(200, json={"id": "1111222233334444"})
        table = get_routes if req.method == "GET" else post_routes if req.method == "POST" else {}
        for suffix, (code, payload) in table.items():
            if path.endswith(suffix):
                return httpx.Response(code, json=payload)
        return httpx.Response(404, json={"message": f"unexpected {req.method} {path}"})

    return httpx.MockTransport(handler)


@pytest.mark.asyncio
async def test_gitlab_mr_diff_post_review_auto_resolve_and_status() -> None:
    stale_fp = compute_finding_fingerprint("app/main.py", "Old bug", "RIGHT")
    spoof_fp = compute_finding_fingerprint("app/main.py", "Spoofed", "RIGHT")
    calls: List[tuple[str, str, Any]] = []
    mock_http = httpx.Client(transport=_make_gitlab_mock_transport(calls, stale_fp, spoof_fp))
    fake_client = NativeGitLabClient(token="glpat-test", server="https://gitlab.com", client=mock_http)

    @asynccontextmanager
    async def _fake_ctx(_ws):
        yield fake_client

    ws_id = uuid4()
    run_id = uuid4()
    recorded_atts: List[Dict[str, Any]] = []

    def _capture_att(_ws, att):
        recorded_atts.append(dict(att))
        return ("evt-gl-1", att["attestation_sha256"])

    with (
        patch.object(gitlab_review, "_gitlab_client", _fake_ctx),
        patch.object(gitlab_review, "record_review_attestation_best_effort", _capture_att),
    ):
        diff_ans = await gitlab_review.do_mr_diff(
            Call(workspace_id=ws_id, run_id=run_id, step="mr-diff", inputs={"repo": "acme/payments", "pull": 12, "commit": SHA_HEAD}),
        )
        assert "[R:11]" in diff_ans["annotated_diff"]
        assert "Never call eval" in diff_ans["standards"]
        assert len(diff_ans["diff_sha256"]) == 64

        # Commit-pinning TOCTOU guard: mismatched commit fails closed
        with pytest.raises(CheckFailed, match="drifted"):
            await gitlab_review.do_mr_diff(
                Call(workspace_id=ws_id, run_id=run_id, step="mr-diff", inputs={"repo": "acme/payments", "pull": 12, "commit": "f" * 40}),
            )

        findings_payload = json.dumps({
            "summary": "Found eval RCE.",
            "findings": [
                {"path": "app/main.py", "line": 11, "side": "RIGHT", "severity": "blocker", "title": "Eval RCE", "body": "Avoid eval"},
            ],
        })
        post_ans = await gitlab_review.do_gitlab_post_review(
            Call(
                workspace_id=ws_id, run_id=run_id, step="post-review",
                inputs={
                    "repo": "acme/payments", "pull": 12, "commit": SHA_HEAD, "branch": "main",
                    "event": "COMMENT", "summary": "Found eval RCE.", "findings_json": findings_payload,
                    "diff": diff_ans["diff"],
                },
            ),
        )
        assert post_ans["inline_count"] == 1
        assert post_ans["demoted_count"] == 0
        assert post_ans["resolved_stale_count"] == 1
        assert post_ans["attestation_event_id"] == "evt-gl-1"
        # Canonical diff_sha256 matches between mr-diff (unfenced) and post-review (unwrapped fence)
        assert post_ans["diff_sha256"] == diff_ans["diff_sha256"]
        assert len(recorded_atts) == 1
        assert recorded_atts[0]["forge"] == "gitlab"
        assert recorded_atts[0]["resolved_thread_ids"] == ["1111222233334444"]
        # Human spoof discussion 5555666677778888 MUST NOT have been resolved
        put_paths = [p for m, p, _ in calls if m == "PUT"]
        assert any("1111222233334444" in p for p in put_paths)
        assert not any("5555666677778888" in p for p in put_paths)
        # Verify GitLab inline discussion position payload
        disc_posts = [b for m, p, b in calls if m == "POST" and p.endswith("/discussions")]
        assert len(disc_posts) == 1
        assert disc_posts[0]["position"]["new_line"] == 11
        assert disc_posts[0]["position"]["head_sha"] == SHA_HEAD

        # Verify gitlab.review-check posts status & refuses automatos/approved*
        chk = await gitlab_review.do_gitlab_review_check(
            Call(
                workspace_id=ws_id, run_id=run_id, step="review-check",
                inputs={
                    "repo": "acme/payments", "commit": SHA_HEAD, "branch": "main",
                    "check_name": "automatos/pr-review", "conclusion": "failure",
                    "title": "Blocker found", "summary": "Found eval RCE.",
                },
            ),
        )
        assert chk["status_id"] == 501 and chk["conclusion"] == "failure"
        with pytest.raises(CheckFailed, match="automatos/approved"):
            await gitlab_review.do_gitlab_review_check(
                Call(
                    workspace_id=ws_id, run_id=run_id, step="review-check",
                    inputs={
                        "repo": "acme/payments", "commit": SHA_HEAD, "branch": "main",
                        "check_name": "automatos/approved (main)", "conclusion": "success",
                        "title": "Spoof", "summary": "Spoof",
                    },
                ),
            )


# ---------------------------------------------------------------------------
# 4. Wave 3 API route & Auto tool parity
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_attestation_api_route_and_auto_tool(db_session, monkeypatch) -> None:
    from fastapi import FastAPI
    from api.pdlc_reviews import router as reviews_router
    from modules.tools.discovery.handlers_pr_reviews import PR_REVIEW_HANDLERS

    from core.models.core import User

    ws = Workspace(id=uuid4(), name="Route WS", slug=f"rt-{uuid4().hex[:8]}")
    user = User(username=f"rt-{uuid4().hex[:6]}", email=f"rt-{uuid4().hex[:6]}@ex.test", is_active=True)
    db_session.add_all([ws, user])
    db_session.flush()
    defn = WorkflowDefinition(
        id=uuid4(), workspace_id=ws.id, name=REVIEW_MR_WORKFLOW_NAME, title="Review Merge Request", latest_version=1,
    )
    db_session.add(defn)
    db_session.flush()
    run = WorkflowRun(
        id=uuid4(), workspace_id=ws.id, definition_id=defn.id, version=1,
        title="Review Merge Request", about="MR !12",
        state=FINISHED, outcome="Finished", started_by=user.id,
        facts={"repo": "acme/payments", "pull": 12, "commit": SHA_HEAD, "branch": "main"},
        record={"steps": {"post-review": {"gave": {"inline_count": 1, "demoted_count": 0, "resolved_stale_count": 1, "attestation_event_id": "evt-1", "diff_sha256": "d" * 64}}}},
    )
    db_session.add(run)
    db_session.commit()

    monkeypatch.setattr("config.config.AUDIT_SIGNING_KEY", "s" * 48)
    audit_signing._signs.cache_clear()
    audit_signing._key.cache_clear()

    cfg = ReviewBotConfig()
    att = build_review_attestation(
        forge="gitlab", repo="acme/payments", pull=12, commit=SHA_HEAD, branch="main",
        run_id=str(run.id), diff_text=SAMPLE_DIFF, config=cfg,
        verdict=compute_review_verdict([], block_on="none"), findings=[],
        inline_count=1, demoted_count=0, resolved_thread_ids=["1111222233334444"],
    )
    record_review_attestation(db_session, ws.id, att)

    # Auto read-only tool
    tool_res = await PR_REVIEW_HANDLERS["platform_get_pr_review_attestation"](db_session, ws.id, {"run_id": str(run.id)})
    assert tool_res["success"] is True and tool_res["verified"] is True
    assert tool_res["attestation"]["forge"] == "gitlab"
    bad_tool = await PR_REVIEW_HANDLERS["platform_get_pr_review_attestation"](db_session, ws.id, {"run_id": "not-a-uuid"})
    assert bad_tool["success"] is False

    # HTTP route GET /api/v1/pdlc/reviews/runs/{run_id}/attestation
    app = FastAPI()
    app.include_router(reviews_router)
    ctx = RequestContext(user=None, workspace_id=ws.id, auth_type="session")
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    for route in reviews_router.routes:
        for dep in getattr(route, "dependencies", ()):
            app.dependency_overrides[dep.dependency] = lambda: None

    class _NoClose:
        def __init__(self, sess):
            self._s = sess
        def __enter__(self):
            return self._s
        def __exit__(self, *_a):
            return False

    with patch("api.pdlc_reviews._open_route_db", return_value=_NoClose(db_session)):
        client = TestClient(app)
        resp = client.get(f"/api/v1/pdlc/reviews/runs/{run.id}/attestation")
        assert resp.status_code == 200
        body = resp.json()
        assert body["verified"] is True
        assert body["signature_status"] == audit_signing.INTACT
        assert body["attestation"]["attestation_sha256"] == att["attestation_sha256"]
        assert client.get(f"/api/v1/pdlc/reviews/runs/{uuid4()}/attestation").status_code == 404
