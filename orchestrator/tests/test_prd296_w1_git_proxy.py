"""PRD-296 Wave 1 (S1.1 + S1.2): Zero-Token Git Branch-Guard Proxy & workspace_git bridge."""

from __future__ import annotations

import base64
import gzip
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest
import sqlalchemy as sa
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import api.git_proxy as git_proxy_api
import services.git_proxy.proxy as git_proxy_svc
import services.git_proxy.workspace_git_bridge as wg_bridge
from core.database.database import get_db
from core.models.sandbox_git_grants import SandboxGitGrant
from services.git_proxy.grants import (
    GitGrantAuthError,
    GitGrantError,
    issue_git_grant,
    revoke_git_grant,
    revoke_session_grants,
    validate_branch_prefix,
    validate_proxy_base_url,
    verify_git_grant,
)
from services.git_proxy.pktline import (
    ZERO_OID,
    PayloadTooLargeError,
    PktLineError,
    RefUpdateViolation,
    filter_receive_pack_refs,
    parse_and_validate_receive_pack,
)

OID_A = "a" * 40
OID_B = "b" * 40
OID_C = "c" * 40


def _pkt(payload: bytes) -> bytes:
    return f"{len(payload) + 4:04x}".encode("ascii") + payload


def _receive_pack_body(lines: list[bytes], pack_tail: bytes = b"PACK\x00\x00\x00\x02") -> bytes:
    return b"".join(_pkt(line) for line in lines) + b"0000" + pack_tail


def _sqlite_session():
    engine = sa.create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SandboxGitGrant.__table__.create(engine, checkfirst=True)
    return sessionmaker(bind=engine)


def test_proxy_base_url_enforces_tls_off_loopback():
    assert validate_proxy_base_url("https://git-proxy.internal:8443/") == "https://git-proxy.internal:8443"
    assert validate_proxy_base_url("http://127.0.0.1:8000") == "http://127.0.0.1:8000"
    assert validate_proxy_base_url("http://localhost:8000") == "http://localhost:8000"
    with pytest.raises(GitGrantError):
        validate_proxy_base_url("http://git-proxy.internal:8443")
    with pytest.raises(GitGrantError):
        validate_proxy_base_url("http://10.0.0.5:8000")
    with pytest.raises(GitGrantError):
        validate_proxy_base_url("https://user:pass@git-proxy.internal")


def test_branch_prefix_is_task_bound_and_delimiter_terminated():
    assert validate_branch_prefix("42") == "automatos/task-42-"
    assert validate_branch_prefix("42", "automatos/task-42/fix-") == "automatos/task-42/fix-"
    for bad in ("automatos/", "automatos/task-42", "automatos/task-43-", "main", "automatos/task-42/../main/"):
        with pytest.raises(GitGrantError):
            validate_branch_prefix("42", bad)


def test_grant_issue_verify_scope_and_revocation():
    session_factory = _sqlite_session()
    ws_id = uuid4()
    with session_factory() as db:
        issued = issue_git_grant(
            db,
            workspace_id=ws_id,
            task_id="4",
            credential_id=7,
            repo="acme/demo.git",
            proxy_base_url="https://git-proxy:8443",
            session_id="sess-1",
            bound_source_ip="10.244.1.9",
        )
        assert issued.token.startswith("gtok_")
        assert issued.repo == "acme/demo"
        assert issued.allowed_branch_prefix == "automatos/task-4-"
        row = db.query(SandboxGitGrant).first()
        assert row is not None and row.token_hash != issued.token

        verified = verify_git_grant(
            db, grant_id=issued.grant_id, raw_token=issued.token, repo="acme/demo", require_write=True, source_ip="10.244.1.9",
        )
        assert verified.id == row.id

        with pytest.raises(GitGrantAuthError):
            verify_git_grant(db, grant_id=issued.grant_id, raw_token="gtok_wrong", repo="acme/demo", source_ip="10.244.1.9")
        with pytest.raises(GitGrantAuthError):
            verify_git_grant(db, grant_id=issued.grant_id, raw_token=issued.token, repo="acme/other", source_ip="10.244.1.9")
        with pytest.raises(GitGrantAuthError):
            verify_git_grant(db, grant_id=issued.grant_id, raw_token=issued.token, repo="acme/demo", source_ip="10.244.1.99")
        with pytest.raises(GitGrantAuthError):
            verify_git_grant(
                db, grant_id=issued.grant_id, raw_token=issued.token, repo="acme/demo",
                source_ip="10.244.1.9", now=datetime.now(timezone.utc) + timedelta(hours=2),
            )

        assert revoke_session_grants(db, "sess-1") == 1
        with pytest.raises(GitGrantAuthError):
            verify_git_grant(db, grant_id=issued.grant_id, raw_token=issued.token, repo="acme/demo", source_ip="10.244.1.9")
        assert revoke_git_grant(db, issued.grant_id) is False


def test_pktline_guard_allows_task_prefix_shallow_force_and_gzip():
    raw = _receive_pack_body([
        f"shallow {OID_C}\n".encode(),
        f"{OID_A} {OID_B} refs/heads/automatos/task-4-fix\x00report-status\n".encode(),
    ])
    gz = gzip.compress(raw)
    inspected = parse_and_validate_receive_pack(
        gz, allowed_branch_prefix="automatos/task-4-", content_encoding="gzip",
    )
    assert inspected.shallow_oids == (OID_C,)
    assert len(inspected.updates) == 1
    assert inspected.updates[0].refname == "refs/heads/automatos/task-4-fix"
    assert inspected.decoded_body == raw


@pytest.mark.parametrize("bad_ref", [
    "refs/heads/main",
    "refs/heads/master",
    "refs/heads/release/v1",
    "refs/tags/v1.0.0",
    "refs/notes/commits",
    "refs/heads/automatos/task-42-hijack",
    "refs/heads/automatos/task-4-",
])
def test_pktline_guard_refuses_non_prefix_refs(bad_ref):
    raw = _receive_pack_body([f"{ZERO_OID} {OID_B} {bad_ref}\x00report-status\n".encode()])
    with pytest.raises(RefUpdateViolation):
        parse_and_validate_receive_pack(raw, allowed_branch_prefix="automatos/task-4-")


def test_pktline_guard_refuses_delete_mixed_batch_and_gzip_bomb():
    delete_body = _receive_pack_body([f"{OID_A} {ZERO_OID} refs/heads/automatos/task-4-fix\x00report-status\n".encode()])
    with pytest.raises(RefUpdateViolation):
        parse_and_validate_receive_pack(delete_body, allowed_branch_prefix="automatos/task-4-", allow_delete=False)

    mixed = _receive_pack_body([
        f"{ZERO_OID} {OID_B} refs/heads/automatos/task-4-ok\x00report-status\n".encode(),
        f"{OID_A} {OID_B} refs/heads/main\n".encode(),
    ])
    with pytest.raises(RefUpdateViolation):
        parse_and_validate_receive_pack(mixed, allowed_branch_prefix="automatos/task-4-")

    bomb = gzip.compress(b"A" * (512 * 1024))
    with pytest.raises(PayloadTooLargeError):
        parse_and_validate_receive_pack(bomb, allowed_branch_prefix="automatos/task-4-", content_encoding="gzip", max_body_bytes=64 * 1024)

    with pytest.raises(PktLineError):
        parse_and_validate_receive_pack(b"zzzz0000", allowed_branch_prefix="automatos/task-4-")


def test_filter_receive_pack_refs_hides_unrelated_branches_and_keeps_caps():
    adv = (
        _pkt(b"# service=git-receive-pack\n")
        + b"0000"
        + _pkt(f"{OID_A} refs/heads/secret-branch\x00report-status side-band-64k\n".encode())
        + _pkt(f"{OID_B} refs/heads/main\n".encode())
        + _pkt(f"{OID_C} refs/heads/automatos/task-4-work\n".encode())
        + b"0000"
    )
    filtered = filter_receive_pack_refs(adv, allowed_branch_prefix="automatos/task-4-")
    assert b"secret-branch" not in filtered
    assert b"refs/heads/main" in filtered
    assert b"refs/heads/automatos/task-4-work" in filtered
    assert b"report-status side-band-64k" in filtered


def test_git_proxy_api_endpoints_enforce_branch_guard_headers_and_audit(monkeypatch):
    session_factory = _sqlite_session()
    ws_id = uuid4()
    with session_factory() as db:
        issued = issue_git_grant(
            db, workspace_id=ws_id, task_id="42", credential_id=9,
            repo="acme/demo", proxy_base_url="https://git-proxy:8443",
        )

    upstream_calls: list[dict] = []
    mint_calls: list[bool] = []
    audits: list[dict] = []

    async def _fake_mint(_db, _grant, *, write: bool, transport=None):
        mint_calls.append(write)
        return "https://github.com", f"ghs_fake_{'write' if write else 'read'}"

    async def _fake_forward(method, url, *, token, headers, body=None, **_kw):
        upstream_calls.append({"method": method, "url": url, "token": token, "headers": dict(headers), "body": body})
        if "info/refs?service=git-receive-pack" in url:
            adv = _pkt(b"# service=git-receive-pack\n") + b"0000" + _pkt(f"{OID_A} refs/heads/main\x00report-status\n".encode()) + _pkt(f"{OID_B} refs/heads/private-other\n".encode()) + b"0000"
            return git_proxy_svc.UpstreamResult(200, "application/x-git-receive-pack-advertisement", adv)
        return git_proxy_svc.UpstreamResult(200, "application/x-git-receive-pack-result", b"0000")

    async def _fake_open(method, url, *, token, headers, body=None, **_kw):
        upstream_calls.append({"method": method, "url": url, "token": token, "headers": dict(headers), "body": body})

        async def _pack():
            yield b"0000"

        async def _closed():
            return None

        return SimpleNamespace(response=SimpleNamespace(status_code=200, aiter_bytes=_pack), aclose=_closed,
                               content_type="application/x-git-upload-pack-result")

    monkeypatch.setattr(git_proxy_svc, "_mint_upstream_auth", _fake_mint)
    monkeypatch.setattr(git_proxy_svc, "_forward_upstream", _fake_forward)
    monkeypatch.setattr(git_proxy_svc, "_open_upstream", _fake_open)
    monkeypatch.setattr(git_proxy_svc, "_audit_proxy_event", lambda _db, _g, **kw: audits.append(kw))

    app = FastAPI()
    app.include_router(git_proxy_api.router)
    app.dependency_overrides[get_db] = lambda: session_factory()
    client = TestClient(app)

    auth_hdr = {"Authorization": "Basic " + base64.b64encode(f"x-access-token:{issued.token}".encode()).decode()}

    # 1. Upload-pack discovery keeps Git-Protocol v2 and mints read token
    r1 = client.get(
        f"/api/git-proxy/{issued.grant_id}/acme/demo.git/info/refs?service=git-upload-pack",
        headers={**auth_hdr, "Git-Protocol": "version=2"},
    )
    assert r1.status_code == 200
    assert mint_calls[-1] is False
    assert upstream_calls[-1]["headers"].get("git-protocol") == "version=2"

    # 2. Receive-pack discovery strips Git-Protocol, mints write token, filters unrelated refs
    r2 = client.get(
        f"/api/git-proxy/{issued.grant_id}/acme/demo.git/info/refs?service=git-receive-pack",
        headers={**auth_hdr, "Git-Protocol": "version=2"},
    )
    assert r2.status_code == 200
    assert mint_calls[-1] is True
    assert "git-protocol" not in upstream_calls[-1]["headers"]
    assert b"private-other" not in r2.content and b"refs/heads/main" in r2.content

    # 3. Push to main is HTTP 403 BEFORE contacting upstream!
    calls_before = len(upstream_calls)
    bad_push = _receive_pack_body([f"{OID_A} {OID_B} refs/heads/main\x00report-status\n".encode()])
    r3 = client.post(
        f"/api/git-proxy/{issued.grant_id}/acme/demo.git/git-receive-pack",
        headers=auth_hdr, content=bad_push,
    )
    assert r3.status_code == 403
    assert len(upstream_calls) == calls_before
    assert audits[-1]["action"] == "git_proxy_push_refused" and audits[-1]["success"] is False

    # 4. Gzipped push to task-42 branch succeeds and forwards exact decoded bytes
    good_raw = _receive_pack_body([f"{ZERO_OID} {OID_B} refs/heads/automatos/task-42-fix\x00report-status\n".encode()])
    r4 = client.post(
        f"/api/git-proxy/{issued.grant_id}/acme/demo.git/git-receive-pack",
        headers={**auth_hdr, "Content-Encoding": "gzip"},
        content=gzip.compress(good_raw),
    )
    assert r4.status_code == 200
    assert upstream_calls[-1]["body"] == good_raw
    assert audits[-1]["action"] == "git_proxy_push" and audits[-1]["success"] is True


    # 5. Bare 4-byte flush-pkt (0000) >1 MiB push auth probe returns 200 without auditing a refusal
    audit_count_before = len(audits)
    r5 = client.post(
        f"/api/git-proxy/{issued.grant_id}/acme/demo.git/git-receive-pack",
        headers=auth_hdr, content=b"0000",
    )
    assert r5.status_code == 200
    assert len(audits) == audit_count_before

    # 6. Gzipped git-upload-pack (>1 KiB clone/fetch) decodes and forwards cleanly
    upload_payload = b"0032want " + OID_A.encode() + b"\n00000009done\n"
    r6 = client.post(
        f"/api/git-proxy/{issued.grant_id}/acme/demo.git/git-upload-pack",
        headers={**auth_hdr, "Content-Encoding": "gzip"},
        content=gzip.compress(upload_payload),
    )
    assert r6.status_code == 200 and r6.content == b"0000"
    assert upstream_calls[-1]["body"] == upload_payload
    assert audits[-1]["action"] == "git_proxy_fetch" and audits[-1]["success"] is True


def test_workspace_git_bridge_rewrites_clone_to_proxy_and_respects_host(monkeypatch):
    session_factory = _sqlite_session()
    ws_id = uuid4()
    monkeypatch.setattr(wg_bridge, "_find_workspace_github_app_target", lambda _db, _ws: (12, "github.com"))
    assert wg_bridge.extract_repo_slug_from_git_url("https://gitlab.com/acme/demo.git") is None
    assert wg_bridge.extract_repo_slug_from_git_url("git@bitbucket.org:acme/demo.git") is None
    assert wg_bridge.extract_repo_slug_from_git_url("https://ghe.corp.internal/acme/demo.git", allowed_host="ghe.corp.internal") == "acme/demo"

    with session_factory() as db:
        # Foreign host must NOT be rewritten
        untouched, no_grant = wg_bridge.maybe_rewrite_workspace_git_clone(
            db, workspace_id=ws_id, task_id="88",
            args="https://gitlab.com/acme/demo.git", proxy_base_url="https://git-proxy:8443",
        )
        assert no_grant is None and untouched == "https://gitlab.com/acme/demo.git"

        rewritten, grant = wg_bridge.maybe_rewrite_workspace_git_clone(
            db, workspace_id=ws_id, task_id="88",
            args="--depth 1 https://github.com/acme/demo.git repo", proxy_base_url="https://git-proxy:8443",
        )
        assert grant is not None
        assert f"/api/git-proxy/{grant.grant_id}/acme/demo.git" in rewritten
        assert "github.com" not in rewritten
        redacted = wg_bridge.redact_proxy_token(f"cloned {grant.remote_url}", grant)
        assert grant.token not in redacted and "[gtok_redacted]" in redacted


@pytest.mark.asyncio
async def test_run_workspace_git_keeps_grant_on_exit_code_zero_and_uses_caller_context(monkeypatch):
    from modules.tools.execution.exec_workspace import _run_workspace_git

    session_factory = _sqlite_session()
    ws_id = uuid4()
    monkeypatch.setattr(wg_bridge, "_find_workspace_github_app_target", lambda _db, _ws: (12, "github.com"))
    monkeypatch.setattr("core.database.database.SessionLocal", session_factory)
    monkeypatch.setattr("config.config.GIT_PROXY_BASE_URL", "https://git-proxy:8443")

    class _FakeWorkerClient:
        async def git(self, *, operation, cwd, args):
            return {"exit_code": 0, "stdout": f"cloned {args}", "stderr": ""}

    res = await _run_workspace_git(
        _FakeWorkerClient(),
        workspace_id=ws_id,
        caller_context={"board_task_id": "CARD-77"},
        operation="clone",
        cwd=".",
        args="https://github.com/acme/demo.git",
    )
    assert res["exit_code"] == 0
    assert res["allowed_branch_prefix"] == "automatos/task-CARD-77-"
    assert "[gtok_redacted]" in res["stdout"]
    with session_factory() as db:
        row = db.query(SandboxGitGrant).first()
        assert row is not None and row.revoked_at is None
