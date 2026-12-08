"""PRD-296 Wave 4 tests: AWS Bedrock AgentCore Runtime SandboxConnector driver & container server."""

from __future__ import annotations

import base64
import importlib.util
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List
from urllib.parse import quote, urlparse
from uuid import uuid4

import httpx
import pytest

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

from config import config
from core import editions
from core.credentials.drivers.aws_iam import (
    ALLOWED_AWS_SERVICES,
    AwsAmbientCredentials,
    AwsIamStaticKeyForbiddenError,
)
from services.git_proxy.grants import IssuedGitGrant
from services.sandbox.bootstrap import register_configured_sandbox_drivers
from services.sandbox.drivers.agentcore import (
    MAX_RESPONSE_BYTES,
    MIN_RUNTIME_SESSION_ID_LEN,
    AgentCoreSandboxDriver,
    _agentcore_url,
    build_runtime_session_id,
    parse_agentcore_runtime_arn,
)
from services.sandbox import manager as sandbox_manager
from services.sandbox.manager import SandboxManager, registered_sandbox_drivers
from services.sandbox.protocol import (
    SandboxConnector,
    SandboxError,
    SandboxHandle,
    SandboxPathError,
    SandboxPolicyError,
    SandboxSessionRecycledError,
    SandboxSpec,
)

SAMPLE_ARN = "arn:aws:bedrock-agentcore:eu-north-1:123456789012:runtime/atm_dev_pdlc_sandbox-Ab12Cd34Ef"
TEMP_CREDS = AwsAmbientCredentials(
    access_key_id="ASIAIOSFODNN7EXAMPLE",
    secret_access_key="wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
    session_token="FwoGZXIvYXdzEBYaDExampleSessionToken",
)


def _enable_enterprise_sandboxes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        editions,
        "current",
        lambda: SimpleNamespace(
            allows_coding_sandboxes=True,
            allowed_sandbox_drivers=frozenset({"k8s_sandbox_runner", "agentcore"}),
        ),
    )


def _sample_grant() -> IssuedGitGrant:
    return IssuedGitGrant(
        grant_id=uuid4(),
        token="gtok_secret_test_token_123456",
        remote_url="https://x-access-token:gtok_secret_test_token_123456@git-proxy.internal/api/git-proxy/acme/repo.git",
        repo="acme/repo",
        allowed_branch_prefix="automatos/task-42-",
        allow_write=True,
        allow_delete=False,
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=30),
    )


def test_aws_iam_allows_bedrock_agentcore_service():
    assert "bedrock-agentcore" in ALLOWED_AWS_SERVICES


def test_parse_runtime_arn_and_session_id_bounds():
    arn, region = parse_agentcore_runtime_arn(SAMPLE_ARN)
    assert arn == SAMPLE_ARN
    assert region == "eu-north-1"

    with pytest.raises(SandboxPolicyError, match="does not match runtime ARN region"):
        parse_agentcore_runtime_arn(SAMPLE_ARN, expected_region="us-east-1")

    with pytest.raises(SandboxPolicyError, match="valid Bedrock AgentCore Runtime ARN"):
        parse_agentcore_runtime_arn("https://example.com/not-an-arn")

    sid_short = build_runtime_session_id("abc")
    assert len(sid_short) >= MIN_RUNTIME_SESSION_ID_LEN
    assert sid_short.startswith("automatos-sbx-abc")

    sid_uuid = build_runtime_session_id(str(uuid4()))
    assert len(sid_uuid) >= MIN_RUNTIME_SESSION_ID_LEN


def test_agentcore_driver_refused_outside_enterprise(monkeypatch):
    monkeypatch.setattr(
        editions,
        "current",
        lambda: SimpleNamespace(
            allows_coding_sandboxes=True,
            allowed_sandbox_drivers=frozenset({"docker_local"}),
        ),
    )
    driver = AgentCoreSandboxDriver(runtime_arn=SAMPLE_ARN, credentials_loader=lambda: TEMP_CREDS)
    assert isinstance(driver, SandboxConnector)
    with pytest.raises(SandboxPolicyError, match="enterprise edition"):
        driver._assert_permitted()


@pytest.mark.asyncio
async def test_agentcore_driver_refuses_static_akia_credentials(monkeypatch):
    _enable_enterprise_sandboxes(monkeypatch)

    def _bad_creds():
        raise AwsIamStaticKeyForbiddenError("static AKIA forbidden")

    driver = AgentCoreSandboxDriver(runtime_arn=SAMPLE_ARN, credentials_loader=_bad_creds)
    with pytest.raises(SandboxPolicyError, match="workload-identity auth failed"):
        await driver._signed_headers(
            f"https://bedrock-agentcore.eu-north-1.amazonaws.com/runtimes/{quote(SAMPLE_ARN, safe='')}/invocations?qualifier=DEFAULT",
            region="eu-north-1",
            body=b"{}",
            runtime_session_id=build_runtime_session_id("session-1"),
        )


@pytest.mark.asyncio
async def test_agentcore_driver_full_lifecycle_sigv4_and_teardown(monkeypatch):
    _enable_enterprise_sandboxes(monkeypatch)
    seen: List[Dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        seen.append({
            "method": request.method,
            "url": str(request.url),
            "headers": dict(request.headers),
            "body": body,
        })
        if request.url.path.endswith("/stopruntimesession"):
            return httpx.Response(200, json={"statusCode": 200})
        op = body.get("op")
        if op == "create_session":
            return httpx.Response(200, json={"ok": True, "workdir": "/workspace/repo"})
        if op == "sync_repo":
            return httpx.Response(200, json={
                "ok": True, "repo": "acme/repo", "branch": "automatos/task-42-fix",
                "base_ref": "main", "head_sha": "abc123def", "workdir": "/workspace/repo",
            })
        if op == "exec":
            return httpx.Response(200, json={"ok": True, "exit_code": 0, "stdout": "1 passed\n", "stderr": "", "duration_ms": 42})
        if op == "copy_files":
            return httpx.Response(200, json={"ok": True, "written": 1})
        if op == "read_artifacts":
            return httpx.Response(200, json={"ok": True, "files_b64": {"out/report.txt": base64.b64encode(b"ok").decode("ascii")}})
        return httpx.Response(400, json={"error": "unexpected"})

    driver = AgentCoreSandboxDriver(
        runtime_arn=SAMPLE_ARN,
        credentials_loader=lambda: TEMP_CREDS,
        transport=httpx.MockTransport(_handler),
    )
    spec = SandboxSpec(session_id="sess-42", workspace_id="ws-1", task_id="t-42", image_ref="unused-for-agentcore")
    handle = await driver.create_session(spec)
    assert handle.driver == "agentcore"
    assert len(handle.external_ref) >= MIN_RUNTIME_SESSION_ID_LEN

    sync = await driver.sync_repo(handle, _sample_grant(), base_ref="main", branch_name="automatos/task-42-fix")
    assert sync.head_sha == "abc123def"
    assert sync.branch == "automatos/task-42-fix"

    await driver.copy_files(handle, {"repo/hello.py": b"print('hi')\n"})
    res = await driver.exec(handle, ["pytest", "-q"], cwd="/workspace/repo", timeout_s=30)
    assert res.exit_code == 0
    assert "1 passed" in res.stdout

    arts = await driver.read_artifacts(handle, ["out/report.txt"])
    assert arts == {"out/report.txt": b"ok"}

    await driver.destroy_session(handle)

    assert len(seen) == 6
    for call in seen:
        assert call["url"].startswith(f"https://bedrock-agentcore.eu-north-1.amazonaws.com/runtimes/{quote(SAMPLE_ARN, safe='')}/")
        assert "qualifier=DEFAULT" in call["url"]
        auth_hdr = call["headers"].get("authorization", "")
        assert auth_hdr.startswith("AWS4-HMAC-SHA256 ")
        assert "/eu-north-1/bedrock-agentcore/aws4_request" in auth_hdr
        assert call["headers"].get("x-amz-security-token") == TEMP_CREDS.session_token
        assert call["headers"].get("x-amzn-bedrock-agentcore-runtime-session-id") == handle.external_ref
    assert seen[-1]["url"].endswith("/stopruntimesession?qualifier=DEFAULT")


@pytest.mark.asyncio
async def test_agentcore_driver_scrubs_gtok_and_guards_paths_and_destroy_404(monkeypatch):
    _enable_enterprise_sandboxes(monkeypatch)

    def _error_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/stopruntimesession"):
            return httpx.Response(404, json={"message": "Session not found"})
        return httpx.Response(500, text="clone failed for gtok_super_secret_token_999")

    driver = AgentCoreSandboxDriver(
        runtime_arn=SAMPLE_ARN,
        credentials_loader=lambda: TEMP_CREDS,
        transport=httpx.MockTransport(_error_handler),
    )
    handle = SandboxHandle(session_id="sess-99", driver="agentcore", external_ref=build_runtime_session_id("sess-99"))

    with pytest.raises(SandboxError) as exc_info:
        await driver.sync_repo(handle, _sample_grant())
    assert "gtok_[REDACTED]" in str(exc_info.value)
    assert "gtok_super_secret_token_999" not in str(exc_info.value)

    with pytest.raises(SandboxPathError):
        await driver.copy_files(handle, {"../escape.txt": b"nope"})

    with pytest.raises(SandboxError, match="argv"):
        await driver.exec(handle, "rm -rf /")  # type: ignore[arg-type]

    # Destroy treats 404 as idempotently already stopped
    await driver.destroy_session(handle)


def test_bootstrap_registers_agentcore_when_configured(monkeypatch):
    monkeypatch.setattr(sandbox_manager, "_DRIVERS", {})
    _enable_enterprise_sandboxes(monkeypatch)
    monkeypatch.setattr(config, "SANDBOX_LOCAL_RUNNER_URL", "", raising=False)
    monkeypatch.setattr(config, "SANDBOX_K8S_RUNNER_URL", "", raising=False)
    monkeypatch.setattr(config, "SANDBOX_AGENTCORE_RUNTIME_ARN", SAMPLE_ARN, raising=False)
    reg = register_configured_sandbox_drivers()
    assert reg == ["agentcore"]
    assert "agentcore" in registered_sandbox_drivers()


def _load_server_module():
    server_path = Path(__file__).resolve().parents[2] / "services" / "sandbox-runner" / "agentcore" / "server.py"
    spec = importlib.util.spec_from_file_location("agentcore_sandbox_server", server_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_agentcore_container_server_operations(tmp_path: Path):
    mod = _load_server_module()

    created = mod.dispatch_operation({"op": "create_session", "session_id": "sess-1"}, root=tmp_path)
    assert created["ok"] is True
    assert (tmp_path / "repo").is_dir()
    assert (tmp_path / mod.SESSION_MARKER_NAME).is_file()

    mod.dispatch_operation(
        {
            "op": "copy_files",
            "session_id": "sess-1",
            "files_b64": {"repo/a.txt": base64.b64encode(b"hello world").decode("ascii")},
        },
        root=tmp_path,
    )
    exec_out = mod.dispatch_operation(
        {
            "op": "exec",
            "session_id": "sess-1",
            "argv": ["python3", "-c", "print(open('a.txt').read())"],
            "cwd": "/workspace/repo",
        },
        root=tmp_path,
    )
    assert exec_out["exit_code"] == 0
    assert "hello world" in exec_out["stdout"]

    arts = mod.dispatch_operation({"op": "read_artifacts", "session_id": "sess-1", "paths": ["repo/a.txt"]}, root=tmp_path)
    assert base64.b64decode(arts["files_b64"]["repo/a.txt"]) == b"hello world"

    with pytest.raises(ValueError, match="traversal"):
        mod.dispatch_operation({"op": "read_artifacts", "session_id": "sess-1", "paths": ["../../etc/passwd"]}, root=tmp_path)


def test_agentcore_container_detects_recycle_missing_cwd_non_utf8_and_timeout(tmp_path: Path):
    mod = _load_server_module()

    # Without create_session marker, every other op fails as recycled
    with pytest.raises(mod.SessionRecycledError, match="marker missing"):
        mod.dispatch_operation({"op": "exec", "session_id": "sess-1", "argv": ["true"]}, root=tmp_path)

    # Unsupported egress_mode refused in container too
    with pytest.raises(ValueError, match="proxy_only"):
        mod.dispatch_operation({"op": "create_session", "session_id": "sess-1", "egress_mode": "mirror_allowlist"}, root=tmp_path)

    mod.dispatch_operation({"op": "create_session", "session_id": "sess-1"}, root=tmp_path)

    # Mismatched session_id also fails as recycled
    with pytest.raises(mod.SessionRecycledError, match="does not match"):
        mod.dispatch_operation({"op": "exec", "session_id": "sess-other", "argv": ["true"]}, root=tmp_path)

    # Non-UTF-8 stdout decodes cleanly with replacement characters instead of UnicodeDecodeError
    binary_res = mod.dispatch_operation(
        {
            "op": "exec",
            "session_id": "sess-1",
            "argv": ["python3", "-c", "import sys; sys.stdout.buffer.write(b'\\xff\\xfeok')"],
            "cwd": "/workspace/repo",
        },
        root=tmp_path,
    )
    assert binary_res["exit_code"] == 0
    assert "\ufffd" in binary_res["stdout"]
    assert binary_res["stdout"].endswith("ok")

    # Timed-out command returns exit_code=124 with partial output instead of 500
    timeout_res = mod.dispatch_operation(
        {
            "op": "exec",
            "session_id": "sess-1",
            "argv": ["python3", "-c", "import sys, time; sys.stdout.write('partial'); sys.stdout.flush(); time.sleep(5)"],
            "cwd": "/workspace/repo",
            "timeout_s": 1,
        },
        root=tmp_path,
    )
    assert timeout_res["ok"] is True
    assert timeout_res["exit_code"] == 124
    assert timeout_res["timed_out"] is True
    assert "partial" in timeout_res["stdout"]

    # Dropped silent fallback: missing /workspace/repo raises FileNotFoundError
    (tmp_path / "repo").rmdir()
    with pytest.raises(FileNotFoundError, match="/workspace/repo"):
        mod.dispatch_operation(
            {"op": "exec", "session_id": "sess-1", "argv": ["true"], "cwd": "/workspace/repo"},
            root=tmp_path,
        )


@pytest.mark.asyncio
async def test_agentcore_driver_refuses_mirror_allowlist_and_handles_410_and_stream_cap(monkeypatch):
    _enable_enterprise_sandboxes(monkeypatch)
    monkeypatch.setattr(config, "SANDBOX_AGENTCORE_REGION", "", raising=False)
    monkeypatch.setenv("AWS_REGION", "eu-west-2")

    # Partition DNS suffixes + cross-region ARN without SANDBOX_AGENTCORE_REGION override
    cn_arn = "arn:aws-cn:bedrock-agentcore:cn-north-1:123456789012:runtime/atm_cn_sandbox-Ab12Cd34Ef"
    gov_arn = "arn:aws-us-gov:bedrock-agentcore:us-gov-west-1:123456789012:runtime/atm_gov_sandbox-Ab12Cd34Ef"
    assert parse_agentcore_runtime_arn(cn_arn) == (cn_arn, "cn-north-1")
    cn_parsed = urlparse(_agentcore_url("cn-north-1", cn_arn, "invocations", "DEFAULT"))
    gov_parsed = urlparse(_agentcore_url("us-gov-west-1", gov_arn, "invocations", "DEFAULT"))
    assert cn_parsed.scheme == "https" and cn_parsed.hostname == "bedrock-agentcore.cn-north-1.amazonaws.com.cn"
    assert gov_parsed.scheme == "https" and gov_parsed.hostname == "bedrock-agentcore.us-gov-west-1.amazonaws.com"

    # Refuse unsupported egress_mode and map both HTTP 200 {code: session_recycled} and HTTP 410
    driver_recycled_200 = AgentCoreSandboxDriver(
        runtime_arn=SAMPLE_ARN,
        credentials_loader=lambda: TEMP_CREDS,
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, json={"ok": False, "code": "session_recycled", "error": "marker missing"})
        ),
    )
    # Cross-region AWS_REGION does not break _assert_permitted when SANDBOX_AGENTCORE_REGION is unset
    assert driver_recycled_200._assert_permitted()[1] == "eu-north-1"

    bad_spec = SandboxSpec(
        session_id="sess-mirror", workspace_id="ws-1", task_id="t-1", image_ref="img:1", egress_mode="mirror_allowlist"
    )
    with pytest.raises(SandboxPolicyError, match="proxy_only"):
        await driver_recycled_200.create_session(bad_spec)

    # HTTP 200 {"ok": false, "code": "session_recycled"} (passthrough-safe) maps to SandboxSessionRecycledError
    handle = SandboxHandle(session_id="sess-recycled", driver="agentcore", external_ref=build_runtime_session_id("sess-recycled"))
    with pytest.raises(SandboxSessionRecycledError, match="marker missing"):
        await driver_recycled_200.exec(handle, ["git", "status"])

    # HTTP 410 also maps to SandboxSessionRecycledError
    driver_410 = AgentCoreSandboxDriver(
        runtime_arn=SAMPLE_ARN,
        credentials_loader=lambda: TEMP_CREDS,
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(410, json={"ok": False, "code": "session_recycled", "error": "marker missing"})
        ),
    )
    with pytest.raises(SandboxSessionRecycledError, match="HTTP 410"):
        await driver_410.exec(handle, ["git", "status"])

    # Streaming response exceeding MAX_RESPONSE_BYTES fails immediately
    class _OversizedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            chunk = b"x" * (1024 * 1024)
            for _ in range((MAX_RESPONSE_BYTES // len(chunk)) + 2):
                yield chunk

    driver_big = AgentCoreSandboxDriver(
        runtime_arn=SAMPLE_ARN,
        credentials_loader=lambda: TEMP_CREDS,
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, stream=_OversizedStream())),
    )
    with pytest.raises(SandboxError, match="16 MiB"):
        await driver_big.exec(handle, ["echo", "hi"])


def test_manager_source_ip_policy_explicit_for_k8s_and_agentcore():
    mgr = SandboxManager()
    row = SimpleNamespace(id=uuid4(), repo="acme/repo")
    handle = SandboxHandle(session_id=str(row.id), driver="k8s_sandbox_runner", external_ref="pod-1", source_ip=None)
    with pytest.raises(SandboxPolicyError, match="k8s_sandbox_runner must return pod source_ip"):
        mgr._validate_source_ip_binding("k8s_sandbox_runner", row, handle)

    ac_handle = SandboxHandle(session_id=str(row.id), driver="agentcore", external_ref="sbx-1", source_ip=None)
    mgr._validate_source_ip_binding("agentcore", row, ac_handle)


@pytest.mark.asyncio
async def test_manager_marks_session_failed_and_revokes_grants_on_recycle(monkeypatch):
    _enable_enterprise_sandboxes(monkeypatch)
    revoked: List[str] = []
    audited: List[str] = []
    committed = {"count": 0}
    ws_id = uuid4()
    sid = uuid4()
    row = SimpleNamespace(
        id=sid,
        workspace_id=ws_id,
        driver="agentcore",
        external_ref=build_runtime_session_id(str(sid)),
        source_ip=None,
        status="active",
        agent_id=None,
        user_id=None,
        task_id="t-1",
    )

    class _RecycledDriver:
        driver_name = "agentcore"

        async def exec(self, *_args, **_kwargs):
            raise SandboxSessionRecycledError("microVM recycled")

    monkeypatch.setattr(sandbox_manager, "_load_active_session", lambda *_a, **_kw: row)
    monkeypatch.setattr(sandbox_manager, "revoke_session_grants", lambda _db, session_id: revoked.append(session_id))
    monkeypatch.setattr(sandbox_manager, "_audit_sandbox_event", lambda _db, _row, **kw: audited.append(kw["action"]))

    fake_db = SimpleNamespace(commit=lambda: committed.__setitem__("count", committed["count"] + 1))
    mgr = SandboxManager(driver=_RecycledDriver())
    with pytest.raises(SandboxSessionRecycledError, match="recycled"):
        await mgr.exec(fake_db, workspace_id=ws_id, session_id=str(sid), argv=["git", "status"])

    assert row.status == "failed"
    assert revoked == [str(sid)]
    assert "sandbox_recycled" in audited
    assert committed["count"] == 1
