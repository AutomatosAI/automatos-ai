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
from urllib.parse import quote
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
    MIN_RUNTIME_SESSION_ID_LEN,
    AgentCoreSandboxDriver,
    build_runtime_session_id,
    parse_agentcore_runtime_arn,
)
from services.sandbox import manager as sandbox_manager
from services.sandbox.manager import registered_sandbox_drivers
from services.sandbox.protocol import (
    SandboxConnector,
    SandboxError,
    SandboxHandle,
    SandboxPathError,
    SandboxPolicyError,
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


def test_agentcore_driver_refuses_static_akia_credentials(monkeypatch):
    _enable_enterprise_sandboxes(monkeypatch)

    def _bad_creds():
        raise AwsIamStaticKeyForbiddenError("static AKIA forbidden")

    driver = AgentCoreSandboxDriver(runtime_arn=SAMPLE_ARN, credentials_loader=_bad_creds)
    with pytest.raises(SandboxPolicyError, match="workload-identity auth failed"):
        driver._signed_headers(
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


def test_agentcore_container_server_operations(tmp_path: Path):
    server_path = Path(__file__).resolve().parents[2] / "services" / "sandbox-runner" / "agentcore" / "server.py"
    spec = importlib.util.spec_from_file_location("agentcore_sandbox_server", server_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    created = mod.dispatch_operation({"op": "create_session"}, root=tmp_path)
    assert created["ok"] is True
    assert (tmp_path / "repo").is_dir()

    mod.dispatch_operation(
        {"op": "copy_files", "files_b64": {"repo/a.txt": base64.b64encode(b"hello world").decode("ascii")}},
        root=tmp_path,
    )
    exec_out = mod.dispatch_operation(
        {"op": "exec", "argv": ["python3", "-c", "print(open('a.txt').read())"], "cwd": "/workspace/repo"},
        root=tmp_path,
    )
    assert exec_out["exit_code"] == 0
    assert "hello world" in exec_out["stdout"]

    arts = mod.dispatch_operation({"op": "read_artifacts", "paths": ["repo/a.txt"]}, root=tmp_path)
    assert base64.b64decode(arts["files_b64"]["repo/a.txt"]) == b"hello world"

    with pytest.raises(ValueError, match="traversal"):
        mod.dispatch_operation({"op": "read_artifacts", "paths": ["../../etc/passwd"]}, root=tmp_path)
