"""PRD-327 Wave 2 (US-201..US-205) — AWS Amplify Hosting V1 backend, CFN, security & API tests."""
from __future__ import annotations

import asyncio
import json
import uuid
import zipfile
from io import BytesIO
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import httpx
import pytest
import yaml
from botocore.exceptions import ClientError
from cryptography.fernet import Fernet
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from api.credentials import _redact_credential_data
from api.credentials_guided_setup import _validate_aws_amplify_fields
from api.pdlc_deploy_targets import router as deploy_targets_router
from config import config
from core.auth.dependencies import RequestContext, UserContext
from core.auth.hybrid import get_request_context_hybrid
from core.credentials.connection_specs import setup_manifests_map, spec_by_type_name
from core.credentials.encryption import get_encryption_service
from core.credentials.tester import REAL_TESTABLE_TYPES, CredentialTester
from core.database.database import SessionLocal, get_db
from core.models.core import User
from core.models.credentials import Credential, CredentialType
from core.models.workspaces import Workspace
from core.workspaces.models import WorkspaceMember
from services.deploy_targets import aws_amplify_auth as auth_mod
from services.deploy_targets import aws_amplify_errors as err_mod
from services.deploy_targets.aws_amplify_errors import AwsAmplifyHostingError
from services.deploy_targets.aws_amplify_hosting import (
    AWS_AMPLIFY_PROVIDER_ID,
    MAX_DEPLOY_FILES,
    MAX_SINGLE_FILE_BYTES,
    ZIP_FIXED_TIMESTAMP,
    AwsAmplifyHostingProvider,
    build_deterministic_zip,
)
from services.deploy_targets.protocol import DeployTargetProvider, PromotionApproval
from services.deploy_targets.registry import get_hosting_provider, is_hosting_provider

SAMPLE_APP_ID = "d1a2b3c4d5e6f7"
SAMPLE_ROLE_ARN = "arn:aws:iam::123456789012:role/AutomatosAmplifyDeployRole"
SAMPLE_AKIA = "AKIA" + "IOSFODNN7EXAMPLE"
SAMPLE_ASIA = "ASIA" + "IOSFODNN7EXAMPLE"
SAMPLE_SECRET = "test-secret-" + "0123456789abcdef0123456789"
SAMPLE_UPLOAD_URL = (
    "https://aws-amplify-prod-eu-north-1-artifacts.s3.eu-north-1.amazonaws.com/"
    "artifacts/upload.zip?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Signature=deadbeef123456"
)


class _CfnYamlLoader(yaml.SafeLoader):
    """SafeLoader recognizing CloudFormation short-form intrinsic tags (!Ref, !Sub, !If, !Equals, !GetAtt)."""


for _tag in ("!Ref", "!Sub", "!If", "!Equals", "!GetAtt"):
    _CfnYamlLoader.add_constructor(
        _tag,
        lambda loader, node, tag=_tag: {
            tag: loader.construct_sequence(node)
            if isinstance(node, yaml.SequenceNode)
            else loader.construct_scalar(node)
        },
    )


def _client_error(code: str, message: str, status: int = 400) -> ClientError:
    return ClientError(
        {"Error": {"Code": code, "Message": message}, "ResponseMetadata": {"HTTPStatusCode": status}},
        "AmplifyOp",
    )


class _FakeAmplifyClient:
    """In-memory mock boto3 Amplify client recording calls."""

    def __init__(self, *, upload_url: str = SAMPLE_UPLOAD_URL, fail_scp: bool = False) -> None:
        self.upload_url = upload_url
        self.fail_scp = fail_scp
        self.calls: List[tuple[str, Dict[str, Any]]] = []
        self._job_counter = 0

    def get_app(self, **kw: Any) -> Dict[str, Any]:
        self.calls.append(("get_app", kw))
        if self.fail_scp:
            raise _client_error(
                "AccessDeniedException",
                "User is not authorized with an explicit deny in a service control policy",
                403,
            )
        return {"app": {"appId": kw["appId"], "name": "automatos-site"}}

    def get_branch(self, **kw: Any) -> Dict[str, Any]:
        self.calls.append(("get_branch", kw))
        return {"branch": {"branchName": kw["branchName"]}}

    def create_deployment(self, **kw: Any) -> Dict[str, Any]:
        self.calls.append(("create_deployment", kw))
        self._job_counter += 1
        return {"jobId": f"job-{self._job_counter}", "zipUploadUrl": self.upload_url}

    def start_deployment(self, **kw: Any) -> Dict[str, Any]:
        self.calls.append(("start_deployment", kw))
        return {"jobSummary": {"jobId": kw["jobId"], "status": "PENDING"}}

    def get_job(self, **kw: Any) -> Dict[str, Any]:
        self.calls.append(("get_job", kw))
        return {"job": {"summary": {"jobId": kw["jobId"], "status": "SUCCEED"}}}

    def get_domain_association(self, **kw: Any) -> Dict[str, Any]:
        self.calls.append(("get_domain_association", kw))
        return {
            "domainAssociation": {
                "domainName": kw["domainName"],
                "domainStatus": "PENDING_VERIFICATION",
                "certificateVerificationDNSRecord": "_abc123.example.com. CNAME _def456.acm-validations.aws.",
                "subDomains": [
                    {"subDomainSetting": {"prefix": "www", "branchName": "main"}, "dnsRecord": "www CNAME d111111abcdef8.cloudfront.net"},
                    {"subDomainSetting": {"prefix": "", "branchName": "main"}, "dnsRecord": " CNAME d111111abcdef8.cloudfront.net"},
                ],
            }
        }


def _seed_ws_users_and_amplify(db, *, pdlc_enabled: bool = True):
    sfx = uuid.uuid4().hex[:8]
    ws = Workspace(id=uuid.uuid4(), name=f"Amp {sfx}", slug=f"amp-{sfx}", settings={"pdlc_enabled": pdlc_enabled})
    owner = User(username=f"ao-{sfx}", clerk_user_id=f"clk_ao_{sfx}", email=f"ao-{sfx}@t.test", name="Owner", is_active=True)
    viewer = User(username=f"av-{sfx}", clerk_user_id=f"clk_av_{sfx}", email=f"av-{sfx}@t.test", name="Viewer", is_active=True)
    db.add_all([ws, owner, viewer])
    db.flush()
    db.add_all([
        WorkspaceMember(workspace_id=ws.id, user_id=owner.id, role="owner", is_active=True),
        WorkspaceMember(workspace_id=ws.id, user_id=viewer.id, role="viewer", is_active=True),
    ])
    ct = db.query(CredentialType).filter(CredentialType.name == AWS_AMPLIFY_PROVIDER_ID).first()
    if ct is None:
        ct = CredentialType(
            name=AWS_AMPLIFY_PROVIDER_ID, display_name="AWS Amplify Hosting",
            category="deploy_target", schema_definition=[], is_active=True,
        )
        db.add(ct)
        db.flush()
    cred = Credential(
        workspace_id=ws.id, credential_type_id=ct.id, name=f"Amplify {sfx}", environment="production",
        encrypted_data=get_encryption_service().encrypt_dict({
            "region": "eu-north-1", "app_id": SAMPLE_APP_ID, "auth_mode": "iam_keys",
            "access_key_id": SAMPLE_AKIA, "secret_access_key": SAMPLE_SECRET,
            "preview_branch": "preview", "live_branch": "main", "custom_domain": "example.com",
        }),
        source_kind="internal_encrypted", is_active=True,
    )
    db.add(cred)
    db.flush()
    return ws, cred, {
        "owner": SimpleNamespace(id=owner.id, clerk_user_id=owner.clerk_user_id, email=owner.email),
        "viewer": SimpleNamespace(id=viewer.id, clerk_user_id=viewer.clerk_user_id, email=viewer.email),
    }


def _make_client(ws_id: uuid.UUID, user: Optional[SimpleNamespace], *, auth_type: str = "clerk") -> TestClient:
    app = FastAPI()
    app.include_router(deploy_targets_router)

    def _override_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    def _override_ctx() -> RequestContext:
        u = UserContext(id=str(user.id), clerk_user_id=user.clerk_user_id, email=user.email) if user else None
        return RequestContext(workspace_id=ws_id, user=u, auth_type=auth_type)

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_request_context_hybrid] = _override_ctx
    return TestClient(app)


# ---------------------------------------------------------------------------
# US-201: Validators, secret scrubbing, and SCP-aware error translation
# ---------------------------------------------------------------------------

def test_us201_validators_accept_valid_and_reject_malicious_inputs():
    assert err_mod.validate_aws_region("EU-NORTH-1") == "eu-north-1"
    assert err_mod.validate_amplify_app_id(SAMPLE_APP_ID) == SAMPLE_APP_ID
    assert err_mod.validate_amplify_branch_name("release/v1.0") == "release/v1.0"
    assert err_mod.validate_aws_role_arn(SAMPLE_ROLE_ARN) == SAMPLE_ROLE_ARN
    assert err_mod.validate_external_id("amts-ws-" + "a" * 32) == "amts-ws-" + "a" * 32
    assert err_mod.validate_aws_access_key_id(SAMPLE_AKIA) == SAMPLE_AKIA
    assert err_mod.validate_domain_name("WWW.Example.COM.") == "www.example.com"

    bad_cases = [
        (err_mod.validate_aws_region, "us-east-1; rm -rf /"),
        (err_mod.validate_amplify_app_id, "UPPERCASE123"),
        (err_mod.validate_amplify_app_id, "short"),
        (err_mod.validate_amplify_branch_name, "../etc/passwd"),
        (err_mod.validate_aws_role_arn, "arn:aws:iam::123:role/short-acct"),
        (err_mod.validate_aws_role_arn, "arn:aws:iam::123456789012:role/../admin"),
        (err_mod.validate_external_id, "too-short"),
        (err_mod.validate_aws_access_key_id, "FAKE1234567890123456"),
        (err_mod.validate_domain_name, "http://example.com"),
    ]
    for fn, bad in bad_cases:
        with pytest.raises(AwsAmplifyHostingError):
            fn(bad)


def test_us201_secret_scrubber_and_scp_error_translation():
    sample_tok = "tok-" + "session-" + "placeholder-value"
    leaked = (
        f"key={SAMPLE_AKIA} {SAMPLE_ASIA} AWS_SECRET_ACCESS_KEY={SAMPLE_SECRET} "
        f"AWS_SESSION_TOKEN={sample_tok} "
        "https://s3.amazonaws.com/a?X-Amz-Signature=sig999&X-Amz-Credential=cred999&X-Amz-Security-Token=tok999"
    )
    scrubbed = err_mod.scrub_aws_secret_text(leaked)
    for secret_fragment in (SAMPLE_AKIA, SAMPLE_ASIA, SAMPLE_SECRET, sample_tok, "sig999", "cred999", "tok999"):
        assert secret_fragment not in scrubbed

    err = AwsAmplifyHostingError("TEST", f"Failed with {SAMPLE_AKIA}", hint=f"secret_access_key={SAMPLE_SECRET}")
    assert SAMPLE_AKIA not in err.user_message and SAMPLE_SECRET not in (err.hint or "")

    scp = err_mod.translate_aws_error(
        _client_error("AccessDeniedException", "User is denied by an explicit deny in a service control policy", 403),
        region="us-east-1",
    )
    assert scp.code == "AWS_SCP_DENIED" and scp.status_code == 403
    assert "us-east-1" in scp.user_message and "Service Control Policy" in scp.user_message
    assert scp.hint and "region" in scp.hint.lower()

    assert err_mod.translate_aws_error(_client_error("NotFoundException", "App missing", 404), region="eu-north-1").code == "AMPLIFY_NOT_FOUND"
    lim = err_mod.translate_aws_error(_client_error("LimitExceededException", "Too many", 429))
    assert lim.code == "AWS_LIMIT_EXCEEDED" and lim.transient is True
    assert err_mod.translate_aws_error(_client_error("InvalidClientTokenId", "Bad key", 401)).code == "AWS_AUTH_INVALID"
    assert err_mod.translate_aws_error(_client_error("ExpiredTokenException", "Expired", 403)).code == "AWS_AUTH_INVALID"

    with pytest.raises(AwsAmplifyHostingError):
        err_mod.validate_aws_amplify_setup_fields(
            {"region": "eu-north-1", "app_id": SAMPLE_APP_ID, "role_arn": "not-an-arn"},
            require_auth_material=False,
        )
    valid_ext = err_mod.validate_aws_amplify_setup_fields(
        {"region": "eu-north-1", "app_id": SAMPLE_APP_ID, "role_arn": SAMPLE_ROLE_ARN},
        require_auth_material=False,
    )
    assert valid_ext["role_arn"] == SAMPLE_ROLE_ARN


def test_us202_cloudformation_template_valid_least_privilege_and_zero_s3():
    from pathlib import Path
    raw_yaml = auth_mod.load_cfn_template_yaml()
    repo_root = Path(auth_mod.__file__).resolve().parents[3]
    deploy_copy = (repo_root / "deploy" / "cloudformation" / "automatos-amplify-deploy-target.yaml").read_text(encoding="utf-8")
    assert raw_yaml == deploy_copy, "Packaged orchestrator CFN template drifted from deploy/cloudformation copy"
    assert "s3:" not in raw_yaml.lower()
    doc = yaml.load(raw_yaml, Loader=_CfnYamlLoader)
    assert doc["AWSTemplateFormatVersion"] == "2010-09-09"

    params = doc["Parameters"]
    assert set(params) >= {"AutomatosPrincipalArn", "ExternalId", "ExistingAppId", "AppName", "PreviewBranchName", "LiveBranchName"}
    assert params["ExistingAppId"]["Default"] == "" and params["AppName"]["Default"] == "automatos-site"
    assert params["PreviewBranchName"]["Default"] == "preview" and params["LiveBranchName"]["Default"] == "main"
    assert "CreateNewApp" in doc["Conditions"]

    res = doc["Resources"]
    assert res["AmplifyApp"]["Condition"] == "CreateNewApp" and res["AmplifyApp"]["Properties"]["Platform"] == "WEB"
    assert res["PreviewBranch"]["Properties"]["Stage"] == "DEVELOPMENT" and res["PreviewBranch"]["Properties"]["EnableAutoBuild"] is False
    assert res["LiveBranch"]["Properties"]["Stage"] == "PRODUCTION" and res["LiveBranch"]["Properties"]["EnableAutoBuild"] is False

    role = res["AutomatosDeployRole"]["Properties"]
    assert "sts:ExternalId" in role["AssumeRolePolicyDocument"]["Statement"][0]["Condition"]["StringEquals"]
    actions = {a for s in role["Policies"][0]["PolicyDocument"]["Statement"] for a in s["Action"]}
    assert actions == {
        "amplify:GetApp", "amplify:GetDomainAssociation", "amplify:GetBranch",
        "amplify:CreateDeployment", "amplify:StartDeployment", "amplify:GetJob",
    }
    assert set(doc["Outputs"]) == {"DeployRoleArn", "AmplifyAppId", "PreviewUrl", "LiveUrl", "AwsRegion"}


def test_us202_hmac_external_id_dual_auth_and_quick_create_s3_enforcement(monkeypatch):
    ws1, ws2 = uuid.uuid4(), uuid.uuid4()
    ext1, ext2 = auth_mod.derive_workspace_external_id(ws1), auth_mod.derive_workspace_external_id(ws2)
    assert ext1.startswith("amts-ws-") and len(ext1) == 40
    assert ext1 == auth_mod.derive_workspace_external_id(ws1) and ext1 != ext2 and str(ws1) not in ext1

    monkeypatch.setattr(config, "CREDENTIAL_ENCRYPTION_KEY", "")
    monkeypatch.setattr(config, "SECRET_KEY", "", raising=False)
    monkeypatch.setattr(config, "JWT_SECRET_KEY", "", raising=False)
    monkeypatch.setattr(auth_mod.editions, "current", lambda: SimpleNamespace(generates_first_run_credential_key=False))
    with pytest.raises(AwsAmplifyHostingError, match="signing secret"):
        auth_mod.derive_workspace_external_id(ws1)
    monkeypatch.setattr(auth_mod.editions, "current", lambda: SimpleNamespace(generates_first_run_credential_key=True))
    expected_ext = auth_mod.derive_workspace_external_id(ws1)
    assert expected_ext.startswith("amts-ws-")

    sts_calls: List[Dict[str, Any]] = []

    class _FakeSts:
        def assume_role(self, **kw: Any) -> Dict[str, Any]:
            sts_calls.append(kw)
            return {"Credentials": {"AccessKeyId": "ASIA" + "1234567890ABCDEF", "SecretAccessKey": SAMPLE_SECRET, "SessionToken": "tok"}}

    resolved = auth_mod.resolve_amplify_session_credentials(
        {"region": "eu-north-1", "role_arn": SAMPLE_ROLE_ARN, "external_id": "attacker-spoofed-ext-id"},
        ws1,
        sts_client=_FakeSts(),
    )
    assert resolved["auth_mode"] == "assume_role" and sts_calls[0]["ExternalId"] == expected_ext
    assert sts_calls[0]["DurationSeconds"] == 900

    monkeypatch.setattr(config, "AUTOMATOS_AWS_PRINCIPAL_ARN", SAMPLE_ROLE_ARN)
    monkeypatch.setattr(config, "AUTOMATOS_AWS_CFN_TEMPLATE_URL", "https://raw.githubusercontent.com/org/repo/main/cfn.yaml")
    assert auth_mod.validate_s3_cfn_template_url("https://raw.githubusercontent.com/org/repo/main/cfn.yaml") is None
    bad_qc = auth_mod.build_cfn_quick_create_url("eu-north-1", expected_ext)
    assert bad_qc["quick_create_available"] is False and bad_qc["quick_create_url"] is None
    assert "aws cloudformation deploy" in bad_qc["cli_deploy_command"]

    s3_url = "https://automatos-cfn-templates.s3.eu-north-1.amazonaws.com/automatos-amplify-deploy-target.yaml"
    monkeypatch.setattr(config, "AUTOMATOS_AWS_CFN_TEMPLATE_URL", s3_url)
    good_qc = auth_mod.build_cfn_quick_create_url("eu-north-1", expected_ext, app_name="my-site")
    assert good_qc["quick_create_available"] is True and expected_ext in good_qc["quick_create_url"]
    assert good_qc["quick_create_url"].startswith("https://eu-north-1.console.aws.amazon.com/cloudformation/home")


def test_us203_deterministic_zip_and_ssrf_pinned_put_protection():
    z1, sha1, cnt1 = build_deterministic_zip({"b.txt": b"two", "index.html": b"<h1>Hi</h1>"})
    z2, sha2, cnt2 = build_deterministic_zip({"index.html": b"<h1>Hi</h1>", "b.txt": b"two"})
    assert z1 == z2 and sha1 == sha2 and cnt1 == cnt2 == 2
    with zipfile.ZipFile(BytesIO(z1)) as zf:
        assert all(info.date_time == ZIP_FIXED_TIMESTAMP for info in zf.infolist())

    for bad_files in (
        {}, {"../escape.html": b"x"}, {"/etc/passwd": b"x"}, {".env": b"SECRET=1"},
        {"huge.bin": b"x" * (MAX_SINGLE_FILE_BYTES + 1)}, {f"f{i}.txt": b"a" for i in range(MAX_DEPLOY_FILES + 1)},
    ):
        with pytest.raises(AwsAmplifyHostingError):
            build_deterministic_zip(bad_files)

    ok_transport = httpx.MockTransport(lambda req: httpx.Response(200))
    for bad_url in (
        "http://bucket.s3.amazonaws.com/a.zip", "https://169.254.169.254/latest/meta-data/",
        "https://amazonaws.com.evil.test/a.zip", "https://evil.test/upload.zip",
        "https://user:pass@bucket.s3.amazonaws.com/a.zip",
    ):
        with pytest.raises(AwsAmplifyHostingError, match="untrusted upload URL"):
            asyncio.run(auth_mod.send_pinned_aws_put(bad_url, z1, transport=ok_transport))

    redir_transport = httpx.MockTransport(lambda req: httpx.Response(302, headers={"Location": "https://evil.test/x"}))
    with pytest.raises(AwsAmplifyHostingError, match="redirect"):
        asyncio.run(auth_mod.send_pinned_aws_put(SAMPLE_UPLOAD_URL, z1, transport=redir_transport))

    assert asyncio.run(auth_mod.send_pinned_aws_put(SAMPLE_UPLOAD_URL, z1, transport=ok_transport)).status_code == 200


def test_us203_provider_preview_and_fail_closed_promote():
    ws_id = str(uuid.uuid4())
    cred_data = {
        "region": "eu-north-1", "app_id": SAMPLE_APP_ID, "auth_mode": "iam_keys",
        "access_key_id": SAMPLE_AKIA, "secret_access_key": SAMPLE_SECRET,
        "preview_branch": "preview", "live_branch": "main",
    }
    uploaded: List[bytes] = []
    transport = httpx.MockTransport(lambda req: (uploaded.append(req.content), httpx.Response(200))[1])
    fake_client = _FakeAmplifyClient()
    provider = AwsAmplifyHostingProvider(client_factory=lambda _c: fake_client, transport=transport, poll_interval=0.0)
    assert isinstance(provider, DeployTargetProvider)

    files = {"index.html": b"<h1>Hello Amplify</h1>"}
    prev = asyncio.run(provider.deploy_preview(cred_data, files, workspace_id=ws_id))
    assert prev.preview_url == f"https://preview.{SAMPLE_APP_ID}.amplifyapp.com/" and len(uploaded) == 1

    calls_before = len(fake_client.calls)
    for bad_grant in (
        None,
        PromotionApproval("g1", False, ws_id, ws_id),
        PromotionApproval("", True, ws_id, ws_id),
        PromotionApproval("g1", True, ws_id, str(uuid.uuid4())),
    ):
        with pytest.raises(AwsAmplifyHostingError, match="approval"):
            asyncio.run(provider.promote_live(
                cred_data, prev, requested_version_ref=prev.version_ref, approval_grant=bad_grant, files=files,
            ))
    good_grant = PromotionApproval("grant-42", True, ws_id, ws_id)
    with pytest.raises(AwsAmplifyHostingError, match="SHA-256"):
        asyncio.run(provider.promote_live(
            cred_data, prev, requested_version_ref=prev.version_ref, approval_grant=good_grant,
            files={"index.html": b"<h1>TAMPERED</h1>"},
        ))
    assert len(fake_client.calls) == calls_before

    live = asyncio.run(provider.promote_live(
        cred_data, prev, requested_version_ref=prev.version_ref, approval_grant=good_grant, files=files,
    ))
    assert live.live_url == f"https://main.{SAMPLE_APP_ID}.amplifyapp.com/"


def test_us203_provider_probe_scp_summary_and_cnames():
    ws_id = str(uuid.uuid4())
    cred_data = {
        "region": "eu-north-1", "app_id": SAMPLE_APP_ID, "auth_mode": "iam_keys",
        "access_key_id": SAMPLE_AKIA, "secret_access_key": SAMPLE_SECRET,
        "preview_branch": "preview", "live_branch": "main", "custom_domain": "example.com",
    }
    provider = AwsAmplifyHostingProvider(client_factory=lambda _c: _FakeAmplifyClient())
    ok_probe = asyncio.run(provider.validate_credential(cred_data, workspace_id=ws_id))
    assert ok_probe.ok is True and ok_probe.details["region"] == "eu-north-1"

    scp_prov = AwsAmplifyHostingProvider(client_factory=lambda _c: _FakeAmplifyClient(fail_scp=True))
    scp_probe = asyncio.run(scp_prov.validate_credential(cred_data, workspace_id=ws_id))
    assert scp_probe.ok is False and scp_probe.details["code"] == "AWS_SCP_DENIED"

    row = SimpleNamespace(id=77, name="My Amplify", environment="production", source_kind="internal_encrypted", test_status="passed", is_active=True, created_at=None, updated_at=None)
    summary = provider.summarize_credential(row, cred_data)
    dumped = json.dumps(summary.to_dict())
    assert SAMPLE_SECRET not in dumped and SAMPLE_AKIA not in dumped
    assert summary.metadata["custom_domain"] == "example.com"

    cnames = asyncio.run(provider.get_custom_domain_cnames(cred_data, workspace_id=ws_id))
    assert cnames["domain_status"] == "PENDING_VERIFICATION" and len(cnames["records"]) == 3
    assert cnames["records"][0]["purpose"] == "acm_verification" and cnames["records"][1]["name"] == "www.example.com"


# ---------------------------------------------------------------------------
# Lockstep registration, redaction, guided setup & Wave 2 HTTP endpoints
# ---------------------------------------------------------------------------

def test_us203_lockstep_registration_redaction_and_guided_setup_pinning():
    assert is_hosting_provider(AWS_AMPLIFY_PROVIDER_ID)
    assert isinstance(get_hosting_provider(AWS_AMPLIFY_PROVIDER_ID), AwsAmplifyHostingProvider)
    assert AWS_AMPLIFY_PROVIDER_ID in spec_by_type_name()
    assert AWS_AMPLIFY_PROVIDER_ID in setup_manifests_map()
    assert AWS_AMPLIFY_PROVIDER_ID in REAL_TESTABLE_TYPES
    assert hasattr(CredentialTester, "_test_aws_amplify_hosting")

    redacted = _redact_credential_data(
        AWS_AMPLIFY_PROVIDER_ID,
        {"region": "eu-north-1", "app_id": SAMPLE_APP_ID, "secret_access_key": SAMPLE_SECRET, "session_token": "tok"},
    )
    assert "secret_access_key" not in redacted and "session_token" not in redacted
    assert redacted["app_id"] == SAMPLE_APP_ID

    pinned = _validate_aws_amplify_fields({
        "region": "EU-NORTH-1", "app_id": SAMPLE_APP_ID, "role_arn": SAMPLE_ROLE_ARN,
        "access_key_id": SAMPLE_AKIA, "secret_access_key": SAMPLE_SECRET,
    })
    assert pinned["auth_mode"] == "assume_role" and "secret_access_key" not in pinned
    assert pinned["preview_branch"] == "preview" and pinned["live_branch"] == "main"

    with pytest.raises(HTTPException) as exc_info:
        _validate_aws_amplify_fields({
            "region": "eu-north-1", "app_id": SAMPLE_APP_ID, "role_arn": SAMPLE_ROLE_ARN,
            "preview_branch": "main", "live_branch": "main",
        })
    assert exc_info.value.status_code == 400


def test_us205_http_routes_setup_meta_template_and_custom_domain(monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    monkeypatch.setattr(config, "CREDENTIAL_ENCRYPTION_KEY", Fernet.generate_key().decode())
    fake_client = _FakeAmplifyClient()
    monkeypatch.setattr(
        "services.deploy_targets.aws_amplify_hosting.boto3.client",
        lambda *_a, **_kw: fake_client,
    )
    with SessionLocal() as db:
        ws_a, cred_a, users_a = _seed_ws_users_and_amplify(db, pdlc_enabled=True)
        ws_b, cred_b, _ = _seed_ws_users_and_amplify(db, pdlc_enabled=True)
        ws_off, _, users_off = _seed_ws_users_and_amplify(db, pdlc_enabled=False)
        db.commit()
        ws_a_id, cred_a_id, cred_b_id, ws_off_id = ws_a.id, str(cred_a.id), str(cred_b.id), ws_off.id

    owner_a = _make_client(ws_a_id, users_a["owner"])
    viewer_a = _make_client(ws_a_id, users_a["viewer"])
    server_key = _make_client(ws_a_id, None, auth_type="api_key")
    owner_off = _make_client(ws_off_id, users_off["owner"])

    assert server_key.get("/api/v1/pdlc/deploy-targets/aws-amplify/setup-meta").status_code == 403
    assert viewer_a.get("/api/v1/pdlc/deploy-targets/aws-amplify/setup-meta").status_code == 403
    assert owner_off.get("/api/v1/pdlc/deploy-targets/aws-amplify/setup-meta").status_code == 403

    meta_resp = owner_a.get("/api/v1/pdlc/deploy-targets/aws-amplify/setup-meta?region=eu-north-1")
    assert meta_resp.status_code == 200
    meta = meta_resp.json()
    assert set(meta) == {
        "provider", "external_id", "quick_create_available", "quick_create_url",
        "default_region", "recommended_regions", "template_download_url", "cli_deploy_command",
    }
    assert meta["provider"] == AWS_AMPLIFY_PROVIDER_ID
    assert meta["external_id"] == auth_mod.derive_workspace_external_id(ws_a_id)

    assert viewer_a.get("/api/v1/pdlc/deploy-targets/aws-amplify/cloudformation-template").status_code == 403
    tpl_resp = owner_a.get("/api/v1/pdlc/deploy-targets/aws-amplify/cloudformation-template")
    assert tpl_resp.status_code == 200 and "text/yaml" in tpl_resp.headers["content-type"]
    assert "AWSTemplateFormatVersion" in tpl_resp.text and "s3:" not in tpl_resp.text.lower()

    dom_resp = viewer_a.get(f"/api/v1/pdlc/deploy-targets/{cred_a_id}/custom-domain")
    assert dom_resp.status_code == 200
    dom = dom_resp.json()
    assert dom["target_id"] == cred_a_id and dom["domain_name"] == "example.com" and len(dom["records"]) == 3
    assert owner_a.get(f"/api/v1/pdlc/deploy-targets/{cred_b_id}/custom-domain").status_code == 404
    assert server_key.get(f"/api/v1/pdlc/deploy-targets/{cred_a_id}/custom-domain").status_code == 403
    sdk_key = _make_client(ws_a_id, None, auth_type="sdk_key")
    assert sdk_key.get("/api/v1/pdlc/deploy-targets/aws-amplify/setup-meta").status_code == 403
    assert sdk_key.get("/api/v1/pdlc/deploy-targets/aws-amplify/cloudformation-template").status_code == 403
    assert sdk_key.get(f"/api/v1/pdlc/deploy-targets/{cred_a_id}/custom-domain").status_code == 403

    # Issue #2255: local anonymous operator (AUTH_EDITION=local, LOCAL_REMOTE_ACCESS=off|open) is allowed.
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    local_op = _make_client(ws_a_id, SimpleNamespace(id=0, clerk_user_id=None, email="local@automatos.local", system_role="super_admin"), auth_type="anonymous")
    assert local_op.get("/api/v1/pdlc/deploy-targets/aws-amplify/setup-meta").status_code == 200
    assert local_op.get("/api/v1/pdlc/deploy-targets/aws-amplify/cloudformation-template").status_code == 200
    assert local_op.get(f"/api/v1/pdlc/deploy-targets/{cred_a_id}/custom-domain").status_code == 200
