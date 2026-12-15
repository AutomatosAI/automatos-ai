"""PRD-309 Wave 1 tests: External Secret Sources, Credential Store Hardening, used_by & GDPR Art. 17."""
from __future__ import annotations

import json
import os
import sys
import uuid
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

_ORCH = Path(__file__).resolve().parents[1]
if str(_ORCH) not in sys.path:
    sys.path.insert(0, str(_ORCH))

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

from api import credentials as credentials_api  # noqa: E402
from config import config  # noqa: E402
from core import editions  # noqa: E402
from core.credentials.external_sources import (  # noqa: E402
    ExternalSourceValidationError,
    SOURCE_AWS_SM,
    SOURCE_AZURE_KV,
    SOURCE_INTERNAL,
    compute_actor_hash,
    map_remote_secret_to_fields,
    scrub_audit_metadata,
    split_plain_and_secret_flags,
    validate_external_source_config,
)
from core.credentials.providers import aws_sm  # noqa: E402
from core.credentials.resolver import CredentialResolver  # noqa: E402
from core.credentials.rotation import get_encrypted_stores  # noqa: E402
from core.credentials.service import (  # noqa: E402
    CredentialInUseError,
    CredentialStore,
)
from core.credentials.types import get_credential_type_by_name  # noqa: E402
from core.database.database import get_db  # noqa: E402
from core.models.credentials import CredentialUse  # noqa: E402
from core.security.outbound_allow import ALLOWABLE_PRIVATE_PURPOSES, OUTBOUND_PURPOSES  # noqa: E402
from services import workspace_purge  # noqa: E402

BASIC_AUTH_SCHEMA = [
    {"name": "username", "displayName": "Username", "type": "string", "required": True},
    {"name": "password", "displayName": "Password", "type": "password", "required": True, "typeOptions": {"password": True}},
]
BEARER_SCHEMA = [
    {"name": "token", "displayName": "Bearer Token", "type": "password", "required": True, "typeOptions": {"password": True}},
]

WS_A = uuid.UUID("11111111-1111-1111-1111-111111111111")
WS_B = uuid.UUID("22222222-2222-2222-2222-222222222222")


# ---------------------------------------------------------------------------
# 1. Outbound purpose, rotation registration & seeded telemetry types
# ---------------------------------------------------------------------------

def test_vault_outbound_purpose_and_rotation_and_seeded_types():
    assert "vault" in OUTBOUND_PURPOSES
    assert "vault" in ALLOWABLE_PRIVATE_PURPOSES

    store_names = {s.name for s in get_encrypted_stores()}
    assert "telemetry_datasources.credential_encrypted" in store_names

    seed_path = _ORCH / "core" / "database" / "credential_types_seed.json"
    seed_names = {row["name"] for row in json.loads(seed_path.read_text(encoding="utf-8"))}
    for name in ("telemetry_bearer_token", "telemetry_basic_auth", "telemetry_custom_header"):
        assert get_credential_type_by_name(name) is not None
        assert name in seed_names


# ---------------------------------------------------------------------------
# 2. AWS Secrets Manager validation & deny-list hardening
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_arn",
    [
        "arn:aws:secretsmanager:eu-north-1:123456789012:secret:atm/dev/database-application",
        "arn:aws:secretsmanager:eu-north-1:123456789012:secret:ATM/dev/credential-key",
        "arn:aws:secretsmanager:eu-north-1:123456789012:secret:/atm/prod/token",
        "arn:aws:secretsmanager:eu-north-1:123456789012:secret:atm-admin/dev/root",
        "not-an-arn",
    ],
)
def test_aws_sm_refuses_platform_prefixes_and_bad_arns(monkeypatch, bad_arn):
    monkeypatch.setattr(config, "EXTERNAL_VAULT_DENY_AWS_PREFIXES", "")
    with pytest.raises(ExternalSourceValidationError):
        validate_external_source_config(
            SOURCE_AWS_SM,
            {
                "secret_arn": bad_arn,
                "region": "eu-north-1",
                "role_arn": "arn:aws:iam::123456789012:role/customer-prom-reader",
            },
            BEARER_SCHEMA,
            workspace_id=WS_A,
        )


def test_aws_sm_enforces_region_match_role_restrictions_and_multi_person_role_required(monkeypatch):
    valid_arn = "arn:aws:secretsmanager:eu-north-1:123456789012:secret:customer/prom-token"

    # Region mismatch refused
    with pytest.raises(ExternalSourceValidationError, match="must match"):
        validate_external_source_config(
            SOURCE_AWS_SM,
            {
                "secret_arn": valid_arn,
                "region": "us-east-1",
                "role_arn": "arn:aws:iam::123456789012:role/customer-reader",
            },
            BEARER_SCHEMA,
            workspace_id=WS_A,
        )

    # Platform role paths/prefixes refused
    for bad_role in (
        "arn:aws:iam::123456789012:role/automatos/atm-dev-secrets",
        "arn:aws:iam::123456789012:role/automatos-bootstrap/automatos-apply",
        "arn:aws:iam::123456789012:role/atm-dev-api",
        "arn:aws:iam::123456789012:role/automatos-breakglass",
    ):
        with pytest.raises(ExternalSourceValidationError, match="platform IAM role"):
            validate_external_source_config(
                SOURCE_AWS_SM,
                {"secret_arn": valid_arn, "role_arn": bad_role},
                BEARER_SCHEMA,
                workspace_id=WS_A,
            )

    # Multi-person edition requires role_arn
    ent_edition = SimpleNamespace(multi_person=True, hosts_automatos_cloud=False)
    monkeypatch.setattr(editions, "current", lambda: ent_edition)
    with pytest.raises(ExternalSourceValidationError, match="role_arn is required"):
        validate_external_source_config(
            SOURCE_AWS_SM,
            {"secret_arn": valid_arn},
            BEARER_SCHEMA,
            workspace_id=WS_A,
        )

    # Secret fields refused inside plain_fields
    with pytest.raises(ExternalSourceValidationError, match="Secret field 'password'"):
        validate_external_source_config(
            SOURCE_AWS_SM,
            {
                "secret_arn": valid_arn,
                "role_arn": "arn:aws:iam::123456789012:role/customer-reader",
                "plain_fields": {"username": "prom", "password": "leaked"},
            },
            BASIC_AUTH_SCHEMA,
            workspace_id=WS_A,
        )

    # Valid config accepted & canonicalized
    cfg = validate_external_source_config(
        SOURCE_AWS_SM,
        {
            "secret_arn": valid_arn,
            "role_arn": "arn:aws:iam::123456789012:role/customer-reader",
            "json_key": "current",
            "plain_fields": {"username": "prom"},
        },
        BASIC_AUTH_SCHEMA,
        workspace_id=WS_A,
    )
    assert cfg["region"] == "eu-north-1"
    assert cfg["plain_fields"] == {"username": "prom"}
    assert cfg["json_key"] == "current"


# ---------------------------------------------------------------------------
# 3. Azure Key Vault validation, SaaS refusal, ARM ID deny-list & allowlist
# ---------------------------------------------------------------------------

def test_azure_kv_refuses_saas_platform_vault_uami_override_and_missing_allowlist(monkeypatch):
    # SaaS unconditionally refused
    saas = SimpleNamespace(multi_person=True, hosts_automatos_cloud=True)
    monkeypatch.setattr(editions, "current", lambda: saas)
    with pytest.raises(ExternalSourceValidationError, match="not supported on Automatos Cloud SaaS"):
        validate_external_source_config(
            SOURCE_AZURE_KV,
            {"vault_url": "https://cust-vault.vault.azure.net", "secret_name": "prom-token"},
            BEARER_SCHEMA,
            workspace_id=WS_A,
        )

    ent = SimpleNamespace(multi_person=True, hosts_automatos_cloud=False)
    monkeypatch.setattr(editions, "current", lambda: ent)
    monkeypatch.setattr(
        config,
        "EXTERNAL_VAULT_DENY_AZURE_VAULTS",
        "/subscriptions/0000/resourceGroups/rg-atm/providers/Microsoft.KeyVault/vaults/kv-atm-dev-sec",
    )
    monkeypatch.setattr(
        config,
        "EXTERNAL_VAULT_AZURE_WORKSPACE_ALLOWLIST",
        json.dumps({str(WS_A): [{"vault_url": "https://cust-vault.vault.azure.net", "secret_prefix": "prom-"}]}),
    )

    # User-supplied managed_identity_client_id refused
    with pytest.raises(ExternalSourceValidationError, match="managed_identity_client_id"):
        validate_external_source_config(
            SOURCE_AZURE_KV,
            {
                "vault_url": "https://cust-vault.vault.azure.net",
                "secret_name": "prom-token",
                "managed_identity_client_id": "00000000-0000-0000-0000-000000000001",
            },
            BEARER_SCHEMA,
            workspace_id=WS_A,
        )

    # Uppercase platform vault URL normalized & refused against ARM ID deny-list
    with pytest.raises(ExternalSourceValidationError, match="platform-reserved Key Vault"):
        validate_external_source_config(
            SOURCE_AZURE_KV,
            {"vault_url": "https://KV-ATM-DEV-SEC.vault.azure.net/", "secret_name": "db-app"},
            BEARER_SCHEMA,
            workspace_id=WS_A,
        )

    # Cross-workspace WS_B refused by allowlist
    with pytest.raises(ExternalSourceValidationError, match="not authorized"):
        validate_external_source_config(
            SOURCE_AZURE_KV,
            {"vault_url": "https://cust-vault.vault.azure.net", "secret_name": "prom-token"},
            BEARER_SCHEMA,
            workspace_id=WS_B,
        )

    # Wrong prefix refused for WS_A
    with pytest.raises(ExternalSourceValidationError, match="outside this workspace's allowlist"):
        validate_external_source_config(
            SOURCE_AZURE_KV,
            {"vault_url": "https://cust-vault.vault.azure.net", "secret_name": "other-secret"},
            BEARER_SCHEMA,
            workspace_id=WS_A,
        )

    # Valid customer vault accepted & canonicalized lowercase
    cfg = validate_external_source_config(
        SOURCE_AZURE_KV,
        {"vault_url": "https://CUST-VAULT.vault.azure.net/", "secret_name": "prom-token"},
        BEARER_SCHEMA,
        workspace_id=WS_A,
    )
    assert cfg["vault_url"] == "https://cust-vault.vault.azure.net"


# ---------------------------------------------------------------------------
# 4. AWS STS AssumeRole ExternalId & Remote Secret Mapping
# ---------------------------------------------------------------------------

def test_aws_sm_provider_passes_workspace_external_id_and_maps_fields():
    fake_sts = MagicMock()
    fake_sts.assume_role.return_value = {
        "Credentials": {"AccessKeyId": "ASIA...", "SecretAccessKey": "sec", "SessionToken": "tok"}
    }
    fake_sm = MagicMock()
    fake_sm.get_secret_value.return_value = {"SecretString": json.dumps({"current": "s3cr3t-token"})}

    def fake_client(service, **kwargs):
        return fake_sts if service == "sts" else fake_sm

    with patch("boto3.client", side_effect=fake_client):
        result = aws_sm.fetch_aws_secret_sync(
            {
                "secret_arn": "arn:aws:secretsmanager:eu-north-1:123456789012:secret:cust/prom",
                "region": "eu-north-1",
                "role_arn": "arn:aws:iam::123456789012:role/cust-reader",
                "json_key": "current",
                "plain_fields": {"username": "metrics"},
            },
            BASIC_AUTH_SCHEMA,
            workspace_id=WS_A,
        )

    assert fake_sts.assume_role.call_args.kwargs["ExternalId"] == str(WS_A)
    assert fake_sts.assume_role.call_args.kwargs["DurationSeconds"] == 900
    assert result == {"username": "metrics", "password": "s3cr3t-token"}


def test_map_remote_secret_field_map():
    mapped = map_remote_secret_to_fields(
        json.dumps({"pw": "p1"}),
        {"plain_fields": {"username": "u1"}, "field_map": {"password": "pw"}},
        BASIC_AUTH_SCHEMA,
    )
    assert mapped == {"username": "u1", "password": "p1"}


# ---------------------------------------------------------------------------
# 5. API Hardening: Zero Secret Readback, NO_KEY, 409 used_by, Partial Merge
# ---------------------------------------------------------------------------

def _make_api_client(ctx, store):
    app = FastAPI()
    app.include_router(credentials_api.router)
    app.dependency_overrides[credentials_api.get_request_context_hybrid] = lambda: ctx
    app.dependency_overrides[credentials_api.get_credential_store] = lambda: store
    app.dependency_overrides[get_db] = lambda: MagicMock()
    return TestClient(app)


def test_get_credential_never_returns_plaintext_secrets_and_includes_used_by(monkeypatch):
    from core.credentials.encryption import get_encryption_service

    enc = get_encryption_service()
    secret_val = "super-secret-password-never-returned"
    cred = SimpleNamespace(
        id=10,
        name="Prom Basic",
        credential_type_id=424,
        workspace_id=WS_A,
        source_kind=SOURCE_INTERNAL,
        external_source_config=None,
        encrypted_data=enc.encrypt_dict({"username": "prom-user", "password": secret_val}),
        environment="production",
        description=None,
        tags=[],
        is_active=True,
        expires_at=None,
        last_tested=None,
        test_status="not_tested",
        test_message=None,
        created_by="u1",
        created_at=datetime.utcnow(),
        updated_at=datetime.utcnow(),
    )
    cred_type = SimpleNamespace(
        id=424, name="telemetry_basic_auth", display_name="Telemetry Basic Auth", schema_definition=BASIC_AUTH_SCHEMA
    )
    store = MagicMock()
    store.db = MagicMock()
    store.encryption_service = enc
    store.get_credential.return_value = cred
    store.get_credential_type.return_value = cred_type
    monkeypatch.setattr(
        credentials_api,
        "list_credential_usages",
        lambda db, cid, ws: [CredentialUse(kind="telemetry_datasource", id="ds-1", name="AMP (prometheus)", href="/tools#telemetry-datasources")],
    )

    ctx = SimpleNamespace(workspace_id=WS_A, auth_type="anonymous", user=SimpleNamespace(id="u1", system_role="user"))
    resp = _make_api_client(ctx, store).get("/api/credentials/10")
    assert resp.status_code == 200
    body = resp.json()
    assert secret_val not in resp.text
    assert body["credential_data"] is None
    assert body["plain_fields"] == {"username": "prom-user"}
    assert body["secrets_set"] == ["password"]
    assert body["used_by"][0]["name"] == "AMP (prometheus)"


@pytest.mark.parametrize("auth_type", ["sdk_key", "api_key"])
def test_server_and_api_keys_refused_with_403(auth_type):
    store = MagicMock()
    ctx = SimpleNamespace(workspace_id=WS_A, auth_type=auth_type, user=SimpleNamespace(id="bot", system_role="admin"))
    resp = _make_api_client(ctx, store).get("/api/credentials/10")
    assert resp.status_code == 403


def test_delete_in_use_returns_409_conflict():
    cred = SimpleNamespace(id=10, workspace_id=WS_A)
    store = MagicMock()
    store.get_credential.return_value = cred
    store.delete_credential.side_effect = CredentialInUseError(
        [CredentialUse(kind="telemetry_datasource", id="ds-1", name="AMP (prometheus)", href="/tools#telemetry-datasources")]
    )
    ctx = SimpleNamespace(workspace_id=WS_A, auth_type="anonymous", user=SimpleNamespace(id="u1", system_role="user"))
    resp = _make_api_client(ctx, store).delete("/api/credentials/10")
    assert resp.status_code == 409
    assert resp.json()["detail"]["used_by"][0]["id"] == "ds-1"


def test_partial_merge_preserves_untouched_secrets_and_supports_clear():
    from core.credentials.encryption import get_encryption_service

    enc = get_encryption_service()
    cred = SimpleNamespace(
        id=1,
        source_kind=SOURCE_INTERNAL,
        encrypted_data=enc.encrypt_dict({"username": "old-user", "password": "kept-password"}),
        test_status="passed",
    )
    cred_type = SimpleNamespace(name="telemetry_basic_auth", schema_definition=BASIC_AUTH_SCHEMA)
    store = CredentialStore(MagicMock())
    store._apply_credential_data_update(cred, cred_type, {"username": "new-user"})
    after = enc.decrypt_dict(cred.encrypted_data)
    assert after == {"username": "new-user", "password": "kept-password"}
    assert cred.test_status == "not_tested"


def test_delete_external_vault_credential_never_writes_encrypted_data(monkeypatch):
    cred = SimpleNamespace(
        id=99,
        name="Ext Prom",
        workspace_id=WS_A,
        source_kind=SOURCE_AWS_SM,
        encrypted_data=None,
    )
    db = MagicMock()
    store = CredentialStore(db)
    monkeypatch.setattr(store, "get_credential", lambda cid: cred)
    monkeypatch.setattr("core.credentials.service.list_credential_usages", lambda d, cid, ws: [])
    store.delete_credential(99, user_id="u1")
    assert cred.encrypted_data is None


# ---------------------------------------------------------------------------
# 6. Cache isolation & GDPR Art. 17 retention/scrub
# ---------------------------------------------------------------------------

def test_resolver_cache_is_workspace_isolated_and_invalidates_on_updated_at():
    resolver = CredentialResolver()
    t1 = datetime(2026, 12, 15, 10, 0, 0)
    t2 = datetime(2026, 12, 15, 10, 1, 0)
    k_a1 = resolver._id_cache_key(WS_A, 1, t1)
    k_a2 = resolver._id_cache_key(WS_A, 1, t2)
    k_b1 = resolver._id_cache_key(WS_B, 1, t1)

    resolver._put_id_cached(k_a1, {"token": "a1"}, resolver._external_ttl())
    resolver._put_id_cached(k_b1, {"token": "b1"}, resolver._external_ttl())

    assert resolver._get_id_cached(k_a2) is None  # updated_at bump invalidates immediately
    resolver.clear_cache(workspace_id=WS_A)
    assert resolver._get_id_cached(k_a1) is None
    assert resolver._get_id_cached(k_b1) == {"token": "b1"}  # WS_B untouched


def test_gdpr_purge_skips_and_scrubs_credential_audit_logs():
    assert "credential_audit_logs" in workspace_purge._PURGE_SKIP_TABLES
    h = compute_actor_hash("user-123")
    assert h is not None and len(h) == 64
    scrubbed = scrub_audit_metadata({"source_kind": "aws_secrets_manager", "email": "a@b.com", "ip_address": "1.2.3.4"})
    assert scrubbed == {"source_kind": "aws_secrets_manager"}
    plain, secrets = split_plain_and_secret_flags(BASIC_AUTH_SCHEMA, {"username": "u", "password": "p"})
    assert plain == {"username": "u"} and secrets == ["password"]


# ---------------------------------------------------------------------------
# 7. Azure Key Vault provider & workspace-scoped audit logs
# ---------------------------------------------------------------------------

def test_azure_kv_provider_requires_workload_identity_env(monkeypatch):
    from core.credentials.providers import azure_kv

    monkeypatch.setattr(azure_kv.config, "AZURE_TENANT_ID", "")
    monkeypatch.setattr(azure_kv.config, "AZURE_CLIENT_ID", "")
    monkeypatch.setattr(azure_kv.config, "AZURE_FEDERATED_TOKEN_FILE", "")
    cfg = {
        "vault_url": "https://cust-kv.vault.azure.net",
        "secret_name": "prom-bearer",
    }
    with pytest.raises(ExternalSourceValidationError, match="Workload Identity"):
        azure_kv.fetch_azure_secret_sync(cfg, BEARER_SCHEMA)


@pytest.mark.asyncio
async def test_azure_kv_async_uses_pinned_identity_and_vault_purposes(tmp_path, monkeypatch):
    from core.credentials.providers import azure_kv
    from core.security.web_access import OutboundTarget

    token_file = tmp_path / "azure-identity-token"
    token_file.write_text("projected-oidc-jwt", encoding="utf-8")
    monkeypatch.setattr(azure_kv.config, "AZURE_TENANT_ID", "11111111-1111-1111-1111-111111111111")
    monkeypatch.setattr(azure_kv.config, "AZURE_CLIENT_ID", "22222222-2222-2222-2222-222222222222")
    monkeypatch.setattr(azure_kv.config, "AZURE_FEDERATED_TOKEN_FILE", str(token_file))

    resolved_purposes = []

    async def fake_resolve(url, *, purpose, enforce_switch=True):
        resolved_purposes.append((url, purpose, enforce_switch))
        return OutboundTarget(True, "OK", "resolved.example", "203.0.113.10", 443)

    monkeypatch.setattr(azure_kv, "resolve_outbound_async", fake_resolve)

    seen_follow_redirects = []

    class FakeResp:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self._payload = payload

        def json(self):
            return self._payload

    class FakeAsyncClient:
        def __init__(self, **kwargs):
            seen_follow_redirects.append(kwargs.get("follow_redirects"))

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def build_request(self, method, url, **kwargs):
            return SimpleNamespace(method=method, url=url, kwargs=kwargs)

        async def send(self, req):
            if req.method == "POST":
                return FakeResp(200, {"access_token": "kv-access-token"})
            return FakeResp(200, {"value": "kv-secret-bearer"})

    monkeypatch.setattr(azure_kv.httpx, "AsyncClient", FakeAsyncClient)

    cfg = {
        "vault_url": "https://cust-kv.vault.azure.net",
        "secret_name": "prom-bearer",
    }
    resolved = await azure_kv.fetch_azure_secret_async(cfg, BEARER_SCHEMA)
    assert resolved == {"token": "kv-secret-bearer"}
    assert seen_follow_redirects == [False]
    assert [p for _, p, _ in resolved_purposes] == ["identity", "vault"]
    assert all(sw is False for _, _, sw in resolved_purposes)


@pytest.mark.asyncio
async def test_audit_logs_endpoint_filters_by_workspace():
    from api.credentials import get_audit_logs

    captured = {}

    class FakeStore:
        def get_audit_logs(self, *, workspace_id, credential_id=None, action=None, limit=100):
            captured["workspace_id"] = workspace_id
            captured["credential_id"] = credential_id
            captured["action"] = action
            captured["limit"] = limit
            return [
                SimpleNamespace(
                    id=1,
                    credential_id=42,
                    workspace_id=workspace_id,
                    action="resolve_external",
                    user_id=None,
                    actor_hash="a" * 64,
                    ip_address=None,
                    success=True,
                    error_message=None,
                    audit_metadata={"source_kind": "aws_secrets_manager"},
                    created_at=datetime(2026, 12, 15, 12, 0, 0),
                )
            ]

    ctx = SimpleNamespace(workspace_id=WS_A)
    rows = await get_audit_logs(
        credential_id=42,
        action="resolve_external",
        limit=50,
        ctx=ctx,
        store=FakeStore(),
    )
    assert captured == {
        "workspace_id": WS_A,
        "credential_id": 42,
        "action": "resolve_external",
        "limit": 50,
    }
    assert len(rows) == 1
    assert rows[0].action == "resolve_external"
    assert rows[0].workspace_id == str(WS_A)


# ---------------------------------------------------------------------------
# 8. Pass 1 adversarial review regression tests
# ---------------------------------------------------------------------------

def test_aws_refuses_pod_own_role_and_nested_automatos_path(monkeypatch):
    monkeypatch.setattr("core.credentials.external_sources.config.AWS_ROLE_ARN", "arn:aws:iam::123456789012:role/custom-pod")
    for bad_role in (
        "arn:aws:iam::123456789012:role/custom-pod",
        "arn:aws:iam::123456789012:role/org/automatos/reader",
    ):
        with pytest.raises(ExternalSourceValidationError, match="Automatos"):
            validate_external_source_config(
                SOURCE_AWS_SM,
                {
                    "secret_arn": "arn:aws:secretsmanager:eu-north-1:123456789012:secret:app/prom-Ab12Cd",
                    "role_arn": bad_role,
                },
                BEARER_SCHEMA,
                workspace_id=WS_A,
            )


def test_external_source_rejects_arbitrary_plain_fields_and_missing_required_plain_and_null_ws(monkeypatch):
    with pytest.raises(ExternalSourceValidationError, match="Unknown non-secret field"):
        validate_external_source_config(
            SOURCE_AWS_SM,
            {
                "secret_arn": "arn:aws:secretsmanager:eu-north-1:123456789012:secret:app/prom-Ab12Cd",
                "role_arn": "arn:aws:iam::123456789012:role/customer-secrets",
                "plain_fields": {"rogue_plaintext": "leak"},
            },
            BEARER_SCHEMA,
            workspace_id=WS_A,
        )

    with pytest.raises(ExternalSourceValidationError, match="Required non-secret field 'username'"):
        validate_external_source_config(
            SOURCE_AWS_SM,
            {
                "secret_arn": "arn:aws:secretsmanager:eu-north-1:123456789012:secret:app/prom-Ab12Cd",
                "role_arn": "arn:aws:iam::123456789012:role/customer-secrets",
                "plain_fields": {},
            },
            BASIC_AUTH_SCHEMA,
            workspace_id=WS_A,
        )

    monkeypatch.setattr(
        "core.credentials.external_sources.editions.current",
        lambda: SimpleNamespace(multi_person=True, hosts_automatos_cloud=False),
    )
    with pytest.raises(ExternalSourceValidationError, match="workspace_id"):
        validate_external_source_config(
            SOURCE_AWS_SM,
            {
                "secret_arn": "arn:aws:secretsmanager:eu-north-1:123456789012:secret:app/prom-Ab12Cd",
                "role_arn": "arn:aws:iam::123456789012:role/customer-secrets",
            },
            BEARER_SCHEMA,
            workspace_id=None,
        )


def test_partial_merge_ignores_empty_secret_and_validates_clear_secrets():
    from core.credentials.encryption import get_encryption_service
    from core.credentials.service import CredentialValidationError

    enc = get_encryption_service()
    cred = SimpleNamespace(
        id=22,
        encrypted_data=enc.encrypt_dict({"username": "u1", "password": "kept-password"}),
        test_status="passed",
    )
    cred_type = SimpleNamespace(name="telemetry_basic_auth", schema_definition=BASIC_AUTH_SCHEMA)
    store = CredentialStore(MagicMock())

    # Empty string for secret key must preserve existing encrypted secret
    store._apply_credential_data_update(cred, cred_type, {"username": "u2", "password": ""})
    assert enc.decrypt_dict(cred.encrypted_data) == {"username": "u2", "password": "kept-password"}

    # Non-secret key in clear_secrets must be refused
    with pytest.raises(CredentialValidationError, match="clear_secrets"):
        store._apply_credential_data_update(cred, cred_type, {}, clear_secrets=["username"])


def test_recursive_scrub_audit_metadata_and_azure_case_insensitive_prefix(monkeypatch):
    scrubbed = scrub_audit_metadata({
        "source_kind": "aws_secrets_manager",
        "nested": {"email": "x@y.com", "user_id": "u1", "keep": "ok"},
        "items": [{"ip_address": "10.0.0.1", "name": "safe"}],
    })
    assert scrubbed == {
        "source_kind": "aws_secrets_manager",
        "nested": {"keep": "ok"},
        "items": [{"name": "safe"}],
    }

    monkeypatch.setattr(
        "core.credentials.external_sources.editions.current",
        lambda: SimpleNamespace(multi_person=True, hosts_automatos_cloud=False),
    )
    monkeypatch.setattr(
        "core.credentials.external_sources.config.EXTERNAL_VAULT_AZURE_WORKSPACE_ALLOWLIST",
        json.dumps({str(WS_A): [{"vault_url": "https://cust-kv.vault.azure.net", "secret_prefix": "Prom-"}]}),
    )
    out = validate_external_source_config(
        SOURCE_AZURE_KV,
        {"vault_url": "https://cust-kv.vault.azure.net", "secret_name": "prom-bearer"},
        BEARER_SCHEMA,
        workspace_id=WS_A,
    )
    assert out["secret_name"] == "prom-bearer"


def test_credentials_stats_requires_managers_gate():
    from api import credentials as credentials_api

    stats_routes = [r for r in credentials_api.router.routes if r.path == "/api/credentials/stats"]
    assert len(stats_routes) == 1
    assert len(stats_routes[0].dependencies) >= 2


def test_resolve_credential_row_sync_forwards_user_id(monkeypatch):
    from core.credentials.resolver import get_credential_resolver, resolve_credential_row_sync

    seen = {}

    def fake_resolve(db, ws_id, cred_id, *, user_id=None, service_name=None, use_cache=True):
        seen.update(ws_id=ws_id, cred_id=cred_id, user_id=user_id, service_name=service_name)
        return {"token": "ok"}

    monkeypatch.setattr(get_credential_resolver(), "resolve_credential_by_id_sync", fake_resolve)
    cred = SimpleNamespace(id=77, workspace_id=WS_A, source_kind=SOURCE_AWS_SM, encrypted_data=None)
    out = resolve_credential_row_sync(MagicMock(), cred, user_id="user-42", service_name="connectors_oauth")
    assert out == {"token": "ok"}
    assert seen == {"ws_id": WS_A, "cred_id": 77, "user_id": "user-42", "service_name": "connectors_oauth"}


def test_force_detach_cascades_database_knowledge_children_under_fk_enforcement():
    from sqlalchemy import create_engine, text
    from sqlalchemy.orm import sessionmaker
    from core.credentials.usage import force_detach_credential_usages

    engine = create_engine("sqlite:///:memory:")
    Session = sessionmaker(bind=engine)
    db = Session()
    try:
        db.execute(text("PRAGMA foreign_keys = ON"))
        db.execute(text("CREATE TABLE database_knowledge_sources (id INTEGER PRIMARY KEY, workspace_id TEXT, credential_id INTEGER, name TEXT)"))
        db.execute(text("CREATE TABLE nl2sql_benchmark_runs (id INTEGER PRIMARY KEY, database_source_id INTEGER NOT NULL REFERENCES database_knowledge_sources(id))"))
        db.execute(text("CREATE TABLE nl2sql_benchmark_results (id INTEGER PRIMARY KEY, benchmark_run_id INTEGER NOT NULL REFERENCES nl2sql_benchmark_runs(id))"))
        db.execute(text("CREATE TABLE nl2sql_training_examples (id INTEGER PRIMARY KEY, database_source_id INTEGER NOT NULL REFERENCES database_knowledge_sources(id))"))
        db.execute(text("CREATE TABLE database_query_audit (id INTEGER PRIMARY KEY, source_id INTEGER REFERENCES database_knowledge_sources(id))"))
        db.execute(text("INSERT INTO database_knowledge_sources VALUES (10, :ws, 55, 'Warehouse')"), {"ws": str(WS_A)})
        db.execute(text("INSERT INTO nl2sql_benchmark_runs VALUES (100, 10)"))
        db.execute(text("INSERT INTO nl2sql_benchmark_results VALUES (1000, 100)"))
        db.execute(text("INSERT INTO nl2sql_training_examples VALUES (200, 10)"))
        db.execute(text("INSERT INTO database_query_audit VALUES (300, 10)"))
        db.commit()

        force_detach_credential_usages(db, 55, WS_A)
        db.commit()

        assert db.execute(text("SELECT COUNT(*) FROM database_knowledge_sources")).scalar() == 0
        assert db.execute(text("SELECT COUNT(*) FROM nl2sql_benchmark_results")).scalar() == 0
        assert db.execute(text("SELECT COUNT(*) FROM nl2sql_training_examples")).scalar() == 0
    finally:
        db.close()
