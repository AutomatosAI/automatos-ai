"""#1173 — a workspace's AWS Bedrock BYOK key carries its own AWS region without host injection or server secret leak.

Covers:
- Registry metadata: ``endpoint_placeholder="eu-west-1"``, ``endpoint_form="aws_region"``,
  ``endpoint_noun="region"``, and no public-HTTPS ``endpoint_note`` on guarded editions.
- Validation in ``core.llm.byok_endpoint``: lower-case normalisation, optional region
  (``endpoint_required`` is False on guarded and unguarded editions), and strict regex +
  length rejection of URLs, paths, queries, fragments, userinfo, and oversized strings.
- API save helper ``api.user_api_keys._key_endpoint`` returns normalised region, None when
  blank, and HTTP 400 on invalid values.
- ``providers.workload_identity_region`` keeps a Bedrock key's own region even when
  ``AWS_USE_WORKLOAD_IDENTITY`` is False.
- An activated agent (``AgentFactory._activation_llm_manager``) targets
  ``bedrock-runtime.<region>.amazonaws.com`` with bearer auth and ``secret_key=None``
  (never attaching the server's ``AWS_SECRET_ACCESS_KEY``).
- ``key_resolver.byok_endpoint("aws_bedrock", ws)`` finds a key saved under ``"bedrock"``.
"""
from __future__ import annotations

import asyncio
import json
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock
from urllib.parse import urlsplit

import boto3
import pytest
from botocore.awsrequest import AWSResponse
from fastapi import HTTPException

import api.user_api_keys as uak
import core.llm.byok_endpoint as be
import core.llm.key_resolver as kr
import core.llm.manager as llm_manager
import core.llm.providers as registry
import modules.agents.factory.agent_factory as factory_mod
from config import config
from core.llm.clients.base import LLMProvider
from core.llm.clients.bedrock_client import BedrockProvider
from core.llm.key_resolver import ResolvedKey
from modules.agents.factory.agent_factory import AgentFactory, ModelConfiguration

NOVA = "amazon.nova-pro-v1:0"
WORKSPACE = "6a0f3c1e-2b4d-4e8f-9a1b-5b0e40000099"
WORKSPACE_API_KEY = "ABSK" + "-example-byok-key"
WORKSPACE_IAM_KEY_ID = "AKIAIOSFODNN7EXAMPLE"
SERVER_SECRET = "example-" + "server-secret-never-leak"
SERVER_REGION = "us-west-2"
SAVED_REGION = "eu-west-1"
REPLY = {
    "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
    "stopReason": "end_turn",
    "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
}


class _Raw:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def stream(self, **_kwargs):
        yield self._body


@pytest.fixture
def isolated_bedrock_env(monkeypatch, tmp_path):
    """Prevent botocore from picking up host AWS credentials or region env vars."""
    for name in ("AWS_SESSION_TOKEN", "AWS_PROFILE", "AWS_BEARER_TOKEN_BEDROCK", "AWS_REGION", "AWS_DEFAULT_REGION",
                 "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "none"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "none"))
    monkeypatch.setattr(boto3, "DEFAULT_SESSION", None)
    monkeypatch.setattr("core.llm.install_credentials.install_credential_data", lambda _name: {})
    monkeypatch.setitem(sys.modules, "core.llm.workspace_keys",
                        types.SimpleNamespace(get_platform_workspace_key=lambda *_a, **_k: None))
    monkeypatch.setattr(config, "AWS_ACCESS_KEY_ID", None)
    monkeypatch.setattr(config, "AWS_SECRET_ACCESS_KEY", SERVER_SECRET)
    monkeypatch.setattr(config, "AWS_REGION", SERVER_REGION)
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(llm_manager.output_budget, "manager_budgets", lambda *a, **k: (None, None))
    monkeypatch.setattr(llm_manager, "get_system_setting", lambda c, k, d=None: d)


def _sent(llm_config):
    """Build a real BedrockProvider and capture the Converse HTTP request before send."""
    provider = llm_manager.LLMManager._create_provider(llm_config)
    assert isinstance(provider, BedrockProvider)
    seen = []

    def send(request, **_kwargs):
        seen.append(request)
        return AWSResponse(request.url, 200, {"content-type": "application/json"}, _Raw(json.dumps(REPLY).encode()))

    provider.client.meta.events.register("before-send.bedrock-runtime.Converse", send)
    provider.generate_response_sync([{"role": "user", "content": "hi"}])
    return seen[0]


def _factory(monkeypatch, resolved: ResolvedKey) -> AgentFactory:
    factory = AgentFactory(db_session=MagicMock())
    monkeypatch.setattr(factory, "_platform_unfunded", lambda _ws: None)
    monkeypatch.setattr(factory, "_model_ceiling", lambda _model, *_route: None)
    monkeypatch.setattr(factory_mod, "LLMManager", lambda config, **_kw: SimpleNamespace(config=config))

    async def _resolve(*_a, **_kw):
        return resolved

    monkeypatch.setattr(factory, "_resolve_api_key", _resolve)
    return factory


def _activated(factory: AgentFactory) -> tuple:
    """The manager and provider of a Bedrock agent activated for the workspace."""
    manager, _, provider = asyncio.run(factory._activation_llm_manager(
        {"provider": "aws_bedrock", "model": NOVA}, SimpleNamespace(name="agent"), 1, WORKSPACE))
    return manager, provider


# --------------------------------------------------------------------------- #
# registry & validation
# --------------------------------------------------------------------------- #


def test_bedrock_spec_declares_optional_aws_region():
    spec = registry.get_spec("bedrock")
    assert spec.endpoint_placeholder == "eu-west-1"
    assert spec.endpoint_form == registry.ENDPOINT_AWS_REGION
    assert registry.endpoint_noun("bedrock") == "region"
    assert registry.endpoint_noun("aws_bedrock") == "region"
    assert be.takes_endpoint("bedrock") is True
    assert be.endpoint_required("bedrock", guarded=True) is False
    assert be.endpoint_required("bedrock", guarded=False) is False

    public_guarded = registry.to_public_dict(spec, billing=True, guarded=True)
    assert public_guarded["endpoint_placeholder"] == "eu-west-1"
    assert public_guarded["endpoint_form"] == "aws_region"
    assert public_guarded["endpoint_note"] is None


@pytest.mark.parametrize("provider, raw, expected", [
    ("bedrock", "eu-west-1", "eu-west-1"),
    ("bedrock", " EU-Central-1 ", "eu-central-1"),
    ("aws_bedrock", "AP-Southeast-2", "ap-southeast-2"),
    ("bedrock", "us-gov-west-1", "us-gov-west-1"),
    ("bedrock", "eusc-de-east-1", "eusc-de-east-1"),
    ("bedrock", "", None),
    ("bedrock", "   ", None),
    ("bedrock", None, None),
])
def test_clean_endpoint_normalises_valid_aws_regions(provider, raw, expected):
    assert be.clean_endpoint(provider, raw, guarded=True) == expected
    assert be.clean_endpoint(provider, raw, guarded=False) == expected


@pytest.mark.parametrize("bad", [
    "https://evil.com",
    "http://169.254.169.254",
    "eu-west-1/../../x",
    "eu-west-١",
    "eu-west-1\n",
    "eu-west-1.evil.com",
    "eu-west-1:443",
    "us-east-1?a=b",
    "us-east-1#frag",
    "user@eu-west-1",
    "a" * 40,
    "eu-west",
    "123-west-1",
])
def test_clean_endpoint_refuses_invalid_aws_regions(bad):
    with pytest.raises(be.EndpointRefused, match="valid AWS region"):
        be.clean_endpoint("bedrock", bad, guarded=True)
    with pytest.raises(be.EndpointRefused, match="valid AWS region"):
        be.clean_endpoint("bedrock", bad, guarded=False)


def test_api_key_endpoint_helper_accepts_region_blank_and_rejects_url():
    assert uak._key_endpoint("bedrock", " EU-West-1 ") == "eu-west-1"
    assert uak._key_endpoint("bedrock", "") is None
    with pytest.raises(HTTPException) as exc:
        uak._key_endpoint("bedrock", "https://evil.com")
    assert exc.value.status_code == 400 and "valid AWS region" in exc.value.detail


def test_workload_identity_region_keeps_bedrock_key_region_when_wi_off(monkeypatch):
    monkeypatch.setattr(config, "AWS_USE_WORKLOAD_IDENTITY", False)
    assert registry.workload_identity_region("bedrock", SAVED_REGION, on_role=False) == SAVED_REGION
    assert registry.workload_identity_region("aws_bedrock", SAVED_REGION, on_role=False) == SAVED_REGION
    assert registry.workload_identity_region("bedrock", None, on_role=False) is None
    assert registry.workload_identity_region("bedrock", SAVED_REGION, on_role=True) is None


def test_byok_endpoint_finds_bedrock_key_saved_under_canonical_slug(monkeypatch):
    asked = []

    def _fake_byok_key(_db, provider, _ws):
        asked.append(provider)
        if provider == "bedrock":
            return ResolvedKey(api_key=WORKSPACE_API_KEY, source="byok", is_byok=True,
                               provider="bedrock", base_url=SAVED_REGION)
        return None

    fake_session = MagicMock()
    monkeypatch.setattr("core.database.database.SessionLocal", lambda: fake_session)
    monkeypatch.setattr(kr, "_byok_key", _fake_byok_key)

    assert kr.byok_endpoint("aws_bedrock", WORKSPACE) == SAVED_REGION
    assert asked == ["bedrock"]
    fake_session.close.assert_called_once()


# --------------------------------------------------------------------------- #
# the agent factory: region targeting and secret isolation
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("wi_on", [False, True])
def test_an_agent_with_bedrock_byok_region_uses_bearer_and_no_server_secret(
    monkeypatch, isolated_bedrock_env, wi_on,
):
    monkeypatch.setattr(config, "AWS_USE_WORKLOAD_IDENTITY", wi_on)
    resolved = ResolvedKey(
        api_key=WORKSPACE_API_KEY, source="byok", is_byok=True, provider="bedrock", base_url=SAVED_REGION,
    )
    factory = _factory(monkeypatch, resolved)

    activated, provider = _activated(factory)

    assert provider == "aws_bedrock"
    assert activated.config.provider is LLMProvider.AWS_BEDROCK
    assert activated.config.base_url == SAVED_REGION
    assert activated.config.secret_key is None
    request = _sent(activated.config)
    assert urlsplit(request.url).hostname == f"bedrock-runtime.{SAVED_REGION}.amazonaws.com"
    assert request.headers["Authorization"].decode() == f"Bearer {WORKSPACE_API_KEY}"


def test_an_agent_with_bedrock_byok_iam_key_never_attaches_server_secret(monkeypatch, isolated_bedrock_env):
    monkeypatch.setattr(config, "AWS_USE_WORKLOAD_IDENTITY", False)
    monkeypatch.setattr(config, "BEDROCK_USES_ENVIRONMENT_CREDENTIALS", True)
    resolved = ResolvedKey(
        api_key=WORKSPACE_IAM_KEY_ID, source="byok", is_byok=True, provider="bedrock", base_url=SAVED_REGION,
    )
    factory = _factory(monkeypatch, resolved)

    activated, provider = _activated(factory)
    assert provider == "aws_bedrock"
    assert activated.config.secret_key is None
    assert activated.config.base_url == SAVED_REGION
    with pytest.raises(ValueError, match="without its secret"):
        _sent(activated.config)


def test_bare_iam_key_without_secret_never_falls_through_to_server_chain(monkeypatch, isolated_bedrock_env):
    from core.llm.clients.bedrock_client import runtime_client

    monkeypatch.setattr(config, "AWS_USE_WORKLOAD_IDENTITY", False)
    monkeypatch.setattr(config, "BEDROCK_USES_ENVIRONMENT_CREDENTIALS", True)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAI44QH8DHBEXAMPLE")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", SERVER_SECRET)
    monkeypatch.setattr(boto3, "client", lambda *_a, **_k: pytest.fail("must not fall through to default chain"))

    with pytest.raises(ValueError, match="without its secret"):
        runtime_client(WORKSPACE_IAM_KEY_ID, None, SAVED_REGION, use_role=False, chat=True)


def test_create_with_bedrock_byok_without_region_defaults_to_server_region(monkeypatch, isolated_bedrock_env):
    monkeypatch.setattr(config, "AWS_USE_WORKLOAD_IDENTITY", False)
    resolved = ResolvedKey(api_key=WORKSPACE_API_KEY, source="byok", is_byok=True, provider="bedrock", base_url=None)
    factory = _factory(monkeypatch, resolved)

    created, _ = asyncio.run(factory._create_llm_manager(ModelConfiguration("bedrock", NOVA), "agent", WORKSPACE))
    assert (created.config.provider, created.config.api_key) == (LLMProvider.AWS_BEDROCK, WORKSPACE_API_KEY)
    assert created.config.secret_key is None
    assert created.config.base_url == SERVER_REGION


@pytest.mark.parametrize("wi_on, expected_secret", [(False, SERVER_SECRET), (True, None)])
def test_create_with_platform_bedrock_key_keeps_existing_secret_behaviour(
    monkeypatch, isolated_bedrock_env, wi_on, expected_secret,
):
    monkeypatch.setattr(config, "AWS_USE_WORKLOAD_IDENTITY", wi_on)
    resolved = ResolvedKey(api_key=WORKSPACE_IAM_KEY_ID, source="env", is_byok=False, provider="bedrock")
    factory = _factory(monkeypatch, resolved)

    created, _ = asyncio.run(factory._create_llm_manager(ModelConfiguration("bedrock", NOVA), "agent"))
    assert created.config.secret_key == expected_secret
    assert created.config.base_url == SERVER_REGION
