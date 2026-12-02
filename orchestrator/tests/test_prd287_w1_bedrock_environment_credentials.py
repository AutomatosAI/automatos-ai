"""PRD-287 US-105 (R7, D22) — Bedrock is not callable from the file store's credentials.

Bedrock's env key is ``AWS_ACCESS_KEY_ID`` (``core.llm.providers``), and the default compose file sets
it, with ``AWS_SECRET_ACCESS_KEY``, to the file store's user. Every default local install read as having
a Bedrock key. ``BEDROCK_USES_ENVIRONMENT_CREDENTIALS``, off by default, decides whether those two count
for a Bedrock chat call. What is pinned here:

- off: the callable rule (``install_can_call``, ``services.provider_access``, the providers a workspace's
  data goes to) does not offer Bedrock on them, and the call finds no environment key (the resolver's env
  tier, a settings tier's chat call, the vendor fit);
- on: both count, as before;
- whatever the setting: the pod's own role, an install lock that names Bedrock, and a Bedrock key a
  workspace saved; Bedrock embeddings still read the environment's key; other providers' env keys count;
- the chat client itself: off, a Bedrock chat client with no key never falls through to boto3's default
  credential chain (which reads the same environment); on, or on the pod's role, it does; the
  embedding client keeps the chain whatever the setting.

Pure tests: the credential store and the operator workspace are stubbed (as in
``test_prd278_w1_bedrock_without_a_key.py``); a workspace's saved key lives in an in-memory SQLite
database (``helpers_prd285_w1_own_server``). No AWS.
"""
from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

from config import config
from core.llm import manager as llm_manager
from core.llm import providers as registry
from core.llm import vendor_fit
from core.llm.clients import bedrock_client, bedrock_embedding
from core.llm.clients.base import LLMConfig, LLMProvider
from core.llm.clients.bedrock_client import BedrockProvider
from core.llm.key_resolver import SOURCE_WORKLOAD_IDENTITY, resolve_provider_key
from core.models.core import UserApiKey
from core.models.workspaces import Workspace
from services import ai_providers, provider_access
from tests.helpers_prd285_w1_own_server import add_workspace, keys_read_as_stored, sqlite_sessions

FILE_STORE_USER = "file-store-user"        # what the default compose file puts in AWS_ACCESS_KEY_ID
FILE_STORE_SECRET = "file-store-password"  # and in AWS_SECRET_ACCESS_KEY
TITAN = "amazon.titan-embed-text-v2:0"
NOVA = "amazon.nova-lite-v1:0"


@pytest.fixture(autouse=True)
def default_install(monkeypatch):
    """A default local install: the file store's user in the AWS settings, no other key, no lock, no role."""
    monkeypatch.setitem(sys.modules, "core.credentials.resolver", types.SimpleNamespace(
        get_credential_resolver=lambda: SimpleNamespace(get_credential_field=lambda *a, **k: None)))
    monkeypatch.setitem(sys.modules, "core.llm.workspace_keys",
                        types.SimpleNamespace(get_platform_workspace_key=lambda *_a, **_k: None))
    for spec in registry.REGISTRY.values():
        if spec.env_key:
            monkeypatch.setattr(config, spec.env_key, "", raising=False)
    monkeypatch.setattr(config, "AWS_ACCESS_KEY_ID", FILE_STORE_USER)
    monkeypatch.setattr(config, "AWS_SECRET_ACCESS_KEY", FILE_STORE_SECRET)
    monkeypatch.setattr(config, "AWS_USE_WORKLOAD_IDENTITY", False)
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", "")
    _lock(monkeypatch, "")
    monkeypatch.setattr(provider_access, "operator_workspace_slugs", lambda _db: [])
    monkeypatch.setattr(provider_access, "credential_store_slugs", lambda _db, _slugs: [])
    monkeypatch.setattr(llm_manager, "get_credential_data", lambda *_a, **_k: {})
    monkeypatch.setattr(llm_manager, "get_system_setting", lambda *_a, **_k: None)


def _lock(monkeypatch, provider: str) -> None:
    model = NOVA if provider else ""
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", provider)
    monkeypatch.setattr(config, "ENTERPRISE_ALLOWED_MODELS", model)
    monkeypatch.setattr(config, "ENTERPRISE_DEFAULT_MODEL", model)
    monkeypatch.setattr(config, "ENTERPRISE_SYSTEM_MODEL", model)
    monkeypatch.setattr(config, "ENTERPRISE_EMBEDDING_MODEL", TITAN if provider else "")


def _switch(monkeypatch, on: bool) -> None:
    monkeypatch.setattr(config, "BEDROCK_USES_ENVIRONMENT_CREDENTIALS", on)


def _bedrock_access(db=None, workspace=None) -> provider_access.ProviderAccess:
    return provider_access.workspace_provider_access(db, workspace)["bedrock"]


def test_the_setting_is_named_in_the_config_surface_and_off_unless_set():
    import json
    import pathlib

    surface = pathlib.Path(__file__).resolve().parents[1] / "reports" / "config-surface.json"
    assert "BEDROCK_USES_ENVIRONMENT_CREDENTIALS" in json.loads(surface.read_text())["settings"]
    assert type(config).BEDROCK_USES_ENVIRONMENT_CREDENTIALS is False  # no such variable in the test environment


# ── off, the default ────────────────────────────────────────────────────────


def test_off_the_file_stores_credentials_do_not_make_bedrock_callable(monkeypatch):
    _switch(monkeypatch, False)

    assert registry.install_can_call("bedrock") is False
    assert registry.install_lane("bedrock") is None
    access = _bedrock_access()
    assert (access.is_callable, access.reason) == (False, provider_access.REASON_NO_KEY)
    assert "bedrock" not in ai_providers._chat_routes(None, None)


def test_off_a_call_to_bedrock_finds_no_environment_key(monkeypatch):
    _switch(monkeypatch, False)

    assert registry.env_chat_key("bedrock") is None and registry.env_chat_key("aws_bedrock") is None
    assert resolve_provider_key(None, "bedrock", agent_name="agent") is None
    assert resolve_provider_key(None, "aws_bedrock", agent_name="agent") is None
    assert llm_manager.settings_credential_fields(LLMProvider.AWS_BEDROCK, "chatbot", for_chat=True).api_key is None
    assert vendor_fit._has_key("bedrock", "chatbot") is False


# ── on ──────────────────────────────────────────────────────────────────────


def test_on_the_environments_credentials_count_for_the_popup_and_the_call(monkeypatch):
    _switch(monkeypatch, True)

    assert registry.install_can_call("bedrock") is True
    access = _bedrock_access()
    assert (access.is_callable, access.lane) == (True, provider_access.LANE_ENV)
    resolved = resolve_provider_key(None, "bedrock", agent_name="agent")
    assert (resolved.api_key, resolved.source) == (FILE_STORE_USER, "env")
    assert llm_manager.settings_credential_fields(LLMProvider.AWS_BEDROCK, "chatbot", for_chat=True).api_key == \
        FILE_STORE_USER
    assert vendor_fit._has_key("bedrock", "chatbot") is True


# ── whatever the setting ────────────────────────────────────────────────────


@pytest.mark.parametrize("on", [True, False])
def test_the_pods_role_counts_whatever_the_setting(monkeypatch, on):
    _switch(monkeypatch, on)
    monkeypatch.setattr(config, "AWS_ACCESS_KEY_ID", None)
    monkeypatch.setattr(config, "AWS_SECRET_ACCESS_KEY", None)
    monkeypatch.setattr(config, "AWS_USE_WORKLOAD_IDENTITY", True)

    assert resolve_provider_key(None, "bedrock", agent_name="agent").source == SOURCE_WORKLOAD_IDENTITY
    access = _bedrock_access()
    assert (access.is_callable, access.lane) == (True, provider_access.LANE_WORKLOAD_IDENTITY)


@pytest.mark.parametrize("on", [True, False])
def test_a_lock_that_names_bedrock_counts_whatever_the_setting(monkeypatch, on):
    _switch(monkeypatch, on)
    _lock(monkeypatch, "bedrock")
    monkeypatch.setattr(config, "AWS_USE_WORKLOAD_IDENTITY", True)

    assert resolve_provider_key(None, "bedrock", agent_name="agent").source == SOURCE_WORKLOAD_IDENTITY
    callable_now = provider_access.callable_providers(None, None)
    assert callable_now == frozenset({"bedrock"})


@pytest.mark.parametrize("on", [True, False])
def test_a_bedrock_key_a_workspace_saved_counts_whatever_the_setting(monkeypatch, on):
    _switch(monkeypatch, on)
    keys_read_as_stored(monkeypatch)
    db = sqlite_sessions()()
    try:
        workspace = add_workspace(db)
        db.get(Workspace, workspace).settings = {"byok_overrides": {"bedrock": True}}
        db.add(UserApiKey(workspace_id=workspace, provider="bedrock", encrypted_key="workspace-bedrock-key",
                          display_name="Bedrock", is_active=True))
        db.commit()

        resolved = resolve_provider_key(db, "bedrock", workspace_id=workspace, agent_name="agent")
        assert (resolved.api_key, resolved.is_byok) == ("workspace-bedrock-key", True)
        access = _bedrock_access(db, workspace)
        assert (access.is_callable, access.lane) == (True, provider_access.LANE_OWN_KEY)
    finally:
        db.close()


@pytest.mark.parametrize("on", [True, False])
def test_bedrock_embeddings_still_read_the_environments_key(monkeypatch, on):
    _switch(monkeypatch, on)

    assert registry.env_api_key("bedrock") == FILE_STORE_USER
    assert llm_manager.settings_credential_fields(LLMProvider.AWS_BEDROCK, "embeddings").api_key == FILE_STORE_USER
    assert bedrock_embedding.bedrock_settings_config(TITAN).api_key == FILE_STORE_USER


@pytest.mark.parametrize("on", [True, False])
def test_another_providers_environment_key_counts_whatever_the_setting(monkeypatch, on):
    _switch(monkeypatch, on)
    monkeypatch.setattr(config, "OPENAI_API_KEY", "openai-env-key")

    assert registry.env_chat_key("openai") == "openai-env-key"
    assert provider_access.workspace_provider_access(None, None)["openai"].is_callable is True


# ── the chat client: no fall-through to the environment's chain while off ──


def _chain_clients(monkeypatch) -> list:
    """Every client built on boto3's default chain (``boto3.client`` with no key arguments)."""
    built = []
    monkeypatch.setattr(bedrock_client.boto3, "client",
                        lambda service, **kwargs: built.append((service, kwargs)) or SimpleNamespace())
    return built


def _keyless_chat_config(**fields) -> LLMConfig:
    return LLMConfig(provider=LLMProvider.AWS_BEDROCK, model=NOVA, base_url="eu-west-1", **fields)


def test_off_a_keyless_chat_client_is_refused_naming_both_settings(monkeypatch):
    _switch(monkeypatch, False)
    built = _chain_clients(monkeypatch)

    with pytest.raises(ValueError) as refused:
        BedrockProvider(_keyless_chat_config())

    words = str(refused.value)
    assert "BEDROCK_USES_ENVIRONMENT_CREDENTIALS" in words and "AWS_USE_WORKLOAD_IDENTITY" in words
    assert FILE_STORE_USER not in words and FILE_STORE_SECRET not in words
    assert built == [], "no client: the call never reaches the environment's credentials"


def test_on_a_keyless_chat_client_uses_the_default_chain(monkeypatch):
    _switch(monkeypatch, True)
    built = _chain_clients(monkeypatch)

    BedrockProvider(_keyless_chat_config())

    [(service, kwargs)] = built
    assert service == "bedrock-runtime" and set(kwargs) == {"config"}


@pytest.mark.parametrize("on", [True, False])
def test_the_pods_role_builds_a_chat_client_whatever_the_setting(monkeypatch, on):
    _switch(monkeypatch, on)
    monkeypatch.setattr(config, "AWS_USE_WORKLOAD_IDENTITY", True)
    built = _chain_clients(monkeypatch)

    BedrockProvider(_keyless_chat_config(workload_identity=True))

    [(service, kwargs)] = built
    assert service == "bedrock-runtime" and set(kwargs) == {"config"}


@pytest.mark.parametrize("on", [True, False])
def test_the_embedding_client_keeps_the_default_chain_whatever_the_setting(monkeypatch, on):
    _switch(monkeypatch, on)
    built = _chain_clients(monkeypatch)

    bedrock_client.runtime_client(None, None, "eu-west-1")

    [(service, kwargs)] = built
    assert service == "bedrock-runtime" and set(kwargs) == {"config"}
