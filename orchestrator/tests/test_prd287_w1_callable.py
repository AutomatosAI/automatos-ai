"""PRD-287 US-101 — one answer to "can this workspace call this provider, and who pays" (R1, R2, R3, R5).

``services.provider_access.workspace_provider_access`` answers for every chat provider in the registry.
What is pinned here:

- **parity**: for every lane the key resolver has, with the workspace's "use my key" switch on and off,
  the answer says "callable" exactly when ``resolve_provider_key`` returns a key that ``carries_calls``
  (``own_keys_only`` as the factory passes it when the workspace cannot pay);
- a saved, active key whose switch is off is not the workspace's own key (R2);
- on the hosted edition, a workspace whose credits cannot pay has only its own keys (R3), with the
  reason "Top up, or add your own key.";
- under each install lock, only the lock's provider, by the lock's key;
- who pays, in words a screen can say (R5);
- the marketplace's ``key_available`` follows the answer, not a second copy of the rule.

An in-memory SQLite database holds the workspaces and their keys (``helpers_prd285_w1_own_server``); the
operator workspace's keys and the credential store are one scenario both sides read, the resolver
through its own lookups and the presence read through its two query functions. Nothing decrypts a key
for the presence read: one test makes decrypting fail.
"""
from __future__ import annotations

import sys
import types
from types import SimpleNamespace
from uuid import UUID

import pytest

from api import llm_marketplace
from config import config
from core.llm import install_credentials
from core.llm import providers as registry
from core.llm.key_resolver import carries_calls, resolve_provider_key
from core.models.core import UserApiKey
from core.models.workspaces import Workspace
from services import provider_access
from services.credits import routing
from services.credits.routing import FUNDED_BY_ALLOWANCE, FUNDED_BY_CREDITS, FUNDED_BY_LOCAL, Funding
from tests.helpers_prd285_w1_own_server import add_priced_model, add_workspace, keys_read_as_stored, sqlite_sessions

OWN = "own_server"
SERVER_ADDRESS = "http://model-server:8000/v1"
LOCKS = {
    "bedrock": "amazon.nova-lite-v1:0",
    OWN: "gpt-oss-20b",
    "": "",
}


def _lock(monkeypatch, provider: str) -> None:
    model = LOCKS[provider]
    monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", provider)
    monkeypatch.setattr(config, "ENTERPRISE_ALLOWED_MODELS", model)
    monkeypatch.setattr(config, "ENTERPRISE_DEFAULT_MODEL", model)
    monkeypatch.setattr(config, "ENTERPRISE_SYSTEM_MODEL", model)
    monkeypatch.setattr(config, "ENTERPRISE_EMBEDDING_MODEL", "")


@pytest.fixture
def world(monkeypatch):
    """The local edition, no lock, no key anywhere, credits that never stop anything.

    ``world.operator`` and ``world.stored`` are the providers with a key in the operator workspace and among
    the install's stored keys: the resolver reads them through ``get_platform_workspace_key`` and
    ``install_credentials``, the presence read through ``operator_workspace_slugs`` and ``credential_store_slugs``.
    """
    for spec in registry.REGISTRY.values():
        if spec.env_key:
            monkeypatch.setattr(config, spec.env_key, "", raising=False)
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", "")
    monkeypatch.setattr(config, "AWS_USE_WORKLOAD_IDENTITY", False)
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    _lock(monkeypatch, "")
    keys_read_as_stored(monkeypatch)
    state = SimpleNamespace(operator=set(), stored=set(), funding=Funding(FUNDED_BY_LOCAL))

    def stored_credential(name):
        return {"api_key": "stored-key"} if any(name == f"{slug}_api" for slug in state.stored) else {}

    monkeypatch.setitem(sys.modules, "core.llm.workspace_keys", types.SimpleNamespace(
        get_platform_workspace_key=lambda provider: "operator-key" if provider in state.operator else None))
    monkeypatch.setattr(install_credentials, "install_credential_data", stored_credential)
    monkeypatch.setattr(provider_access, "operator_workspace_slugs", lambda _db: sorted(state.operator))
    monkeypatch.setattr(provider_access, "credential_store_slugs",
                        lambda _db, slugs: sorted(state.stored & set(slugs)))
    monkeypatch.setattr(routing, "workspace_funding", lambda _db, _ws, background=False: state.funding)
    db = sqlite_sessions()()
    state.db = db
    state.workspace = add_workspace(db)
    yield state
    db.close()


def _own_key(world, provider: str, *, switch: bool, active: bool = True) -> None:
    """The workspace saves a key for ``provider`` and sets its "use my key" switch."""
    workspace = world.db.get(Workspace, world.workspace)
    overrides = dict((workspace.settings or {}).get("byok_overrides", {}))
    workspace.settings = {**(workspace.settings or {}), "byok_overrides": {**overrides, provider: switch}}
    world.db.add(UserApiKey(workspace_id=world.workspace, provider=provider, encrypted_key="own-key-value",
                            display_name="Own key", is_active=active))
    world.db.commit()


def _resolver_calls(world, slug: str, *, own_keys_only: bool = False) -> bool:
    resolved = resolve_provider_key(world.db, slug, workspace_id=world.workspace, agent_name="parity",
                                    own_keys_only=own_keys_only)
    return carries_calls(resolved)


def _assert_parity(world, *, own_keys_only: bool = False) -> dict:
    access = provider_access.workspace_provider_access(world.db, world.workspace)
    assert set(access) == set(registry.chat_slugs())
    for slug in registry.chat_slugs():
        assert access[slug].is_callable is _resolver_calls(world, slug, own_keys_only=own_keys_only), slug
    return access


# ── parity: every lane, the switch on and off ───────────────────────────────


def _operator(world, monkeypatch):
    world.operator.add("anthropic")
    return "anthropic"


def _stored(world, monkeypatch):
    world.stored.add("grok")
    return "grok"


def _env(world, monkeypatch):
    monkeypatch.setattr(config, "OPENAI_API_KEY", "env-key")
    return "openai"


def _server_address(world, monkeypatch):
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", SERVER_ADDRESS)
    return OWN


def _role(world, monkeypatch):
    monkeypatch.setattr(config, "AWS_USE_WORKLOAD_IDENTITY", True)
    return "bedrock"


def _nothing(world, monkeypatch):
    return "deepseek"


LANES = {
    "operator workspace": (_operator, provider_access.LANE_OPERATOR_WORKSPACE),
    "credential store": (_stored, provider_access.LANE_CREDENTIAL_STORE),
    "env key": (_env, provider_access.LANE_ENV),
    "own server address": (_server_address, provider_access.LANE_INSTALL_SERVER),
    "pod role": (_role, provider_access.LANE_WORKLOAD_IDENTITY),
    "no install lane": (_nothing, None),
}


@pytest.mark.parametrize("switch", [True, False])
@pytest.mark.parametrize("lane", sorted(LANES))
def test_callable_agrees_with_the_resolver_on_every_lane(world, monkeypatch, lane, switch):
    setup, expected_lane = LANES[lane]
    slug = setup(world, monkeypatch)
    _own_key(world, slug, switch=switch)

    access = _assert_parity(world)

    want = provider_access.LANE_OWN_KEY if switch else expected_lane
    assert access[slug].lane == want
    assert access[slug].is_callable is (want is not None)


@pytest.mark.parametrize("edition", ["local", "saas"])
def test_callable_agrees_with_the_resolver_with_every_lane_at_once(world, monkeypatch, edition):
    monkeypatch.setattr(config, "AUTH_EDITION", edition)
    world.funding = Funding(FUNDED_BY_ALLOWANCE)
    for setup, _lane in LANES.values():
        setup(world, monkeypatch)
    monkeypatch.setattr(config, "NVIDIA_API_KEY", "env-key")   # BYO-key only where the edition bills
    _own_key(world, "azure", switch=True)
    _own_key(world, "google", switch=False)

    access = _assert_parity(world)

    assert access["nvidia"].is_callable is (edition == "local")
    assert access[OWN].is_callable is (edition == "local")
    if edition == "saas":
        assert access["nvidia"].reason == provider_access.REASON_OWN_KEY_ONLY


# ── R2: the switch counts ───────────────────────────────────────────────────


def test_an_active_key_with_its_switch_off_is_not_the_workspaces_own_key(world):
    _own_key(world, "anthropic", switch=False)

    access = _assert_parity(world)["anthropic"]

    assert (access.is_callable, access.lane, access.reason) == (False, None, provider_access.REASON_NO_KEY)
    assert "anthropic" not in provider_access.own_key_slugs(world.db, world.workspace)


def test_with_its_switch_off_the_installs_key_serves_and_the_install_pays(world, monkeypatch):
    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "env-key")
    _own_key(world, "anthropic", switch=False)

    access = _assert_parity(world)["anthropic"]

    assert (access.lane, access.pays) == (provider_access.LANE_ENV, provider_access.PAYS_INSTALL_KEY)


def test_an_inactive_key_with_its_switch_on_is_not_the_workspaces_own_key(world):
    _own_key(world, "deepseek", switch=True, active=False)

    assert _assert_parity(world)["deepseek"].is_callable is False


def test_the_presence_read_decrypts_nothing(world, monkeypatch):
    _own_key(world, "deepseek", switch=True)

    def _refuse(_stored):
        raise AssertionError("the callable rule must read key presence only")

    monkeypatch.setitem(sys.modules, "core.credentials.encryption", types.SimpleNamespace(
        get_encryption_service=lambda: types.SimpleNamespace(decrypt=_refuse)))

    access = provider_access.workspace_provider_access(world.db, world.workspace)["deepseek"]

    assert (access.is_callable, access.lane) == (True, provider_access.LANE_OWN_KEY)


# ── R3: credits count on the hosted edition ─────────────────────────────────


def _hosted(world, monkeypatch, spendable: int) -> None:
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "env-key")
    world.funding = Funding(FUNDED_BY_CREDITS, spendable=spendable)
    _own_key(world, "deepseek", switch=True)


def test_a_hosted_workspace_that_cannot_pay_has_only_its_own_keys(world, monkeypatch):
    _hosted(world, monkeypatch, spendable=0)

    access = _assert_parity(world, own_keys_only=True)

    assert access["openrouter"].is_callable is False
    assert access["openrouter"].reason == provider_access.REASON_NO_CREDITS
    assert access["openrouter"].message == "Top up, or add your own key."
    assert (access["deepseek"].is_callable, access["deepseek"].pays) == (True, provider_access.PAYS_OWN_KEY)


def test_where_the_install_keeps_keys_to_itself_no_reason_asks_the_workspace_to_add_one(world, monkeypatch):
    _hosted(world, monkeypatch, spendable=0)
    monkeypatch.setattr(config, "WORKSPACE_KEYS_ALLOWED", False)

    access = _assert_parity(world, own_keys_only=True)

    assert access["openrouter"].reason == provider_access.REASON_NO_CREDITS, "the code never changes"
    assert access["deepseek"].is_callable is False, "its saved key is not read"
    for reason in (provider_access.REASON_NO_KEY, provider_access.REASON_NO_CREDITS,
                   provider_access.REASON_OWN_KEY_ONLY):
        words = provider_access.ProviderAccess(provider="openai", is_callable=False, reason=reason).message
        assert "administrator sets the keys" in words, reason
        assert "add one" not in words.lower() and "your own key" not in words.lower(), reason


@pytest.mark.parametrize("slug, alias", [("bedrock", "aws_bedrock"), ("azure", "azure_openai"), ("grok", "xai")])
def test_a_call_by_an_alias_finds_the_key_the_answer_counts_by_its_slug(world, slug, alias):
    _own_key(world, slug, switch=True)

    access = provider_access.workspace_provider_access(world.db, world.workspace)
    resolved = resolve_provider_key(world.db, alias, workspace_id=world.workspace, agent_name="parity")

    assert (access[slug].is_callable, access[slug].lane) == (True, provider_access.LANE_OWN_KEY)
    assert carries_calls(resolved) and resolved.is_byok, f"{alias} finds the key saved under {slug}"


def test_where_a_workspace_may_add_a_key_the_reasons_say_so(monkeypatch):
    monkeypatch.setattr(config, "WORKSPACE_KEYS_ALLOWED", True)

    for reason, words in provider_access.REASON_MESSAGES.items():
        assert provider_access.ProviderAccess(provider="openai", is_callable=False, reason=reason).message == words


def test_a_hosted_workspace_with_credits_is_paid_with_credits(world, monkeypatch):
    _hosted(world, monkeypatch, spendable=100)

    access = _assert_parity(world)

    assert (access["openrouter"].is_callable, access["openrouter"].pays) == (True, provider_access.PAYS_CREDITS)


def test_the_credit_check_is_the_factorys_with_no_background_work(world, monkeypatch):
    asked = []

    def funding(_db, workspace_id, background=False):
        asked.append((workspace_id, background))
        return Funding(FUNDED_BY_LOCAL)

    monkeypatch.setattr(routing, "workspace_funding", funding)

    provider_access.workspace_provider_access(world.db, world.workspace)

    assert asked == [(world.workspace, False)]
    assert provider_access.install_lanes_unfunded(world.db, None) is False


# ── each install lock ───────────────────────────────────────────────────────


@pytest.mark.parametrize("unfunded", [False, True])
def test_under_a_bedrock_lock_only_bedrock_is_callable_by_the_pods_role(world, monkeypatch, unfunded):
    _lock(monkeypatch, "bedrock")
    monkeypatch.setattr(config, "AWS_USE_WORKLOAD_IDENTITY", True)
    monkeypatch.setattr(config, "OPENAI_API_KEY", "env-key")
    _own_key(world, "anthropic", switch=True)
    world.operator.add("google")
    world.funding = Funding(FUNDED_BY_CREDITS, spendable=0) if unfunded else Funding(FUNDED_BY_LOCAL)

    access = _assert_parity(world, own_keys_only=unfunded)

    assert {slug for slug, found in access.items() if found.is_callable} == {"bedrock"}
    assert access["bedrock"].lane == provider_access.LANE_INSTALL_LOCK
    assert access["anthropic"].reason == provider_access.REASON_LOCKED


def test_under_a_bedrock_lock_without_the_pods_role_nothing_is_callable(world, monkeypatch):
    _lock(monkeypatch, "bedrock")
    _own_key(world, "bedrock", switch=True)

    access = _assert_parity(world)

    assert not any(found.is_callable for found in access.values())
    assert access["bedrock"].reason == provider_access.REASON_NO_KEY


def test_under_an_own_server_lock_only_the_installs_server_is_callable(world, monkeypatch):
    _lock(monkeypatch, OWN)
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", SERVER_ADDRESS)
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "env-key")
    _own_key(world, "openrouter", switch=True)

    access = _assert_parity(world)

    assert {slug for slug, found in access.items() if found.is_callable} == {OWN}
    assert (access[OWN].lane, access[OWN].pays) == (provider_access.LANE_INSTALL_LOCK,
                                                    provider_access.PAYS_OWN_SERVER)


# ── R5: who pays ────────────────────────────────────────────────────────────


def test_who_pays_for_each_lane():
    assert provider_access.who_pays("anthropic", provider_access.LANE_OWN_KEY, True) == provider_access.PAYS_OWN_KEY
    assert provider_access.who_pays("anthropic", provider_access.LANE_ENV, True) == provider_access.PAYS_CREDITS
    assert provider_access.who_pays("anthropic", provider_access.LANE_ENV, False) == \
        provider_access.PAYS_INSTALL_KEY
    assert provider_access.who_pays("nvidia", provider_access.LANE_OWN_KEY, True) == provider_access.PAYS_FREE
    assert provider_access.who_pays(OWN, provider_access.LANE_OWN_KEY, False) == provider_access.PAYS_OWN_SERVER
    assert provider_access.who_pays(OWN, provider_access.LANE_INSTALL_SERVER, False) == \
        provider_access.PAYS_OWN_SERVER


def test_a_workspaces_own_server_is_paid_by_its_server(world):
    _own_key(world, OWN, switch=True)

    access = _assert_parity(world)[OWN]

    assert (access.lane, access.pays) == (provider_access.LANE_OWN_KEY, provider_access.PAYS_OWN_SERVER)


# ── the marketplace reads the answer ────────────────────────────────────────


def _detail(world, model_id: str, provider: str):
    """A model as the catalogue answers it for this workspace (PRD-287 US-306 deleted the detail route)."""
    row = llm_marketplace.route_for_workspace(world.db, model_id, provider, world.workspace)
    return llm_marketplace._model_to_out(
        row, available_providers=provider_access.callable_providers(world.db, world.workspace))


def test_the_marketplaces_key_available_follows_the_callable_rule(world, monkeypatch):
    add_priced_model(world.db, "moonshotai/kimi-k3", provider="openrouter")
    _own_key(world, "openrouter", switch=False)

    assert _detail(world, "moonshotai/kimi-k3", "openrouter").key_available is False  # a saved key, switch off

    _own_key(world, "openrouter", switch=True)
    assert _detail(world, "moonshotai/kimi-k3", "openrouter").key_available is True


def test_the_marketplaces_key_available_is_closed_when_credits_cannot_pay(world, monkeypatch):
    add_priced_model(world.db, "moonshotai/kimi-k3", provider="openrouter")
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    monkeypatch.setattr(config, "OPENROUTER_API_KEY", "env-key")

    world.funding = Funding(FUNDED_BY_CREDITS, spendable=5)
    assert _detail(world, "moonshotai/kimi-k3", "openrouter").key_available is True

    world.funding = Funding(FUNDED_BY_CREDITS, spendable=0)
    assert _detail(world, "moonshotai/kimi-k3", "openrouter").key_available is False


def test_the_superseded_copies_of_the_rule_are_gone():
    for name in ("_get_available_providers", "_byok_providers", "_stored_platform_providers", "_has_stored_key"):
        assert not hasattr(llm_marketplace, name), name


def test_workspace_ids_are_read_as_uuids(world):
    assert isinstance(world.workspace, UUID)
    _own_key(world, "deepseek", switch=True)
    assert provider_access.own_key_slugs(world.db, str(world.workspace)) == frozenset({"deepseek"})
