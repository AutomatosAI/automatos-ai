"""PRD-285 US-301 (§5.9): the start-up of an enterprise install locked to its own model server.

``ENTERPRISE_LLM_PROVIDER=own_server`` joins ``bedrock`` in ``LOCKED_PROVIDERS``. Its start-up rules
(``core.llm.own_server_lock.validate_own_server_lock``, reached through PRD-284's
``validate_install_model_settings``), each refusal naming its setting:

- ``OWN_MODEL_BASE_URL`` is set;
- ``ENTERPRISE_ALLOWED_MODELS`` names at least one model, each an entry of ``OWN_MODEL_MODELS`` the
  seed accepts (the size rule included), and ``OWN_MODEL_MODELS`` is a JSON list;
- PRD-284's default-model and system-model rules;
- ``ENTERPRISE_EMBEDDING_MODEL`` is set, ``EMBEDDING_PROVIDER`` is empty or ``own_server``,
  ``EMBEDDING_MODEL`` is empty or the same model, and ``OWN_MODEL_EMBEDDING_DIMENSION`` is declared;
- the AWS checks are a Bedrock lock's alone.

``config._install_model_env`` hands the three own-server settings to the check. A Bedrock lock and an
unlocked install start as they did. Pure unit tests: no database, no network.
"""
from __future__ import annotations

import json

import pytest

from config import config
from core import editions
from core.edition_start_up import EditionNotReady
from core.llm import own_server_lock
from core.llm.model_policy_install import LOCKED_PROVIDERS, validate_install_model_settings

ENTERPRISE = editions.capabilities_for(editions.EDITION_ENTERPRISE)
LOCAL = editions.capabilities_for(editions.EDITION_LOCAL)
SAAS = editions.capabilities_for(editions.EDITION_SAAS)

CHAT = "gpt-oss-20b"
SECOND = "qwen3-32b"
EMBEDDER = "nomic-embed-text"
WINDOW = 32_768
ADDRESS = "http://models.internal.example:8000/v1"


def _models(*entries):
    return json.dumps(list(entries))


def _entry(model_id, window=WINDOW, **extra):
    return {"model_id": model_id, "context_window": window, **extra}


def _own_env(**overrides):
    base = {
        "ENTERPRISE_LLM_PROVIDER": "own_server",
        "ENTERPRISE_ALLOWED_MODELS": f"{CHAT},{SECOND}",
        "ENTERPRISE_DEFAULT_MODEL": CHAT,
        "ENTERPRISE_SYSTEM_MODEL": SECOND,
        "ENTERPRISE_EMBEDDING_MODEL": EMBEDDER,
        "OWN_MODEL_BASE_URL": ADDRESS,
        "OWN_MODEL_MODELS": _models(_entry(CHAT), _entry(SECOND)),
        "OWN_MODEL_EMBEDDING_DIMENSION": 768,
        "EMBEDDING_PROVIDER": "",
        "EMBEDDING_MODEL": "",
        "AWS_USE_WORKLOAD_IDENTITY": False,
        "AWS_REGION": "",
        "AWS_ACCESS_KEY_ID": "",
        "AWS_SECRET_ACCESS_KEY": "",
        "AWS_BEARER_TOKEN_BEDROCK": "",
    }
    base.update(overrides)
    return base


def _refused(env, *names):
    with pytest.raises(EditionNotReady) as refused:
        validate_install_model_settings(ENTERPRISE, env)
    for name in names:
        assert name in str(refused.value)
    return str(refused.value)


@pytest.fixture(autouse=True)
def _default_turn_size(monkeypatch):
    # The size rule judges each OWN_MODEL_MODELS entry against the least room a turn needs.
    monkeypatch.setattr(config, "OWN_MODEL_MIN_INPUT_TOKENS", 24_000)


# ── the lock is accepted ────────────────────────────────────────────────────


def test_own_server_is_a_locked_provider():
    assert LOCKED_PROVIDERS == frozenset({"bedrock", "own_server"})


def test_a_correct_own_server_lock_starts():
    validate_install_model_settings(ENTERPRISE, _own_env())


def test_one_model_needs_no_default_and_the_provider_may_be_named_for_embeddings():
    validate_install_model_settings(ENTERPRISE, _own_env(
        ENTERPRISE_ALLOWED_MODELS=CHAT, ENTERPRISE_DEFAULT_MODEL="", ENTERPRISE_SYSTEM_MODEL="",
        OWN_MODEL_MODELS=_models(_entry(CHAT)), EMBEDDING_PROVIDER="own_server", EMBEDDING_MODEL=EMBEDDER,
        OWN_MODEL_EMBEDDING_DIMENSION="1024"))


def test_the_aws_checks_are_a_bedrock_locks_alone():
    # No workload identity, no region, a static AWS key: each refuses a Bedrock lock, none this one.
    validate_install_model_settings(ENTERPRISE, _own_env(AWS_ACCESS_KEY_ID="example-static-id",
                                                         AWS_USE_WORKLOAD_IDENTITY=False, AWS_REGION=""))


@pytest.mark.parametrize("caps", [LOCAL, SAAS])
def test_the_lock_is_still_enterprise_only(caps):
    with pytest.raises(EditionNotReady, match="enterprise"):
        validate_install_model_settings(caps, _own_env())


# ── each rule, refused with its setting named ───────────────────────────────


def test_no_address_is_refused():
    assert _refused(_own_env(OWN_MODEL_BASE_URL=""), "OWN_MODEL_BASE_URL") == own_server_lock.NO_ADDRESS


def test_no_allowed_model_is_refused():
    assert _refused(_own_env(ENTERPRISE_ALLOWED_MODELS=" , "), "ENTERPRISE_ALLOWED_MODELS") == \
        own_server_lock.NO_ALLOWED_MODELS


def test_a_model_the_list_does_not_hold_is_refused():
    message = _refused(_own_env(ENTERPRISE_ALLOWED_MODELS=f"{CHAT},not-on-the-server"),
                       "ENTERPRISE_ALLOWED_MODELS", "OWN_MODEL_MODELS", "not-on-the-server")
    assert message == own_server_lock.NOT_LISTED.format(model="not-on-the-server")


def test_an_empty_list_holds_no_model():
    _refused(_own_env(OWN_MODEL_MODELS=""), "OWN_MODEL_MODELS", CHAT)


def test_names_are_matched_exactly():
    _refused(_own_env(ENTERPRISE_ALLOWED_MODELS="GPT-OSS-20B", ENTERPRISE_DEFAULT_MODEL="",
                      ENTERPRISE_SYSTEM_MODEL=""), "GPT-OSS-20B", "OWN_MODEL_MODELS")


def test_a_list_that_is_not_a_json_list_is_refused():
    assert _refused(_own_env(OWN_MODEL_MODELS='{"model_id": "gpt-oss-20b"}'), "OWN_MODEL_MODELS") == \
        own_server_lock.MODELS_NOT_A_LIST
    _refused(_own_env(OWN_MODEL_MODELS="[not json"), "OWN_MODEL_MODELS")


def test_a_model_whose_entry_the_size_rule_refuses_is_refused():
    too_small = _entry("tiny-model", 4_096, max_output_tokens=4_096)
    message = _refused(_own_env(ENTERPRISE_ALLOWED_MODELS=f"{CHAT},tiny-model",
                                OWN_MODEL_MODELS=_models(_entry(CHAT), too_small)),
                       "ENTERPRISE_ALLOWED_MODELS", "OWN_MODEL_MODELS", "tiny-model")
    assert message.startswith("ENTERPRISE_ALLOWED_MODELS names 'tiny-model', whose OWN_MODEL_MODELS entry is refused")


def test_a_refused_entry_the_lock_does_not_allow_is_left_to_the_seed():
    too_small = _entry("tiny-model", 4_096, max_output_tokens=4_096)
    validate_install_model_settings(ENTERPRISE, _own_env(OWN_MODEL_MODELS=_models(_entry(CHAT), _entry(SECOND),
                                                                                   too_small)))


def test_a_default_is_required_for_more_than_one_model():
    _refused(_own_env(ENTERPRISE_DEFAULT_MODEL=""), "ENTERPRISE_DEFAULT_MODEL", "more than one model")


def test_the_default_must_be_allowed():
    _refused(_own_env(ENTERPRISE_DEFAULT_MODEL="other-model"), "ENTERPRISE_DEFAULT_MODEL", "other-model")


def test_the_system_model_must_be_allowed():
    _refused(_own_env(ENTERPRISE_SYSTEM_MODEL="other-model"), "ENTERPRISE_SYSTEM_MODEL", "other-model")


def test_no_embedding_model_is_refused():
    assert _refused(_own_env(ENTERPRISE_EMBEDDING_MODEL=""), "ENTERPRISE_EMBEDDING_MODEL") == \
        own_server_lock.NO_EMBEDDING_MODEL


@pytest.mark.parametrize("provider", ["bedrock", "openai", "openrouter"])
def test_another_embedding_provider_is_refused(provider):
    _refused(_own_env(EMBEDDING_PROVIDER=provider), "EMBEDDING_PROVIDER", provider)


def test_another_embedding_model_is_refused():
    _refused(_own_env(EMBEDDING_MODEL="other-embedder"), "EMBEDDING_MODEL", "ENTERPRISE_EMBEDDING_MODEL")


@pytest.mark.parametrize("size", [0, "", "0", "-1", "large", None, True])
def test_an_undeclared_embedding_size_is_refused(size):
    assert _refused(_own_env(OWN_MODEL_EMBEDDING_DIMENSION=size), "OWN_MODEL_EMBEDDING_DIMENSION") == \
        own_server_lock.NO_EMBEDDING_SIZE


# ── what the check is handed ────────────────────────────────────────────────


def test_config_hands_the_own_server_settings_to_the_check(monkeypatch):
    monkeypatch.setattr(config, "OWN_MODEL_BASE_URL", ADDRESS)
    monkeypatch.setattr(config, "OWN_MODEL_MODELS", _models(_entry(CHAT)))
    monkeypatch.setattr(config, "OWN_MODEL_EMBEDDING_DIMENSION", 768)

    env = config._install_model_env()

    assert env["OWN_MODEL_BASE_URL"] == ADDRESS
    assert env["OWN_MODEL_MODELS"] == _models(_entry(CHAT))
    assert env["OWN_MODEL_EMBEDDING_DIMENSION"] == 768


# ── a Bedrock lock and an unlocked install start as they did ────────────────


def _bedrock_env(**overrides):
    base = {
        "ENTERPRISE_LLM_PROVIDER": "bedrock",
        "ENTERPRISE_ALLOWED_MODELS": "amazon.nova-lite-v1:0",
        "ENTERPRISE_DEFAULT_MODEL": "",
        "ENTERPRISE_SYSTEM_MODEL": "",
        "ENTERPRISE_EMBEDDING_MODEL": "amazon.titan-embed-text-v2:0",
        "AWS_USE_WORKLOAD_IDENTITY": True,
        "AWS_REGION": "eu-north-1",
        "AWS_ACCESS_KEY_ID": "",
        "AWS_SECRET_ACCESS_KEY": "",
        "AWS_BEARER_TOKEN_BEDROCK": "",
        "EMBEDDING_PROVIDER": "bedrock",
        "EMBEDDING_MODEL": "amazon.titan-embed-text-v2:0",
        "VECTOR_STORE_DIMENSIONS": "1024",
        "S3_VECTORS_DIMENSION": "1024",
        "FIELD_EMBEDDING_DIM": "1024",
    }
    base.update(overrides)
    return base


def test_a_bedrock_lock_still_starts_and_ignores_the_own_server_settings():
    validate_install_model_settings(ENTERPRISE, _bedrock_env(OWN_MODEL_BASE_URL="", OWN_MODEL_MODELS="",
                                                             OWN_MODEL_EMBEDDING_DIMENSION=0))


@pytest.mark.parametrize("setting,value", [
    ("AWS_USE_WORKLOAD_IDENTITY", False),
    ("AWS_REGION", ""),
    ("EMBEDDING_PROVIDER", "own_server"),
    ("S3_VECTORS_DIMENSION", "768"),
])
def test_a_bedrock_lock_keeps_its_own_rules(setting, value):
    with pytest.raises(EditionNotReady, match=setting):
        validate_install_model_settings(ENTERPRISE, _bedrock_env(**{setting: value}))


@pytest.mark.parametrize("caps", [LOCAL, SAAS, ENTERPRISE])
def test_an_unlocked_install_is_not_checked(caps):
    validate_install_model_settings(caps, {"OWN_MODEL_BASE_URL": "", "OWN_MODEL_MODELS": "[broken",
                                           "OWN_MODEL_EMBEDDING_DIMENSION": 0})
