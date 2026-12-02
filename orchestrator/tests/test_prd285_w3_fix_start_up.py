"""PRD-285 §5.9: the start-up of an install locked to its own model server, four rules made true.

- ``OWN_MODEL_BASE_URL`` must be an address a call can go to: http:// or https://, a host, no ? or #
  part. Any non-empty value used to pass.
- An out-of-range ``CONTEXT_FIT_MARGIN`` or ``OWN_MODEL_MIN_INPUT_TOKENS`` reached start-up as the size
  rule's ``FitSettingRefused`` (the entries are judged by them). Under this lock it is an
  ``EditionNotReady`` in the lock's words, naming the setting. A Bedrock lock does not judge entries.
- ``own_server_catalog.named_entries`` kept a name's first entry, so a refused first entry hid a good
  later one the seed accepts. It now judges a name as the seed does.
- The declared embedding size agrees with the indexes in use (§5.9). Wave 2's
  ``embedding_sizes.verify_embedding_sizes`` already runs and compares under this lock with
  ``EMBEDDING_PROVIDER`` empty: the lock chooses the provider (``embedding_manager._provider_and_model``),
  so the choice is set. Pinned here: a disagreeing size stops the start, an agreeing one does not.

No database, no network: settings are dicts, the memory store is a stub.
"""
from __future__ import annotations

import asyncio
import json
import sys
import types

import pytest

import core.llm.embedding_manager as em
import core.llm.manager as llm_manager
from config import config
from core import editions
from core.edition_start_up import EditionNotReady
from core.llm import embedding_sizes, own_server_lock
from core.llm.clients import openai_embedding as oe
from core.llm.embedding_sizes import EmbeddingSettingsError
from core.llm.model_policy_install import validate_install_model_settings
from core.llm.own_server_catalog import named_entries

ENTERPRISE = editions.capabilities_for(editions.EDITION_ENTERPRISE)
CHAT = "gpt-oss-20b"
EMBEDDER = "nomic-embed-text"
WINDOW = 32_768
ADDRESS = "http://models.internal.example:8000/v1"
TOO_SMALL = {"model_id": CHAT, "context_window": 4_096, "max_output_tokens": 4_096}
GOOD = {"model_id": CHAT, "context_window": WINDOW}


def _own_env(**overrides):
    base = {
        "ENTERPRISE_LLM_PROVIDER": "own_server", "ENTERPRISE_ALLOWED_MODELS": CHAT, "ENTERPRISE_DEFAULT_MODEL": "",
        "ENTERPRISE_SYSTEM_MODEL": "", "ENTERPRISE_EMBEDDING_MODEL": EMBEDDER, "OWN_MODEL_BASE_URL": ADDRESS,
        "OWN_MODEL_MODELS": json.dumps([GOOD]), "OWN_MODEL_EMBEDDING_DIMENSION": 768, "EMBEDDING_PROVIDER": "",
        "EMBEDDING_MODEL": "", "AWS_USE_WORKLOAD_IDENTITY": False, "AWS_REGION": "", "AWS_ACCESS_KEY_ID": "",
        "AWS_SECRET_ACCESS_KEY": "", "AWS_BEARER_TOKEN_BEDROCK": "",
    }
    return {**base, **overrides}


@pytest.fixture(autouse=True)
def _sizes_in_range(monkeypatch):
    monkeypatch.setattr(config, "OWN_MODEL_MIN_INPUT_TOKENS", 24_000)
    monkeypatch.setattr(config, "CONTEXT_FIT_MARGIN", 0.05)


# ── the address ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("address", [
    "models.internal.example:8000/v1",          # no scheme
    "ftp://models.internal.example/v1",         # another scheme
    "http:///v1",                               # no host
    "http://models.internal.example/v1?key=x",  # a query
    "http://models.internal.example/v1?",       # an empty query is still a ? part
    "http://models.internal.example/v1#top",    # a fragment
    "http://[::1",                              # not readable
])
def test_an_address_a_call_cannot_go_to_is_refused(address):
    with pytest.raises(EditionNotReady) as refused:
        validate_install_model_settings(ENTERPRISE, _own_env(OWN_MODEL_BASE_URL=address))
    assert str(refused.value) == own_server_lock.BAD_ADDRESS
    assert "OWN_MODEL_BASE_URL" in str(refused.value)


@pytest.mark.parametrize("address", ["https://models.internal.example/v1", "HTTP://10.0.0.5:8000/v1",
                                     "http://[::1]:8000/v1"])
def test_an_http_or_https_address_with_a_host_starts(address):
    validate_install_model_settings(ENTERPRISE, _own_env(OWN_MODEL_BASE_URL=address))


# ── the size settings the entries are judged by ─────────────────────────────


@pytest.mark.parametrize("name,value", [("CONTEXT_FIT_MARGIN", 0.5), ("CONTEXT_FIT_MARGIN", -0.1),
                                        ("OWN_MODEL_MIN_INPUT_TOKENS", 0), ("OWN_MODEL_MIN_INPUT_TOKENS", -1)])
def test_a_size_setting_out_of_range_refuses_the_start_in_the_locks_words(monkeypatch, name, value):
    monkeypatch.setattr(config, name, value)

    with pytest.raises(EditionNotReady) as refused:
        validate_install_model_settings(ENTERPRISE, _own_env())

    message = str(refused.value)
    assert message.startswith("ENTERPRISE_LLM_PROVIDER=own_server") and name in message


def test_a_bedrock_lock_does_not_judge_the_size_settings(monkeypatch):
    monkeypatch.setattr(config, "CONTEXT_FIT_MARGIN", 0.5)
    validate_install_model_settings(ENTERPRISE, {
        "ENTERPRISE_LLM_PROVIDER": "bedrock", "ENTERPRISE_ALLOWED_MODELS": "amazon.nova-lite-v1:0",
        "ENTERPRISE_EMBEDDING_MODEL": "amazon.titan-embed-text-v2:0", "AWS_USE_WORKLOAD_IDENTITY": True,
        "AWS_REGION": "eu-north-1", "EMBEDDING_PROVIDER": "bedrock", "VECTOR_STORE_DIMENSIONS": "1024",
        "S3_VECTORS_DIMENSION": "1024", "FIELD_EMBEDDING_DIM": "1024"})


# ── a name given twice is judged as the seed judges it ──────────────────────


def test_a_refused_first_entry_does_not_hide_a_good_later_one():
    assert named_entries(json.dumps([TOO_SMALL, GOOD])) == {CHAT: None}
    validate_install_model_settings(ENTERPRISE, _own_env(OWN_MODEL_MODELS=json.dumps([TOO_SMALL, GOOD])))


def test_a_good_first_entry_is_kept_over_a_refused_later_one():
    assert named_entries(json.dumps([GOOD, TOO_SMALL])) == {CHAT: None}


def test_a_name_whose_every_entry_is_refused_carries_its_first_refusal():
    second = {"model_id": CHAT, "context_window": WINDOW, "supports_vision": "yes"}
    named = named_entries(json.dumps([TOO_SMALL, second]))
    assert named[CHAT] is not None and "OWN_MODEL_MIN_INPUT_TOKENS" in named[CHAT]
    with pytest.raises(EditionNotReady, match="OWN_MODEL_MODELS entry is refused"):
        validate_install_model_settings(ENTERPRISE, _own_env(OWN_MODEL_MODELS=json.dumps([TOO_SMALL, second])))


# ── the declared embedding size against the indexes in use ──────────────────


@pytest.fixture
def locked_embeddings(monkeypatch):
    """Locked to your own server, ``EMBEDDING_PROVIDER`` empty, the stored setting still on OpenRouter;
    768 declared; both indexes in use at 2,048; no client may be built."""
    monkeypatch.setitem(sys.modules, "core.llm.workspace_keys",
                        types.SimpleNamespace(get_platform_workspace_key=lambda *_a, **_k: None))
    monkeypatch.setattr(em, "get_credential_field", lambda *_a, **_k: None)
    for name, value in {"ENTERPRISE_LLM_PROVIDER": "own_server", "ENTERPRISE_ALLOWED_MODELS": CHAT,
                        "ENTERPRISE_DEFAULT_MODEL": CHAT, "ENTERPRISE_SYSTEM_MODEL": CHAT,
                        "ENTERPRISE_EMBEDDING_MODEL": EMBEDDER, "EMBEDDING_PROVIDER": "", "EMBEDDING_MODEL": "",
                        "OWN_MODEL_BASE_URL": ADDRESS, "OWN_MODEL_EMBEDDING_BASE_URL": "",
                        "OWN_MODEL_EMBEDDING_DIMENSION": 768, "VECTOR_STORE_DIMENSIONS": 2048,
                        "S3_VECTORS_DIMENSION": 2048, "FIELD_EMBEDDING_DIM": 2048, "S3_VECTORS_ENABLED": True,
                        "QDRANT_URL": "http://qdrant.invalid:6333", "QDRANT_API_KEY": ""}.items():
        monkeypatch.setattr(config, name, value)
    stored = {"provider": "openrouter", "model": "openai/text-embedding-3-small", "dimensions": "2048"}
    monkeypatch.setattr(llm_manager, "get_system_setting",
                        lambda category, key, default=None: stored.get(key, default) if category == "embeddings"
                        else default)

    async def answers(transport=None):
        return True

    monkeypatch.setattr(embedding_sizes, "memory_store_answers", answers)
    monkeypatch.setattr(oe, "AsyncOpenAI", lambda **_kw: pytest.fail("the size check built a client"))
    return monkeypatch


def test_under_the_lock_a_declared_size_the_indexes_do_not_take_stops_the_start(locked_embeddings):
    with pytest.raises(EmbeddingSettingsError) as refused:
        asyncio.run(embedding_sizes.verify_embedding_sizes())

    message = str(refused.value)
    assert "OWN_MODEL_EMBEDDING_DIMENSION is 768" in message and EMBEDDER in message
    assert "S3_VECTORS_DIMENSION is 2048" in message and "FIELD_EMBEDDING_DIM is 2048" in message


def test_under_the_lock_sizes_that_agree_start(locked_embeddings):
    locked_embeddings.setattr(config, "S3_VECTORS_DIMENSION", 768)
    locked_embeddings.setattr(config, "FIELD_EMBEDDING_DIM", 768)

    asyncio.run(embedding_sizes.verify_embedding_sizes())
