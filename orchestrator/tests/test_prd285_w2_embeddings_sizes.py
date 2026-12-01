"""PRD-285 US-201 — the size of your own model server's vectors is declared, never guessed.

``OWN_MODEL_EMBEDDING_DIMENSION`` is required with ``EMBEDDING_PROVIDER=own_server``. At start-up
(``core.llm.embedding_sizes.verify_embedding_sizes``), as PRD-278 does for Bedrock:

- a missing size refuses the start, naming the setting;
- a declared size that disagrees with an index in use (``S3_VECTORS_DIMENSION`` when S3 Vectors is
  on, ``FIELD_EMBEDDING_DIM`` when the memory store answers) refuses the start, naming the settings
  and both numbers;
- sizes that agree, or an index not in use, start; no call is made to the server.

The code index's column follows the declared size, never the stored ``dimensions`` setting.
No network, no database: settings are a dict, the memory store is a stub.
"""
from __future__ import annotations

import asyncio
import sys
import types
from types import SimpleNamespace

import pytest

import core.llm.embedding_manager as em
import core.llm.manager as llm_manager
from config import config
from core.llm import embedding_sizes
from core.llm.clients import openai_embedding as oe
from core.llm.embedding_sizes import EmbeddingSettingsError

OWN = "own_server"
MODEL = "nomic-embed-text"
DECLARED = 768


@pytest.fixture(autouse=True)
def own_server_install(monkeypatch):
    """Your own model server chosen in the environment with an address and a declared size of 768; the
    index sizes at their 2,048 defaults, both indexes in use; no client may be built."""
    monkeypatch.setitem(sys.modules, "core.llm.workspace_keys",
                        types.SimpleNamespace(get_platform_workspace_key=lambda *_a, **_k: None))
    monkeypatch.setattr(em, "get_credential_field", lambda *_a, **_k: None)
    for name, value in {"EMBEDDING_PROVIDER": OWN, "EMBEDDING_MODEL": MODEL,
                        "OWN_MODEL_BASE_URL": "http://chat-server:8000/v1", "OWN_MODEL_API_KEY": None,
                        "OWN_MODEL_EMBEDDING_BASE_URL": "", "OWN_MODEL_EMBEDDING_API_KEY": "",
                        "OWN_MODEL_EMBEDDING_DIMENSION": DECLARED, "VECTOR_STORE_DIMENSIONS": 2048,
                        "S3_VECTORS_DIMENSION": 2048, "FIELD_EMBEDDING_DIM": 2048, "S3_VECTORS_ENABLED": True,
                        "QDRANT_URL": "http://qdrant.invalid:6333", "QDRANT_API_KEY": ""}.items():
        monkeypatch.setattr(config, name, value)
    _settings(monkeypatch, {"dimensions": "2048"})
    _store(monkeypatch, answers=True)
    monkeypatch.setattr(oe, "AsyncOpenAI", lambda **_kw: pytest.fail("the size check built a client"))


def _settings(monkeypatch, rows: dict) -> None:
    monkeypatch.setattr(llm_manager, "get_system_setting",
                        lambda category, key, default=None: rows.get(key) if category == "embeddings"
                        and rows.get(key) else default)


def _store(monkeypatch, *, answers: bool) -> list:
    asked = []

    async def probe(transport=None):
        asked.append(True)
        return answers

    monkeypatch.setattr(embedding_sizes, "memory_store_answers", probe)
    return asked


def _check() -> None:
    asyncio.run(embedding_sizes.verify_embedding_sizes())


@pytest.mark.parametrize("declared", [0, -5])
def test_a_missing_size_refuses_the_start_and_names_the_setting(monkeypatch, declared):
    monkeypatch.setattr(config, "OWN_MODEL_EMBEDDING_DIMENSION", declared)
    asked = _store(monkeypatch, answers=True)

    with pytest.raises(EmbeddingSettingsError) as refused:
        _check()

    message = str(refused.value)
    assert "own_server" in message and "OWN_MODEL_EMBEDDING_DIMENSION" in message
    assert "never guessed" in message and asked == []


def test_a_declared_size_that_disagrees_with_the_indexes_in_use_refuses_the_start(monkeypatch):
    with pytest.raises(EmbeddingSettingsError) as refused:
        _check()

    message = str(refused.value)
    assert f"OWN_MODEL_EMBEDDING_DIMENSION is {DECLARED}" in message
    assert "S3_VECTORS_DIMENSION is 2048" in message and "FIELD_EMBEDDING_DIM is 2048" in message
    assert MODEL in message


def test_only_the_index_that_disagrees_is_named(monkeypatch):
    monkeypatch.setattr(config, "S3_VECTORS_DIMENSION", DECLARED)

    with pytest.raises(EmbeddingSettingsError) as refused:
        _check()

    message = str(refused.value)
    assert "FIELD_EMBEDDING_DIM is 2048" in message and "S3_VECTORS_DIMENSION is" not in message


def test_the_stored_provider_own_server_is_checked_the_same_way(monkeypatch):
    """Chosen in Settings (the stored row), not in the environment: the size is still the declared one."""
    monkeypatch.setattr(config, "EMBEDDING_PROVIDER", None)
    _settings(monkeypatch, {"provider": OWN, "model": MODEL, "dimensions": "2048"})

    with pytest.raises(EmbeddingSettingsError, match=f"OWN_MODEL_EMBEDDING_DIMENSION is {DECLARED}"):
        _check()


def test_sizes_that_agree_start(monkeypatch):
    monkeypatch.setattr(config, "S3_VECTORS_DIMENSION", DECLARED)
    monkeypatch.setattr(config, "FIELD_EMBEDDING_DIM", DECLARED)
    asked = _store(monkeypatch, answers=True)

    _check()

    assert asked == [], "the memory store is asked only when its size disagrees"


def test_an_index_not_in_use_is_not_compared(monkeypatch):
    monkeypatch.setattr(config, "S3_VECTORS_ENABLED", False)
    _store(monkeypatch, answers=False)

    _check()


def test_the_stored_dimensions_setting_never_gives_your_own_servers_size(monkeypatch):
    _settings(monkeypatch, {"dimensions": "1536"})

    choice = em.read_embedding_choice()

    assert (choice.provider, choice.dimension, choice.dimension_setting) == (
        OWN, DECLARED, "OWN_MODEL_EMBEDDING_DIMENSION")


@pytest.mark.parametrize("provider,expected", [(OWN, DECLARED), ("openrouter", 2048)])
def test_the_code_indexs_column_follows_the_declared_size_not_the_stored_one(monkeypatch, provider, expected):
    from modules.codegraph.codegraph_service import CodeGraphService

    monkeypatch.setattr(config, "EMBEDDING_PROVIDER", provider)
    service = CodeGraphService.__new__(CodeGraphService)
    service.embedding_manager = SimpleNamespace(get_dimension=lambda: DECLARED)

    assert service._wanted_embedding_dimension() == expected
