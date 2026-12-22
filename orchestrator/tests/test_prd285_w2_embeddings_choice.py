"""PRD-285 US-201 and D-10 — where embeddings on your own server are chosen, and what else holds.

- ``own_server`` is among the allowed values of the ``embeddings.provider`` setting, in the seed and
  as the settings screen is given them;
- ``huggingface_local`` (the in-process embedder, which needs ``sentence-transformers``, not in the
  shipped image) is not offered where its library is missing and is offered where it is present; the
  stored row is never changed; choosing it where the library is missing gives a plain error that says
  the library is not installed and names ``own_server``;
- OpenAI, OpenRouter and Bedrock embeddings build exactly as before, with your own server's settings
  all set beside them.

No network, no database: the seed runs on a fake session, settings are a dict, keys are faked.
"""
from __future__ import annotations

import asyncio
import sys
import types
from datetime import datetime
from types import SimpleNamespace

import pytest

import core.llm.embedding_manager as em
import core.llm.manager as llm_manager
from config import config
from core.llm.clients import huggingface_embedding
from core.llm.clients.azure_embedding import AzureEmbeddingProvider
from core.llm.clients.base import EmbeddingConfig, EmbeddingProvider, EmbeddingUnavailableError
from core.llm.clients.bedrock_embedding import BedrockEmbeddingProvider, DEFAULT_BEDROCK_EMBEDDING_MODEL
from core.llm.clients.openai_embedding import OpenAIEmbeddingProvider
from core.llm.clients.openrouter_embedding import OpenRouterEmbeddingProvider
from core.models.system_settings import SystemSettingResponse

OWN = "own_server"
LOCAL = "huggingface_local"
STORED_KEY = "stored-" + "key-example"
OPTIONS = ["openrouter", "openai", "azure", "google", "cohere", "bedrock", OWN, LOCAL, "huggingface_api", "disabled"]


@pytest.fixture(autouse=True)
def every_own_server_setting_set(monkeypatch):
    """Your own server's settings all set (they must change nothing for another provider); the
    environment chooses no embedding provider; every key lookup finds ``STORED_KEY``."""
    for name, value in {"EMBEDDING_PROVIDER": None, "EMBEDDING_MODEL": None,
                        "OWN_MODEL_BASE_URL": "http://chat-server:8000/v1", "OWN_MODEL_API_KEY": "chat-example",
                        "OWN_MODEL_EMBEDDING_BASE_URL": "http://embed-server:8080/v1",
                        "OWN_MODEL_EMBEDDING_API_KEY": "embed-example", "OWN_MODEL_EMBEDDING_DIMENSION": 768,
                        "VECTOR_STORE_DIMENSIONS": 2048}.items():
        monkeypatch.setattr(config, name, value)
    monkeypatch.setitem(sys.modules, "core.llm.workspace_keys",
                        types.SimpleNamespace(get_platform_workspace_key=lambda *_a, **_k: None))
    monkeypatch.setattr(em, "get_credential_field", lambda *_a, **_k: STORED_KEY)


def _settings(monkeypatch, rows: dict) -> None:
    monkeypatch.setattr(llm_manager, "get_system_setting",
                        lambda category, key, default=None: rows.get(key) if category == "embeddings"
                        and rows.get(key) else default)


def _library(monkeypatch, *, present: bool) -> None:
    monkeypatch.setattr(huggingface_embedding, "SentenceTransformer", type("Model", (), {}) if present else None)


def _captured(monkeypatch) -> list:
    """The config each provider is created from, instead of creating it."""
    captured = []
    monkeypatch.setattr(em.EmbeddingManager, "_create_provider",
                        lambda self, cfg: captured.append(cfg) or SimpleNamespace(config=cfg))
    return captured


# ── own_server is offered ───────────────────────────────────────────────────


class _Query:
    def filter(self, *_clauses):
        return self

    def first(self):
        return None

    def all(self):
        return []

    def delete(self, *_a, **_k):
        return 0

    def update(self, *_a, **_k):
        return 0


class _Session:
    """A fresh install: no stored row, so the seed adds each one."""

    def __init__(self):
        self.added = []

    def query(self, _model):
        return _Query()

    def add(self, obj):
        self.added.append(obj)

    def commit(self):
        pass

    def rollback(self):
        pass


def _seeded_provider_row():
    from core.seeds.seed_system_settings import seed_system_settings

    db = _Session()
    seed_system_settings(db)
    (row,) = [s for s in db.added if (s.category, s.key) == ("embeddings", "provider")]
    return row


def test_the_seed_lists_own_server_among_the_embedding_providers():
    row = _seeded_provider_row()

    assert OWN in row.validation_rules["options"] and "bedrock" in row.validation_rules["options"]
    assert row.value == row.default_value == "openrouter", "the default is unchanged"


def _response(rules, category="embeddings", key="provider") -> SystemSettingResponse:
    now = datetime(2026, 12, 1)
    row = SimpleNamespace(id=1, category=category, key=key, value="openrouter", value_type="string",
                          description="", is_sensitive=False, is_required=True, default_value="openrouter",
                          validation_rules=rules, created_at=now, updated_at=now, created_by="system")
    return SystemSettingResponse.model_validate(row, from_attributes=True)


def test_where_the_library_is_missing_the_screen_is_not_offered_the_in_process_embedder(monkeypatch):
    _library(monkeypatch, present=False)
    stored = {"options": list(OPTIONS)}

    offered = _response(stored).validation_rules["options"]

    assert LOCAL not in offered and OWN in offered
    assert offered == [option for option in OPTIONS if option != LOCAL]
    assert stored == {"options": OPTIONS}, "the stored rules are never changed"


def test_where_the_library_is_present_it_is_offered(monkeypatch):
    _library(monkeypatch, present=True)

    assert _response({"options": list(OPTIONS)}).validation_rules["options"] == OPTIONS


def test_the_seeded_row_as_the_screen_gets_it_offers_own_server_and_not_the_missing_embedder(monkeypatch):
    _library(monkeypatch, present=False)
    row = _seeded_provider_row()

    offered = _response(row.validation_rules).validation_rules["options"]

    assert OWN in offered and LOCAL not in offered


@pytest.mark.parametrize("category,key,rules", [
    ("orchestrator_llm", "provider", {"options": [LOCAL, "openrouter"]}),
    ("embeddings", "dimensions", {"min": 128, "max": 4096}),
    ("embeddings", "provider", None),
])
def test_every_other_setting_is_handed_out_as_stored(monkeypatch, category, key, rules):
    _library(monkeypatch, present=False)

    assert _response(rules, category=category, key=key).validation_rules == rules


# ── huggingface_local chosen where it cannot load ──────────────────────────


def test_choosing_the_missing_embedder_gives_a_plain_error_naming_own_server(monkeypatch):
    _library(monkeypatch, present=False)
    _settings(monkeypatch, {"provider": LOCAL, "model": "BAAI/bge-m3"})
    captured = _captured(monkeypatch)
    manager = em.EmbeddingManager()

    manager._ensure_provider()

    assert captured == [] and manager.provider.is_degraded
    with pytest.raises(EmbeddingUnavailableError) as refused:
        asyncio.run(manager.generate_embedding("a chunk"))
    message = str(refused.value)
    assert "sentence-transformers" in message and "not installed" in message and OWN in message
    assert "ImportError" not in message


def test_where_the_library_is_present_the_in_process_embedder_is_built_as_before(monkeypatch):
    _library(monkeypatch, present=True)
    _settings(monkeypatch, {"provider": LOCAL, "model": "BAAI/bge-m3"})
    captured = _captured(monkeypatch)

    em.EmbeddingManager()._ensure_provider()

    assert captured == [EmbeddingConfig(provider=EmbeddingProvider.HUGGINGFACE_LOCAL, model="BAAI/bge-m3",
                                        dimension=2048, api_key=None, base_url=None, cache_dir="./model_cache")]


# ── the other providers build exactly as before ────────────────────────────


@pytest.mark.parametrize("provider,model,enum", [
    ("openai", "text-embedding-3-large", EmbeddingProvider.OPENAI),
    ("openrouter", "qwen/qwen3-embedding-8b", EmbeddingProvider.OPENROUTER),
])
def test_openai_and_openrouter_build_exactly_as_before(monkeypatch, provider, model, enum):
    _settings(monkeypatch, {"provider": provider, "model": model})
    captured = _captured(monkeypatch)

    em.EmbeddingManager()._ensure_provider()

    assert captured == [EmbeddingConfig(provider=enum, model=model, dimension=2048, api_key=STORED_KEY,
                                        base_url=None, cache_dir="./model_cache")]


def test_bedrock_builds_exactly_as_before(monkeypatch):
    monkeypatch.setattr(config, "EMBEDDING_PROVIDER", "bedrock")
    monkeypatch.setattr(config, "VECTOR_STORE_DIMENSIONS", 1024)
    _settings(monkeypatch, {"provider": "openrouter", "model": "qwen/qwen3-embedding-8b", "dimensions": "2048"})
    captured = _captured(monkeypatch)

    em.EmbeddingManager()._ensure_provider()

    assert captured == [EmbeddingConfig(provider=EmbeddingProvider.BEDROCK, model=DEFAULT_BEDROCK_EMBEDDING_MODEL,
                                        dimension=1024, api_key=None, base_url=None, cache_dir="./model_cache")]


def test_each_provider_keeps_its_client():
    classes = em._provider_classes()

    assert classes[EmbeddingProvider.OPENAI] is OpenAIEmbeddingProvider
    assert classes[EmbeddingProvider.AZURE] is AzureEmbeddingProvider
    assert classes[EmbeddingProvider.OPENROUTER] is OpenRouterEmbeddingProvider
    assert classes[EmbeddingProvider.BEDROCK] is BedrockEmbeddingProvider
    assert classes[EmbeddingProvider.OWN_SERVER] is OpenAIEmbeddingProvider


def test_an_openai_client_is_built_as_before(monkeypatch):
    """No address of its own (the SDK's), the key it was given, the model's size from its name."""
    built = []
    monkeypatch.setattr("core.llm.clients.openai_embedding.AsyncOpenAI", lambda **kwargs: built.append(kwargs))

    provider = OpenAIEmbeddingProvider(EmbeddingConfig(provider=EmbeddingProvider.OPENAI,
                                                       model="text-embedding-3-large", dimension=2048,
                                                       api_key=STORED_KEY))

    (kwargs,) = built
    assert "base_url" not in kwargs and kwargs["api_key"] == STORED_KEY
    assert provider.get_dimension() == 3072
