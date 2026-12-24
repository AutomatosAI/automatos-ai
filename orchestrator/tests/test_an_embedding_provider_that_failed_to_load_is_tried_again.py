"""One database fault while a worker loads its embedding provider does not last until a restart.

The shared manager kept whatever its first load gave: settings that could not be read, or a key
lookup that failed, left memory and knowledge search off in that worker. Such a load is tried again
after a wait, off the event loop; a provider that loaded, and an install with none set, are kept with
no more reads. Pure: the settings, the keys and the clock are given.
"""
from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest

import core.database.database as database
import core.llm.embedding_manager as em
from config import config
from core.llm.clients.base import DeterministicEmbeddingProvider, UnusableEmbeddingProvider

OPENROUTER_ROWS = {"provider": "openrouter", "model": "vendor/embedder"}


class _Session:
    """A database session whose settings table holds ``rows`` under ``embeddings``."""

    def __init__(self, rows):
        self._rows = [("embeddings", key, value) for key, value in rows.items()]

    def query(self, *_columns):
        return self

    filter = order_by = query

    def all(self):
        return self._rows

    def close(self):
        pass


class _Install:
    """What the manager reads: the stored settings, the key found, and the time."""

    def __init__(self, monkeypatch):
        self.rows, self.key, self.now = dict(OPENROUTER_ROWS), "example", 1000.0
        self.unreadable, self.faults = False, 0  # the database is away; how many more sessions fail
        self.sessions, self.threads = 0, set()  # sessions asked for, and by which threads
        monkeypatch.setattr(config, "ENTERPRISE_LLM_PROVIDER", "")
        monkeypatch.setattr(config, "EMBEDDING_PROVIDER", None)
        monkeypatch.setattr(config, "EMBEDDING_MODEL", None)
        monkeypatch.setattr(database, "SessionLocal", self._session)
        monkeypatch.setattr(em, "_api_key_for", lambda _provider: self.key)
        monkeypatch.setattr(em, "time", SimpleNamespace(monotonic=lambda: self.now))
        monkeypatch.setattr(em.EmbeddingManager, "_create_provider", lambda _self, cfg: _Loaded(cfg))

    def _session(self):
        self.sessions += 1
        self.threads.add(threading.get_ident())
        if self.unreadable or self.faults:
            self.faults = max(0, self.faults - 1)
            raise RuntimeError("the database is away")
        return _Session(self.rows)


class _Loaded:
    """The provider a load that read everything builds."""

    is_degraded = False

    def __init__(self, cfg):
        self.config = cfg

    async def generate_embedding(self, _text):
        return [1.0]


@pytest.fixture
def install(monkeypatch):
    return _Install(monkeypatch)


def test_unreadable_settings_are_read_again_after_the_wait(install):
    install.unreadable = True
    manager = em.EmbeddingManager()
    manager._ensure_provider()
    assert isinstance(manager.provider, DeterministicEmbeddingProvider)

    install.unreadable = False
    manager._ensure_provider()
    assert manager.provider.is_degraded and install.sessions == 1, "one try, and no other before the wait is over"

    install.now += em.UNREAD_SETTINGS_RETRY_SECONDS
    manager._ensure_provider()
    assert manager.provider.config.model == "vendor/embedder"


def test_unreadable_settings_never_fall_back_to_the_environments_model(install, monkeypatch):
    """Vectors of another model than the stored one would land in the same index."""
    monkeypatch.setattr(config, "EMBEDDING_PROVIDER", "openai")
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "text-embedding-3-small")
    install.unreadable = True
    manager = em.EmbeddingManager()

    manager._ensure_provider()

    assert isinstance(manager.provider, DeterministicEmbeddingProvider)


def test_one_failed_read_is_not_mixed_with_the_reads_after_it(install, monkeypatch):
    """The provider's read failed and the database came back at once: the environment's provider with
    the stored model is neither what was stored nor what the environment chose."""
    monkeypatch.setattr(config, "EMBEDDING_PROVIDER", "openai")
    install.faults = 1
    manager = em.EmbeddingManager()
    manager._ensure_provider()
    assert isinstance(manager.provider, DeterministicEmbeddingProvider) and install.sessions == 1

    install.now += em.UNREAD_SETTINGS_RETRY_SECONDS
    manager._ensure_provider()

    chosen = manager.provider.config
    assert (chosen.provider.value, chosen.model) == ("openrouter", "vendor/embedder")


def test_a_load_is_made_off_the_event_loop(install):
    install.unreadable = True
    manager = em.EmbeddingManager()

    async def go():
        await manager.ready()
        install.unreadable = False
        install.now += em.UNREAD_SETTINGS_RETRY_SECONDS
        return await manager.generate_embedding("a text"), await manager.generate_embeddings_batch(["a text"])

    assert asyncio.run(go()) == ([1.0], [[1.0]])
    assert install.sessions == 2 and threading.get_ident() not in install.threads


def test_a_caller_that_arrives_during_a_later_load_is_not_held_up(install, monkeypatch):
    install.unreadable = True
    manager = em.EmbeddingManager()
    manager._ensure_provider()
    stand_in = manager.provider
    install.now += em.UNREAD_SETTINGS_RETRY_SECONDS
    seen = []

    def load():
        manager._ensure_provider()  # another caller, while this load runs
        seen.append(manager.provider)

    monkeypatch.setattr(manager, "_load_provider", load)
    manager._ensure_provider()

    assert seen == [stand_in]


def test_a_stored_size_that_was_not_read_is_read_again(install, monkeypatch):
    """Azure is chosen by the environment, the size its vectors are cut to by the settings."""
    monkeypatch.setattr(config, "EMBEDDING_PROVIDER", "azure")
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "deployment")
    install.rows, install.faults = {"dimensions": "512"}, 1
    manager = em.EmbeddingManager()
    manager._ensure_provider()

    install.now += em.UNREAD_SETTINGS_RETRY_SECONDS
    manager._ensure_provider()

    assert (manager.provider.config.model, manager.provider.config.dimension) == ("deployment", 512)


def test_a_provider_the_environment_names_loads_without_the_stored_settings(install, monkeypatch):
    monkeypatch.setattr(config, "EMBEDDING_PROVIDER", "azure")
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "deployment")
    install.unreadable = True
    manager = em.EmbeddingManager()

    manager._ensure_provider()

    assert manager.provider.config.model == "deployment"


def test_a_key_that_was_not_found_is_looked_for_again_after_the_wait(install):
    install.key = None
    manager = em.EmbeddingManager()
    manager._ensure_provider()
    assert isinstance(manager.provider, UnusableEmbeddingProvider)

    install.key = "example"
    install.now += em.NO_KEY_RETRY_SECONDS
    manager._ensure_provider()
    assert manager.provider.config.api_key == "example"


@pytest.mark.parametrize("rows", [OPENROUTER_ROWS, {"provider": "disabled"}, {}])
def test_a_load_that_read_everything_is_kept(install, rows):
    install.rows = dict(rows)
    manager = em.EmbeddingManager()
    manager._ensure_provider()
    kept = manager.provider

    install.now += 10 * em.NO_KEY_RETRY_SECONDS
    manager._ensure_provider()

    assert manager.provider is kept and install.sessions == 1
