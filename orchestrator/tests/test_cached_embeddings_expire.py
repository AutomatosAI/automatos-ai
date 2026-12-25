"""An embedding written to Redis carries an end (``EMBEDDING_CACHE_TTL_SECONDS``).

Each was kept for good, one key for every chunk and every chat message, until Redis was full. Pure:
Redis is a dict that notes the ``ex`` of each write.
"""
from __future__ import annotations

import json
import pathlib

import pytest

from config import config
from core.cache.service import CacheService

SURFACE = pathlib.Path(__file__).resolve().parents[1] / "reports" / "config-surface.json"


class _Redis:
    """Stands in for ``redis.Redis`` and its pipeline."""

    def __init__(self) -> None:
        self.kept, self.ends = {}, {}

    def set(self, key, value, ex=None):
        self.kept[key], self.ends[key] = value, ex

    def get(self, key):
        return self.kept.get(key)

    def mget(self, keys):
        return [self.kept.get(key) for key in keys]

    def pipeline(self):
        return self

    def execute(self):
        return []


@pytest.fixture
def redis(monkeypatch):
    monkeypatch.setattr(config, "EMBEDDING_CACHE_TTL_SECONDS", 120)
    return _Redis()


def test_one_embedding_is_kept_for_the_configured_time(redis):
    cache = CacheService(redis)

    cache.set_embedding("a text", [0.1, 0.2], model="m")

    assert cache.get_embedding("a text", model="m") == [0.1, 0.2]
    assert list(redis.ends.values()) == [120]


def test_every_embedding_of_a_batch_is_kept_for_the_configured_time(redis):
    cache = CacheService(redis)

    cache.set_embeddings_batch({"a": [0.1], "b": [0.2]}, model="m")

    assert cache.get_embeddings_batch(["a", "b"], model="m") == {"a": [0.1], "b": [0.2]}
    assert list(redis.ends.values()) == [120, 120]


def test_the_settings_are_named_in_the_config_surface():
    names = json.loads(SURFACE.read_text())["settings"]

    assert {"EMBEDDING_CACHE_TTL_SECONDS", "EMBEDDING_BATCH_SIZE"} <= set(names)
    assert type(config).EMBEDDING_CACHE_TTL_SECONDS > 0 and type(config).EMBEDDING_BATCH_SIZE > 0
