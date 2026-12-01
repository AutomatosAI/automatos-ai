"""PRD-285 Wave 2: no default changes. Every caller keeps the provider and model it used before.

With nothing set (no system settings row, no environment override, no install lock, no key), each
caller of "where model calls go" is read through its own resolver and compared with what ``main``
did before this wave. The expected values were read from ``main`` (``orchestrator/config.py``,
``core/llm/defaults.py``, ``core/llm/decisions/``, ``modules/tools/discovery/handlers_blog.py``,
``core/llm/embedding_manager.py``, ``core/llm/rerank_manager.py``) and are written here as they
were, not imported, so a change to any default fails this test:

- the orchestrator and system tiers: no provider set is "not set" (they name no default; a fresh
  install's seed writes one);
- memory distilling: ``MEMORY_DISTILL_MODEL`` falls back to ``DEFAULT_LLM_MODEL``
  (``claude-haiku-5-5``), no provider of its own, so it follows the System LLM (not set here);
- the decision engine: ``openrouter`` on its pinned ``typesafe/jev-1.13``, every mode off;
- the spoken model: ``anthropic``, ``claude-haiku-5-5``;
- the blog cover image: ``openrouter`` (named in code before), ``google/gemini-3-pro-image-preview``;
- embeddings: not set; rerank: ``cohere`` on ``rerank-v3.5``, off without a key.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from config import config
from core.llm import call_map
from core.llm.caller_routes import cover_image_route, distill_route
from core.llm.decisions.engine import DecisionEngine, route_kind, route_model, ROUTE_CLIENT
from tests.helpers_prd285_w2_call_map import an_install

# The spoken defaults as config.py writes them. SPOKEN_MODE_PROVIDER and SPOKEN_MODE_MODEL are fixed
# from the environment when config is imported, so the fixture pins them to these values (the test
# must not depend on the CI environment); the source lines below are checked instead.
SPOKEN_PROVIDER_DEFAULT = "anthropic"
SPOKEN_MODEL_DEFAULT = "claude-haiku-5-5"
CONFIG_SOURCE = Path(__file__).resolve().parents[1] / "config.py"


@pytest.fixture
def nothing_set(monkeypatch):
    an_install(monkeypatch, {})
    monkeypatch.setattr(config, "SPOKEN_MODE_PROVIDER", SPOKEN_PROVIDER_DEFAULT)
    monkeypatch.setattr(config, "SPOKEN_MODE_MODEL", SPOKEN_MODEL_DEFAULT)

# (provider, model, state) on main before PRD-285 Wave 2, with nothing set.
ON_MAIN = {
    "orchestrator": (None, None, "not_set"),
    "system": (None, None, "not_set"),
    "memory_distilling": (None, "claude-haiku-5-5", "not_set"),
    "decision_engine": ("openrouter", "typesafe/jev-1.13", "off"),
    "spoken_model": ("anthropic", "claude-haiku-5-5", "on"),
    "blog_cover_image": ("openrouter", "google/gemini-3-pro-image-preview", "on"),
    "embeddings": (None, None, "not_set"),
    "rerank": ("cohere", "rerank-v3.5", "off"),
}


def test_config_writes_the_spoken_defaults_as_before():
    source = CONFIG_SOURCE.read_text()
    assert f'os.getenv("SPOKEN_MODE_PROVIDER", "{SPOKEN_PROVIDER_DEFAULT}")' in source
    assert f'os.getenv("SPOKEN_MODE_MODEL", "{SPOKEN_MODEL_DEFAULT}")' in source


def test_with_nothing_set_every_caller_is_where_it_was(nothing_set):
    answer = call_map.where_calls_go()

    got = {entry["key"]: (entry["provider"], entry["model"], entry["state"]) for entry in answer["callers"]}
    assert got == ON_MAIN
    assert not any(entry["on_own_server"] for entry in answer["callers"])
    assert answer["own_server"] == {"configured": False, "host": None}


def test_with_nothing_set_each_callers_own_resolver_gives_mains_values(nothing_set):
    assert config.MEMORY_DISTILL_PROVIDER == ""
    assert distill_route() == (None, "claude-haiku-5-5")          # no provider: fitted from the name, as before
    assert config.BLOG_COVER_PROVIDER == "openrouter"
    assert cover_image_route() == ("openrouter", "google/gemini-3-pro-image-preview")
    assert (config.SPOKEN_MODE_PROVIDER, config.SPOKEN_MODE_MODEL) == ("anthropic", "claude-haiku-5-5")
    dials = DecisionEngine(settings_reader=lambda c, k, d: None).dials()
    assert (dials.provider, route_kind(dials), route_model(dials), dials.any_on) == (
        "openrouter", ROUTE_CLIENT, "typesafe/jev-1.13", False)
