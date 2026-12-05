"""PRD-287 US-503 (core): Auto's skill seed, persona and product facts describe models as they are now.

- The seed's tools are the registry's: no ``platform_install_model`` or ``platform_list_workspace_models``,
  and ``platform_show_key_card`` is listed.
- No text tells Auto to install or add a model, or sends anyone to the Marketplace's LLMs tab; it describes
  keys, who pays, Settings → Models and the key card, the owner's limit, a first key moving Auto, and agents
  that cannot run with their fix. The doctrine anchors and the contract opener are still there.
- The persona's default no longer offers help "choosing models" or installing models, and a row still
  holding the default as it shipped (doctrine-free, or with either doctrine block) is lifted to the new one.
- The Settings section Auto names is "Models".

Pure and LLM-free: the seed is read as text, the persona backfill runs over plain rows.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from core.seeds import seed_auto_agent as seed
from tests.test_prd226_doctrine import DOCTRINE_ANCHORS

SEED = Path(__file__).resolve().parents[1] / "core" / "seeds" / "platform-management-skill.md"
CONTRACT_OPENER = "A dispatch contract has four parts, written so the owner needs nothing else to do the work:"
GONE_TOOLS = ("platform_install_model", "platform_list_workspace_models")
# sha256 of the friendly default as it shipped before PRD-287 (stripped): the lift keys must be the exact
# text rows hold, not a reconstruction that only looks right.
SHIPPED_DEFAULT_SHA256 = "409a28c75fe104230e93cfbb406efbab25d5ba203d7fc891787c54788f354193"
NEVER_SAID = (
    "Which LLM models to install", "Install an LLM model", "Installs the agent's LLM model",
    "LLMs (models)", "**LLMs**", "playbooks, LLMs and", "plugins, models, themes",
)
SAID = (
    "Settings → Models", "platform_show_key_card", "**Who pays**", "**Your key**", "**Paid with credits**",
    "There is no step that adds a model to a workspace", "the Marketplace has no LLMs tab",
    "Limit this workspace to chosen models", "**A first key moves Auto.**", "**Agents that cannot run.**",
    "model_cannot_run", "Never ask for a key", "Only an owner or admin can add a key",
    "what_a_key_would_add",
)


def _skill() -> str:
    return SEED.read_text(encoding="utf-8")


def _frontmatter_tools(text: str) -> list[str]:
    frontmatter = text.split("---", 2)[1]
    return re.findall(r"^\s*- name: (\S+)", frontmatter, re.M)


def test_the_seeds_tools_drop_the_install_actions_and_name_the_key_card():
    tools = _frontmatter_tools(_skill())
    assert not set(GONE_TOOLS) & set(tools)
    assert "platform_show_key_card" in tools and "platform_list_llms" in tools


def test_no_text_installs_a_model_and_the_new_rules_are_described():
    text = _skill()
    for gone in (*GONE_TOOLS, *NEVER_SAID):
        assert gone not in text, gone
    for said in SAID:
        assert said in text, said


def test_the_doctrine_checks_still_hold_and_the_version_moved():
    text = _skill()
    assert not [anchor for anchor in DOCTRINE_ANCHORS if anchor not in text]
    assert CONTRACT_OPENER in text
    assert 'version: "2.3.11"' in text and "(v2.3.11)" in text


def test_the_persona_default_no_longer_installs_models():
    assert "choosing models" not in seed._FRIENDLY_FALLBACK
    assert "plugins, and models" not in seed._FRIENDLY_FALLBACK
    assert "adding model keys" in seed._FRIENDLY_FALLBACK


def test_the_default_as_it_shipped_is_rebuilt_exactly():
    shipped = seed._PRD287_PREVIOUS_FRIENDLY_FALLBACK
    assert hashlib.sha256(shipped.strip().encode("utf-8")).hexdigest() == SHIPPED_DEFAULT_SHA256
    assert "choosing models" in shipped and shipped != seed._FRIENDLY_FALLBACK


def _row(persona: str) -> SimpleNamespace:
    return SimpleNamespace(custom_persona_prompt=persona, use_custom_persona=True, configuration={},
                           workspace_id="ws-prd287", slug="auto-x")


@pytest.mark.parametrize("held", ["doctrine-free", "current block", "previous block"])
def test_a_row_on_the_shipped_default_is_lifted_to_the_new_one(held):
    shipped = seed._PRD287_PREVIOUS_FRIENDLY_FALLBACK
    persona = {
        "doctrine-free": shipped,
        "current block": seed.compose_persona_with_doctrine(shipped),
        "previous block": seed.compose_persona_with_doctrine(shipped, seed._PREVIOUS_MANAGER_DOCTRINE_BLOCK),
    }[held]
    row = _row(persona)

    assert seed._backfill_auto_persona(row) == "updated"
    assert row.custom_persona_prompt == seed._default_persona()
    assert seed._backfill_auto_persona(row) == "current"


def test_the_settings_section_auto_names_is_models():
    from modules.context.sections.product_facts import WORKSPACE_SECTIONS

    assert "Models" in WORKSPACE_SECTIONS and "Model keys" not in WORKSPACE_SECTIONS
