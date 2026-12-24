"""F232 (night 6): Auto described a product it isn't.

On the local edition it sent the owner to "Settings > Billing & Plans" (#88), put a
card on "ATLAS", a helper the workspace never had (#89), said Automatos was cloud
based with logins and a Team Management page (#92), and explained a setup step it
had made up with computer vision (#99). Its prompt now says which edition it runs
in, what Settings holds (its sections, held to the web app's section list) and who the
helpers are, and that anything else about the
product is something it doesn't know. The ATOM path, which skips the sections,
says the same.
"""
from __future__ import annotations

import asyncio
import re
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

ORCH = Path(__file__).resolve().parents[1]
SECTION_LIST = ORCH.parent / "frontend" / "lib" / "settings" / "sections.ts"


@pytest.fixture
def edition(monkeypatch):
    from config import config

    def _set(local):
        monkeypatch.setattr(config, "AUTH_EDITION", "local" if local else "saas")
    return _set


@pytest.fixture
def shop(db_session, seed_workspace):
    """A café with two helpers, Auto, a legacy clone, and a stranger next door."""
    ws, other = seed_workspace(), seed_workspace()
    for name, workspace, kind, system in (("Analyst", ws, "custom", False), ("Content Creator", ws, "custom", False),
                                          ("Auto", ws, "custom", True), ("Clone", ws, "ephemeral", False),
                                          ("ATLAS", other, "custom", False)):
        db_session.execute(text(
            "INSERT INTO agents (name, agent_type, workspace_id, status, configuration, owner_type, is_system_agent) "
            "VALUES (:n, :k, CAST(:w AS uuid), 'active', CAST('{}' AS json), 'workspace', :s)"),
            {"n": name, "k": kind, "w": workspace, "s": system})
    db_session.flush()
    return NS(db=db_session, ws=ws)


def test_the_local_edition_says_it_has_no_logins_plans_or_billing(edition):
    from modules.context.sections.product_facts import edition_facts

    edition(True)
    facts = edition_facts()
    assert "local edition" in facts and "no sign-in, accounts, teams, plans or billing" in facts   # #92
    assert "nothing runs in a cloud" in facts and "no logins to give anyone" in facts
    # PRD-293 §4.1: its one person is the operator, so the Platform group follows the owner's; of the Developer
    # group only API keys (D37).
    assert ("Settings has these sections: Profile, Notifications, Phones & devices, Appearance, Auto, Models, "
            "Modules, Appearance, Limits, Move workspace, Channels, Credentials, Voice, Socials, API keys, "
            "Prompts, Logging, Blocked actions, Icons, Session mode, ") in facts
    assert "About. There is no Billing, Plans or Team Management section." in facts                # #88
    assert "Webhooks" not in facts and "Widget" not in facts


def test_the_hosted_edition_says_people_sign_in_and_the_plan_sets_the_helpers(edition):
    from modules.context.sections.product_facts import edition_facts

    edition(False)
    facts = edition_facts()
    assert "hosted edition" in facts and "signs in with their own account" in facts
    # PRD-265 W2: hosted Settings has Billing, so Auto sends the owner there, not nowhere. The model keys are
    # on Models (PRD-287: once "Model keys"); the Platform group is Automatos staff's, never an owner's.
    assert ("Settings has these sections: Profile, Notifications, Phones & devices, Appearance, Auto, Models, "
            "Modules, Appearance, Limits, Move workspace, Billing, Channels, Credentials, Voice, Socials, "
            "API keys, Webhooks, Widget.") in facts
    assert "There is no Billing" not in facts and "Model keys" not in facts and "Prompts" not in facts
    assert ("There is no Plans or Team Management section: the plan, the credits and payments are on the "
            "Billing section.") in facts


def test_auto_is_told_which_appearance_is_whose(edition):
    """PRD-315 8.3: You and Workspace each have a section called Appearance."""
    from modules.context.sections.product_facts import APPEARANCE_SENTENCE, edition_facts

    for local in (True, False):
        edition(local)
        assert edition_facts().endswith(APPEARANCE_SENTENCE)
    assert "under You, a person's own theme and look" in APPEARANCE_SENTENCE
    assert "under Workspace, the installed themes" in APPEARANCE_SENTENCE


def _section_list() -> list:
    """``(id, group, label, edition)`` of every section the web app's list holds, in its order."""
    page = SECTION_LIST.read_text(encoding="utf-8")
    entries = re.findall(r"\{ id: '([a-z-]+)', group: '([a-z]+)', label: '([^']+)'.*?edition: '([a-z-]+)'", page, re.S)
    assert len(entries) == len(set(entry[0] for entry in entries)) >= 24
    return entries


def _labels(entries: list, group: str, edition: str = "all") -> tuple:
    return tuple(label for _id, in_group, label, gate in entries if in_group == group and gate == edition)


def test_the_settings_sections_are_the_lists_own():
    """PRD-293 §4.1: each name Auto is given, its group and its edition gate, as the section list has them."""
    from modules.context.sections import product_facts as facts

    entries = _section_list()
    assert _labels(entries, "you") == facts.YOU_SECTIONS
    assert _labels(entries, "workspace") == facts.WORKSPACE_SECTIONS
    assert _labels(entries, "workspace", "billing") == (facts.BILLING_SECTION,)
    assert _labels(entries, "connections") == facts.CONNECTIONS_SECTIONS
    assert _labels(entries, "developer") == (facts.API_KEYS_SECTION,)
    assert _labels(entries, "developer", "developer") == facts.DEVELOPER_SECTIONS
    assert _labels(entries, "platform", "session-mode") == (facts.SESSION_MODE_SECTION,)
    assert _labels(entries, "platform", "cloud-sync") == (facts.CLOUD_SYNC_SECTION,)
    # In list order: the always-there Platform sections, Session mode and Cloud sync where they apply, About.
    platform = tuple(label for _id, group, label, _gate in entries if group == "platform")
    assert facts.operator_sections(True, True) == platform
    every = {label for _id, _group, label, _gate in entries}
    assert set(facts.owner_sections(True, True)) | set(platform) == every
    assert not [label for label in every if re.search(r"plan|team", label, re.I)]


def test_the_helpers_are_the_agents_page_and_nobody_else(shop):
    from modules.context.sections.product_facts import helper_names, helpers_sentence

    names = helper_names(shop.db, shop.ws)
    assert names == ["Analyst", "Content Creator"]          # not Auto, the clone, or next door's ATLAS
    sentence = helpers_sentence(names)
    assert "The helpers in this workspace (its Agents page): Analyst, Content Creator." in sentence
    assert "There is no other helper" in sentence and "or to you, never to a name that isn't listed here" in sentence  # #89


def test_past_forty_helpers_the_rest_are_counted():
    from modules.context.sections.product_facts import helpers_sentence

    sentence = helpers_sentence([f"Helper {n}" for n in range(45)])
    assert "Helper 39, +5 more (platform_list_agents lists them all)." in sentence and "Helper 40" not in sentence
    assert sentence.endswith("never to a name that platform_list_agents doesn't list.")
    assert helpers_sentence([]) == "This workspace has no helpers yet: its Agents page is empty."


def test_autos_chat_prompt_carries_the_facts(shop, edition):
    from modules.context.sections.product_facts import UNSURE, ProductFactsSection

    edition(True)
    rendered = asyncio.run(ProductFactsSection().render(NS(db_session=shop.db, workspace_id=shop.ws)))
    assert rendered.startswith("## Automatos itself\nThis is the local edition of Automatos.")
    assert UNSURE in rendered and "say you don't know and offer to check" in rendered       # #99
    assert rendered.endswith("never to a name that isn't listed here.")


def test_a_widget_turn_gets_none_of_it(shop):
    from core.security.surface import WIDGET, turn_surface
    from modules.context.sections.product_facts import ProductFactsSection, product_facts

    with turn_surface(WIDGET, ("documents:read",)):
        assert product_facts(shop.db, shop.ws) == ""
        assert asyncio.run(ProductFactsSection().render(NS(db_session=shop.db, workspace_id=shop.ws))) == ""


def test_the_section_is_on_autos_prompt_in_the_cached_prefix():
    from modules.context.modes import MODE_CONFIGS, ContextMode
    from modules.context.sections import SECTION_REGISTRY
    from modules.context.sections.product_facts import ProductFactsSection
    from modules.context.service import VOLATILE_SECTIONS

    sections = MODE_CONFIGS[ContextMode.CHATBOT].sections
    assert sections.index("product_facts") == sections.index("identity") + 1
    assert SECTION_REGISTRY["product_facts"] is ProductFactsSection
    assert "product_facts" not in VOLATILE_SECTIONS        # the edition never changes, the helpers rarely


def test_the_atom_prompt_carries_the_same_facts():
    from consumers.chatbot.atom_prompt import atom_system_prompt

    memory = "\n\n## What you remember about this user:\n- likes oat milk\n"
    prompt = atom_system_prompt(NS(name="Auto", description=" Runs the café ", persona=None),
                                identity=" You're talking to Sam.", memory_block=memory,
                                facts="## Automatos itself\nThis is the local edition of Automatos.")
    assert prompt.startswith("You are Auto, an AI assistant on the Automatos platform.\n\nGood ")
    assert ". You're talking to Sam. Read the conversation" in prompt
    assert prompt.index("## Agent Description\nRuns the café") < prompt.index("## Automatos itself")
    assert prompt.index("## Automatos itself") < prompt.index("## What you remember about this user")
    from modules.context.ai_identity_rule import ai_identity_rule

    bare = atom_system_prompt(NS(name="Auto", description="", persona=None), identity="", memory_block="", facts="")
    # a widget turn: no facts; only the platform AI rule (PRD-264 EUAI-11a) follows the prompt's own text,
    # naming no one: this path doesn't know the workspace's public name (FR-15)
    assert bare.endswith("You adapt. That's what makes you good at this.\n\n" + ai_identity_rule(None))
    assert "acting for" not in bare

    source = (ORCH / "consumers" / "chatbot" / "service.py").read_text(encoding="utf-8")
    assert re.search(
        r"return\s*\"\"\s*if\s+self\.widget_mode\s+else\s+await\s+product_facts_off_loop\(\s*self\.db,\s*self\.workspace_id,",
        source,
    )
    atom_path = source[source.index("def _prepare_atom_path"):source.index("def _prepare_full_path")]
    assert "_facts, memory_block, (tools, _today) = await together(_product_facts," in atom_path
    assert re.search(r"atom_system_prompt,.*facts=_facts,", atom_path, re.S)


def test_autos_doctrine_says_it_never_describes_what_it_hasnt_seen():
    from consumers.chatbot.personality import AutomatosPersonality

    guidance = AutomatosPersonality.get_tool_guidance_prompt(has_tools=True)
    assert "Describe a page, setting, plan, helper or feature of Automatos that isn't in my instructions" in guidance
    assert "I say I don't know and offer to check" in guidance


def test_autos_skill_never_offers_the_automatos_teams_agents_as_examples():
    """#89: the create-task example said "assigned_agent_name": "ATLAS", and the
    cookbook says to follow its patterns exactly. The seed is generated from
    automatos-skills v2.3.1, whose examples name placeholders."""
    skill = (ORCH / "core" / "seeds" / "platform-management-skill.md").read_text(encoding="utf-8")
    assert not re.findall(r"\b(ATLAS|SENTINEL|VECTOR|PULSE|WATCHTOWER|SCOUT|SHOPIFY_OPS)\b", skill)
    assert "\"assigned_agent_name\": \"<helper's name>\"" in skill
    assert "never pass a name you haven't seen in this workspace" in skill
