"""PRD-290 Wave 1 (US-102) — what a module may bring, checked when its package is added.

* A ``marketplace-item`` data part's file is a SKILL.md when its path's last segment is exactly ``SKILL.md``;
  every other file is a JSON bundle document.
* A bundle document passes the Marketplace's check and is an agent or a Playbook; a plugin document is refused
  with a sentence saying a module's skill travels as a SKILL.md; a document the check refuses is refused.
* A SKILL.md has frontmatter naming the skill; its ``agents`` are the module's own agent documents (by externalId)
  or ``auto``; a critical finding of the skill scanner refuses it.
* A Playbook's agents are the module's own agent documents.
* Each refusal names the file and refuses the whole package: nothing is stored.
* ENT-015's exact shapes are accepted: agent documents with model {modelId: null, provider: null}, no apps,
  plugins or skills, no persona and a custom prompt; a SKILL.md under ``parts/crew/<name>/`` with name,
  description, version, category, tags and agents (an externalId and ``auto``).
"""
from __future__ import annotations

import json

import pytest

from config import config
from core.models.module_host import ModulePackage
from services.module_host import brings, entitlement
from services.module_host.brings import check_brought, is_skill_file, previews
from services.module_host.entitlement import ProviderRegistry
from services.module_host.errors import ManifestRefused
from services.module_host.manifest import parse_manifest
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd290_w1_brings as b

# What each of the crew's agent documents carries, as the Modules screen shows it before switching on (F6).
CARRIES = {"apps": [], "plugins": [], "persona": None, "own_prompt": True}


def _checked(files):
    manifest = parse_manifest(b.item_manifest(h.module_id(), files))
    return check_brought(manifest, files)


def _refusal(files) -> str:
    with pytest.raises(ManifestRefused) as refused:
        _checked(files)
    assert refused.value.code == "item"
    return refused.value.message


# --------------------------------------------------------------------------- what is read as what


@pytest.mark.parametrize("path, skill", [
    ("parts/crew/watchkeeper/SKILL.md", True), ("SKILL.md", True), ("parts/SKILL.md.json", False),
    ("parts/crew/skill.md", False), ("parts/crew/MY-SKILL.md", False), ("parts/crew/watchkeeper.json", False),
])
def test_a_file_is_a_skill_only_when_its_last_segment_is_skill_md(path, skill):
    assert is_skill_file(path) is skill


def test_ent015_shapes_are_read_with_their_kinds_names_and_keys_in_order():
    crew = b.crew()
    read = _checked(crew.files)

    assert previews(read) == [
        {"kind": "agent", "name": "Watchkeeper", "key": crew.ids.watch, **CARRIES},
        {"kind": "agent", "name": "Mate", "key": crew.ids.mate, **CARRIES},
        {"kind": "playbook", "name": "Morning watch", "key": crew.ids.playbook},
        {"kind": "skill", "name": "watch-handover", "key": "watch-handover", "given_to": ["Watchkeeper"],
         "gives_to_auto": True},
    ]
    skill = read[3].skill
    assert skill.agents == (crew.ids.watch, "auto")
    assert (skill.description, skill.version, skill.category, skill.tags) == (
        "How the watch is handed over.", "1.0.0", "operations", ("watch", "handover"))
    assert "agents" not in skill.metadata and skill.metadata["name"] == "watch-handover"
    agent = read[0].document["agent"]
    assert agent["model"] == {"modelId": None, "provider": None} and agent["persona"] is None
    assert (agent["apps"], agent["plugins"], agent["skills"], agent["prompt"]["custom"]) == ([], [], [], True)
    assert read[0].version.startswith("1.0.0+") and read[0].revision


# --------------------------------------------------------------------------- refusals


def test_an_agent_document_the_marketplace_check_refuses_is_refused_naming_the_file():
    bad = b.agent_doc("Watchkeeper")
    bad["agent"] = {**bad["agent"], "agentType": 7}
    message = _refusal({"parts/crew/watchkeeper.json": json.dumps(bad)})
    assert "parts/crew/watchkeeper.json" in message and "Marketplace's check" in message


def test_text_that_is_not_json_is_refused():
    message = _refusal({"parts/crew/notes.txt": "not json"})
    assert message == brings.NOT_JSON.format(path=brings.shown("parts/crew/notes.txt"))


def test_a_plugin_document_is_refused_with_the_skill_md_sentence():
    plugin = b._fixture("plugin")
    message = _refusal({"parts/kit/plugin.json": json.dumps(plugin)})
    assert message == brings.PLUGIN_REFUSED.format(path=brings.shown("parts/kit/plugin.json"))
    assert "SKILL.md" in message


def test_a_skill_md_with_a_critical_scanner_finding_is_refused_naming_the_file():
    crew = b.crew()
    files = {**crew.files, "parts/crew/watchkeeper/SKILL.md": b.skill_md("watch-handover", ["auto"],
                                                                        body=b.CRITICAL_LINE)}
    message = _refusal(files)
    assert "parts/crew/watchkeeper/SKILL.md" in message and "skill scanner blocks" in message


def test_a_skill_given_to_an_agent_that_is_not_the_module_s_is_refused():
    crew = b.crew()
    stranger = b.external_id()
    files = {**crew.files, "parts/crew/watchkeeper/SKILL.md": b.skill_md("watch-handover", [stranger])}
    message = _refusal(files)
    assert message == brings.UNKNOWN_SKILL_AGENT.format(path=brings.shown("parts/crew/watchkeeper/SKILL.md"),
                                                        value=brings.shown(stranger))


def test_a_skill_whose_agents_is_not_a_list_is_refused():
    text = b.skill_md("watch-handover", ["auto"]).replace("agents:\n  - auto", "agents: auto")
    message = _refusal({"parts/crew/watchkeeper/SKILL.md": text})
    assert message.startswith("The file") and "agents:" in message


def test_a_skill_with_no_frontmatter_or_no_name_is_refused():
    assert "no frontmatter" in _refusal({"parts/a/SKILL.md": "# just a heading\n"})
    nameless = b.skill_md("x", ["auto"]).replace("name: x\n", "")
    assert "names no skill" in _refusal({"parts/a/SKILL.md": nameless})


def test_a_playbook_on_an_agent_that_is_not_the_module_s_is_refused():
    files = {"parts/crew/morning-watch.json": b.as_text(b.playbook_doc("Morning watch", b.external_id()))}
    assert "not one of the module's own agent documents" in _refusal(files)


def test_two_agents_of_one_name_or_one_externalid_are_refused():
    ext = b.external_id()
    same_id = {"a.json": b.as_text(b.agent_doc("One", ext=ext)), "b.json": b.as_text(b.agent_doc("Two", ext=ext))}
    assert "externalId of another" in _refusal(same_id)
    same_name = {"a.json": b.as_text(b.agent_doc("One")), "b.json": b.as_text(b.agent_doc("one"))}
    assert "each has its own name" in _refusal(same_name)


# --------------------------------------------------------------------------- the whole package refused


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    monkeypatch.setattr(entitlement, "REGISTRY", ProviderRegistry())
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


def test_a_refused_file_refuses_the_whole_package_and_nothing_is_stored(db):
    ws = h.workspace(db)
    crew = b.crew()
    files = {**crew.files, "parts/crew/watchkeeper/SKILL.md": b.skill_md("watch-handover", ["auto"],
                                                                        body=b.CRITICAL_LINE)}
    with pytest.raises(ManifestRefused) as refused:
        b.add(db, ws, crew, files=files, manifest=b.item_manifest(crew.id, files))
    assert refused.value.code == "item"
    db.rollback()
    assert db.get(ModulePackage, crew.id) is None


def test_the_ent015_package_is_stored(db):
    ws = h.workspace(db)
    crew = b.crew()
    package = b.add(db, ws, crew)
    assert package.module_id == crew.id and package.all_files_stored


# --------------------------------------------------------------------------- what the screen discloses (F6)


def test_an_agent_shows_its_apps_plugins_persona_and_whether_it_has_its_own_prompt():
    from services.module_host.brings import agent_carries

    document = {"agent": {"apps": ["GITHUB", "SLACK"], "plugins": ["research-kit"], "persona": "analyst",
                          "prompt": {"custom": False, "text": ""}}}
    assert agent_carries(document) == {"apps": ["GITHUB", "SLACK"], "plugins": ["research-kit"],
                                       "persona": "analyst", "own_prompt": False}


def test_a_skill_names_the_agents_it_is_given_to_and_says_when_it_is_given_to_auto():
    from services.module_host.brings import skill_given

    crew = b.crew()
    skill = _checked(crew.files)[3].skill
    names = {crew.ids.watch: "Watchkeeper", crew.ids.mate: "Mate"}
    assert skill_given(skill, names) == {"given_to": ["Watchkeeper"], "gives_to_auto": True}
    only_mate = b.crew_files(crew.ids.watch, crew.ids.mate, crew.ids.playbook)
    only_mate["parts/crew/watchkeeper/SKILL.md"] = b.skill_md("watch-handover", [crew.ids.mate])
    read = previews(_checked(only_mate))
    assert read[3]["given_to"] == ["Mate"] and read[3]["gives_to_auto"] is False
