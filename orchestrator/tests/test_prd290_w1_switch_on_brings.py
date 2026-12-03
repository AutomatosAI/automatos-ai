"""PRD-290 Wave 1 (US-102, D2, D3) — switching a module on brings its agents, Playbooks and skills.

* Switching on adds, in the switch's transaction: the module's own source rows (``owner_type`` ``module``, no
  workspace, no Marketplace mapping), the workspace's copies through the shared installer, the skill (enabled and
  given to the agents it names, Auto included), and an audit row naming what was added. A second switch on (after
  switching off) adds nothing twice; ``bring_in`` again adds none.
* A Playbook's step runs on the workspace's copy of the module's agent.
* A source row is in no Marketplace list.
* The module's row lists what switching on will add, before it is on.
* The copy's model follows the install rule (``agent_install_model.installed_agent``): ENT-015's agent names no
  model, so the copy takes the workspace's default, here a single-provider install's (Auto on NVIDIA).
* Past the plan's agents the switch is refused with the plan's sentence and nothing changes; in the hosted
  edition, ``bring_in`` is refused by the real plan limit.

Real Postgres, in a transaction rolled back at the end.
"""
from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

import services.agent_install_model as aim
from api import marketplace as marketplace_api
from api import modules as modules_api
from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.core import Agent, Skill, WorkflowTemplate, agent_skills
from core.models.marketplace_cloud import MarketplaceCloudItem
from core.models.marketplace_plugins import WorkspaceEnabledSkill
from core.models.module_host import WorkspaceModule
from core.workspaces.audit import AuditLog
from services import agent_quota
from services.agent_quota import AgentLimitReached
from services.marketplace_bundles import module_items
from services.module_host import entitlement, switching
from services.module_host.bring_in import bring_in
from services.module_host.brings_store import stored_brought
from services.module_host.entitlement import ProviderRegistry
from services.module_host.packages import Actor, manifest_of
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd290_w1_brings as b

# What each of the crew's agent documents carries, as the Modules screen shows it before switching on (F6).
CARRIES = {"apps": [], "plugins": [], "persona": None, "own_prompt": True}

SINGLE_PROVIDER = {"provider": "nvidia", "model_id": "moonshotai/kimi-k3"}


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    monkeypatch.setattr(entitlement, "REGISTRY", ProviderRegistry())
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def ws(db):
    return h.workspace(db)


@pytest.fixture
def auto(db, ws):
    row = b.auto(db, ws)
    row.model_config = dict(SINGLE_PROVIDER)
    db.commit()
    return row


@pytest.fixture
def crew(db, ws):
    module = b.crew()
    module.package = b.add(db, ws, module)
    return module


def _on(db, ws, crew):
    return switching.switch_on(db, Actor(workspace_id=ws, user_id=None), crew.package, [])


def _off(db, ws, crew):
    return switching.switch_off(db, Actor(workspace_id=ws, user_id=None), crew.package)


def _audits(db, ws, mid, action):
    return (db.query(AuditLog).filter(AuditLog.workspace_id == ws, AuditLog.resource_id == mid,
                                      AuditLog.action == action).order_by(AuditLog.id).all())


def _counts(db, ws, mid):
    db.expire_all()
    skills = db.query(Skill).filter(Skill.workspace_id == ws, Skill.skill_source == "module").count()
    return (len(b.copies(db, ws, mid)), len(b.playbook_copies(db, ws, mid)), skills,
            len(module_items.source_agents(db, mid)), len(module_items.source_playbooks(db, mid)))


def _holders(db, skill_id):
    return {agent_id for (agent_id,) in db.query(agent_skills.c.agent_id).filter(agent_skills.c.skill_id == skill_id)}


# --------------------------------------------------------------------------- switching on adds, once


def test_switching_on_adds_the_agents_the_playbook_and_the_skill_and_says_so(db, ws, auto, crew):
    _on(db, ws, crew)

    copies = b.copies(db, ws, crew.id)
    assert {name: row.status for name, row in copies.items()} == {"Watchkeeper": "active", "Mate": "active"}
    (playbook,) = b.playbook_copies(db, ws, crew.id).values()
    assert playbook.steps[0]["agent_id"] == copies["Watchkeeper"].id
    skill = db.query(Skill).filter(Skill.workspace_id == ws, Skill.name == "watch-handover").one()
    assert (skill.skill_source, skill.skill_metadata["module"], skill.is_active) == ("module", crew.id, True)
    assert skill.prompt_template == crew.files["parts/crew/watchkeeper/SKILL.md"]
    enabled = db.query(WorkspaceEnabledSkill).filter(WorkspaceEnabledSkill.workspace_id == ws,
                                                     WorkspaceEnabledSkill.skill_id == skill.id).count()
    assert enabled == 1
    assert _holders(db, skill.id) == {copies["Watchkeeper"].id, auto.id}
    (audit,) = _audits(db, ws, crew.id, switching.SWITCHED_ON)
    assert audit.details["agents_added"] == ["Watchkeeper", "Mate"]
    assert audit.details["playbooks_added"] == ["Morning watch"]
    assert audit.details["skills_added"] == ["watch-handover"]


def test_switching_on_again_adds_nothing_twice(db, ws, auto, crew):
    _on(db, ws, crew)
    first = _counts(db, ws, crew.id)
    _off(db, ws, crew)
    _on(db, ws, crew)

    assert _counts(db, ws, crew.id) == first == (2, 1, 1, 2, 1)
    second = _audits(db, ws, crew.id, switching.SWITCHED_ON)[-1]
    assert (second.details["agents_added"], second.details["playbooks_added"], second.details["skills_added"]) == (
        [], [], [])
    assert second.details["agents_resumed"] == 2
    skill = db.query(Skill).filter(Skill.workspace_id == ws, Skill.name == "watch-handover").one()
    assert len(_holders(db, skill.id)) == 2


def test_bringing_in_again_while_on_adds_none(db, ws, auto, crew):
    _on(db, ws, crew)
    again = bring_in(db, ws, None, crew.id, stored_brought(db, crew.package, manifest_of(crew.package)))
    db.commit()
    assert (again.agents, again.playbooks, again.skills) == ((), (), ())
    assert _counts(db, ws, crew.id) == (2, 1, 1, 2, 1)


# --------------------------------------------------------------------------- the module's own rows


def test_source_rows_are_the_module_s_and_in_no_marketplace_list(db, ws, auto, crew):
    _on(db, ws, crew)

    sources = module_items.source_agents(db, crew.id)
    assert set(sources) == {crew.ids.watch, crew.ids.mate}
    for row in sources.values():
        assert (row.owner_type, row.owner_id, row.workspace_id, row.is_approved) == ("module", crew.id, None, False)
    (playbook,) = module_items.source_playbooks(db, crew.id).values()
    assert (playbook.owner_type, playbook.workspace_id, playbook.is_public) == ("module", None, False)
    assert db.query(MarketplaceCloudItem).filter(
        MarketplaceCloudItem.agent_id.in_([row.id for row in sources.values()])).count() == 0
    assert db.query(MarketplaceCloudItem).filter(MarketplaceCloudItem.recipe_id == playbook.id).count() == 0
    for name in ("Watchkeeper", "Mate"):
        assert marketplace_api._list_items_agents(db, True, None, name, None, False, 50, 0) == []
    assert marketplace_api._list_items_recipes(db, True, None, "Morning watch", None, False, 50, 0) == []


def test_the_module_row_lists_what_switching_on_adds_before_it_is_on(db, ws, crew):
    app = FastAPI()
    app.include_router(modules_api.router)
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_request_context_hybrid] = lambda: h.member(db, ws, "owner")[0]
    row = TestClient(app).get(f"/api/modules/{crew.id}").json()

    assert row["on"]["value"] is False
    assert row["brings"] == [
        {"kind": "agent", "name": "Watchkeeper", "key": crew.ids.watch, **CARRIES},
        {"kind": "agent", "name": "Mate", "key": crew.ids.mate, **CARRIES},
        {"kind": "playbook", "name": "Morning watch", "key": crew.ids.playbook},
        {"kind": "skill", "name": "watch-handover", "key": "watch-handover", "given_to": ["Watchkeeper"],
         "gives_to_auto": True},
    ]
    assert row["newer_defaults"] == []
    assert b.copies(db, ws, crew.id) == {}


# --------------------------------------------------------------------------- the model


def test_an_agent_naming_no_model_takes_the_install_rule_s_model_on_a_single_provider_install(
        db, ws, auto, crew, monkeypatch):
    seen = []
    real = aim.installed_agent

    def spy(db_, workspace_id, template, configuration):
        given = real(db_, workspace_id, template, configuration)
        seen.append((template.owner_type, given.outcome))
        return given

    monkeypatch.setattr(aim, "installed_agent", spy)
    _on(db, ws, crew)

    assert [owner for owner, _outcome in seen] == ["module", "module"]
    for _owner, outcome in seen:
        assert (outcome.code, outcome.reason) == (aim.CODE_WORKSPACE_DEFAULT, aim.REASON_NO_TEMPLATE_MODEL)
        assert (outcome.provider, outcome.model_id) == (SINGLE_PROVIDER["provider"], SINGLE_PROVIDER["model_id"])
    for copy in b.copies(db, ws, crew.id).values():
        row = db.get(Agent, copy.id)
        assert {key: row.model_config[key] for key in SINGLE_PROVIDER} == SINGLE_PROVIDER


# --------------------------------------------------------------------------- the plan's agents


def test_past_the_plan_s_agents_the_switch_is_refused_and_nothing_changes(db, ws, auto, crew, monkeypatch):
    monkeypatch.setattr(agent_quota, "plan_agent_limit", lambda _workspace: ("basic", 2))  # Auto + 2 > 2

    with pytest.raises(switching.SwitchRefused) as refused:
        _on(db, ws, crew)

    assert refused.value.message.startswith("Your basic plan includes 2 agents and this workspace has 1")
    assert _counts(db, ws, crew.id) == (0, 0, 0, 0, 0)
    choice = db.get(WorkspaceModule, (ws, crew.id))
    assert choice is None or not choice.is_on
    assert _audits(db, ws, crew.id, switching.SWITCHED_ON) == []


def test_in_the_hosted_edition_bringing_in_past_the_plan_is_refused_before_anything_is_written(
        db, ws, auto, crew, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    db.execute(text("UPDATE workspaces SET plan = 'basic' WHERE id = :w"), {"w": ws})
    from core.models.workspaces import Workspace

    _plan, limit = agent_quota.plan_agent_limit(db.get(Workspace, ws))
    assert limit > 0, "the basic plan has an agent limit"
    for n in range(limit - 1):  # with Auto, the workspace is at its limit
        db.add(Agent(name=f"Filler {n}", agent_type="custom", owner_type="workspace", owner_id=str(ws),
                     workspace_id=ws, status="active"))
    db.flush()

    with pytest.raises(AgentLimitReached) as refused:
        bring_in(db, ws, None, crew.id, stored_brought(db, crew.package, manifest_of(crew.package)))
    assert "2 more agents" in refused.value.refusal["message"]
    assert module_items.source_agents(db, crew.id) == {}
    assert db.query(WorkflowTemplate).filter(WorkflowTemplate.owner_id == crew.id).count() == 0


def test_a_skill_name_the_workspace_already_holds_refuses_the_switch_and_nothing_changes(db, ws, auto, crew):
    from services.module_host.module_skills import NAME_TAKEN

    db.add(Skill(name="watch-handover", skill_type="cognitive", workspace_id=ws, is_active=True))
    db.commit()

    with pytest.raises(switching.SwitchRefused) as refused:
        _on(db, ws, crew)

    assert refused.value.message == switching.CANNOT_BRING.format(
        module=crew.id, reason=NAME_TAKEN.format(name="watch-handover"))
    assert (len(b.copies(db, ws, crew.id)), len(module_items.source_agents(db, crew.id))) == (0, 0)
    assert _audits(db, ws, crew.id, switching.SWITCHED_ON) == []
