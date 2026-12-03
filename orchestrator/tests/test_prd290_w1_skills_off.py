"""PRD-290 Wave 1 (US-103, D4) review fix F11: a module's skills are off while the module is off.

* Switching the module off turns its skills off in the workspace (``is_active`` false, marked as the module's
  doing), keeps their links to agents, and says how many in the audit row; switching it on turns on again those, and
  removes the mark.
* A skill a person turned off (deleted: inactive, its links gone; or no longer enabled for the workspace) stays as
  the person left it through off and on, and is given to no agent again.
* Removing the package turns the module's skills off in every workspace; switching off a row with no package turns
  them off in that workspace.

Real Postgres, in a transaction rolled back at the end.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from config import config
from core.models.core import Skill, agent_skills
from core.models.marketplace_plugins import WorkspaceEnabledSkill
from core.workspaces.audit import AuditLog
from services.module_host import entitlement, switching
from services.module_host.entitlement import ProviderRegistry
from services.module_host.module_skills_off import DISABLED_KEY
from services.module_host.packages import Actor, remove_package
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd290_w1_brings as b

SKILL = "watch-handover"


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    monkeypatch.setattr(entitlement, "REGISTRY", ProviderRegistry())
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


def _world(db):
    ws = h.workspace(db)
    auto = b.auto(db, ws)
    db.commit()
    return SimpleNamespace(ws=ws, auto=auto.id, actor=Actor(workspace_id=ws, user_id=None))


@pytest.fixture
def world(db):
    """A workspace with Auto and the crew module switched on: its skill given to the Watchkeeper and Auto."""
    made = _world(db)
    made.crew = b.crew()
    made.crew.package = b.add(db, made.ws, made.crew)
    switching.switch_on(db, made.actor, made.crew.package, [])
    made.watch = b.copies(db, made.ws, made.crew.id)["Watchkeeper"].id
    return made


def _skill(db, ws) -> Skill:
    db.expire_all()
    return db.query(Skill).filter(Skill.workspace_id == ws, Skill.name == SKILL).one()


def _holders(db, skill_id):
    return {agent_id for (agent_id,) in db.query(agent_skills.c.agent_id).filter(agent_skills.c.skill_id == skill_id)}


def _off(db, world):
    switching.switch_off(db, world.actor, world.crew.package)


def _on(db, world):
    switching.switch_on(db, world.actor, world.crew.package, [])


def _audit(db, world, action):
    return (db.query(AuditLog).filter(AuditLog.workspace_id == world.ws, AuditLog.resource_id == world.crew.id,
                                      AuditLog.action == action).order_by(AuditLog.id.desc()).first())


def test_switching_off_turns_the_skills_off_and_on_turns_them_on_again(db, world):
    _off(db, world)
    skill = _skill(db, world.ws)
    assert (skill.is_active, skill.skill_metadata[DISABLED_KEY]) == (False, True)
    assert _holders(db, skill.id) == {world.watch, world.auto}  # nothing is deleted
    assert _audit(db, world, switching.SWITCHED_OFF).details["skills_disabled"] == 1

    _on(db, world)
    skill = _skill(db, world.ws)
    assert skill.is_active is True and DISABLED_KEY not in skill.skill_metadata
    assert skill.skill_metadata["module"] == world.crew.id
    assert _audit(db, world, switching.SWITCHED_ON).details["skills_enabled"] == 1


def test_a_skill_a_person_deleted_stays_off_and_is_given_to_no_agent(db, world):
    skill = _skill(db, world.ws)
    skill.is_active = False  # what deleting a skill does (api/skills.py): inactive, its links gone
    db.execute(agent_skills.delete().where(agent_skills.c.skill_id == skill.id))
    db.commit()
    _off(db, world)
    _on(db, world)
    skill = _skill(db, world.ws)
    assert skill.is_active is False and DISABLED_KEY not in (skill.skill_metadata or {})
    assert _holders(db, skill.id) == set()


def test_a_skill_a_person_stopped_enabling_for_the_workspace_is_given_to_no_agent_again(db, world):
    skill = _skill(db, world.ws)
    db.query(WorkspaceEnabledSkill).filter(WorkspaceEnabledSkill.workspace_id == world.ws,
                                           WorkspaceEnabledSkill.skill_id == skill.id).delete()
    db.execute(agent_skills.delete().where(agent_skills.c.skill_id == skill.id))
    db.commit()
    _off(db, world)
    _on(db, world)
    assert _holders(db, _skill(db, world.ws).id) == set()


def test_removing_the_package_turns_the_skills_off_in_every_workspace(db, world):
    other = _world(db)
    switching.switch_on(db, other.actor, world.crew.package, [])
    assert remove_package(db, world.crew.id, world.actor) is True
    for ws in (world.ws, other.ws):
        skill = _skill(db, ws)
        assert (skill.is_active, skill.skill_metadata[DISABLED_KEY]) == (False, True)


def test_switching_off_a_row_with_no_package_turns_its_skills_off(db, world):
    assert switching.switch_off_without_package(db, world.actor, world.crew.id) is True
    skill = _skill(db, world.ws)
    assert (skill.is_active, skill.skill_metadata[DISABLED_KEY]) == (False, True)
