"""The skill lists read what they show: the skills to switch on, without their text; a page of skills, with every
file in one query. A marketplace skill edited into the workspace's own keeps its place on each agent."""
from __future__ import annotations

import uuid
from contextlib import contextmanager
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import event, select
from sqlalchemy.orm import Session

from api.skills import list_skills
from api.workspace_skills import _update_workspace_skill_migrate, list_available_skills
from core.auth.dependencies import UserContext
from core.database.database import engine
from core.models.core import Agent, Skill, SkillFile, agent_skills
from tests.helpers_prd313 import committed_world


@contextmanager
def _statements(db):
    seen, bind = [], db.get_bind()

    def record(_conn, _cursor, statement, *_args):
        seen.append(statement)

    event.listen(bind, "before_cursor_execute", record)
    try:
        yield seen
    finally:
        event.remove(bind, "before_cursor_execute", record)


@pytest.fixture
def reader(seed_workspace):
    return NS(workspace_id=uuid.UUID(seed_workspace()), auth_type="clerk",
              user=UserContext(id="reader", system_role="user"))


def _skill(name, **fields):
    return Skill(**{"name": name, "skill_type": "custom", "category": "custom", "is_active": True, **fields})


def test_the_skills_to_switch_on_are_listed_without_reading_their_text(db_session, reader):
    prefix = f"list-{uuid.uuid4().hex[:8]}"
    db_session.add_all([_skill(f"{prefix} a", prompt_template="é" * 401), _skill(f"{prefix} b")])
    db_session.flush()

    with _statements(db_session) as seen:
        answer = list_available_skills(reader.workspace_id, q=prefix, category=None, ctx=reader, db=db_session)

    assert [(item["name"], item["estimated_tokens"]) for item in answer["items"]] == [
        (f"{prefix} a", 100), (f"{prefix} b", 0)]
    (listed,) = [s for s in seen if "FROM skills" in s]
    assert "length(skills.prompt_template)" in listed
    assert "prompt_template" not in listed.replace("length(skills.prompt_template)", "")


def test_a_page_of_skills_reads_all_their_files_at_once(db_session, reader):
    prefix = f"page-{uuid.uuid4().hex[:8]}"
    db_session.add_all([
        _skill(f"{prefix} {n}", files=[SkillFile(file_path=f"{n}.md", file_type="core", load_level=2)])
        for n in range(3)])
    db_session.flush()
    db_session.expunge_all()

    with _statements(db_session) as seen:
        page = list_skills(category=None, source=None, search=prefix, tags=None, limit=50, offset=0,
                           ctx=reader, db=db_session)

    assert {(skill.name, *(f.file_path for f in skill.files)) for skill in page} == {
        (f"{prefix} {n}", f"{n}.md") for n in range(3)}
    assert sum("FROM skill_files" in s for s in seen) == 1
    assert not [s for s in seen if "count(" in s], "the answer has no total, so none is counted"


def test_an_agents_skill_moves_to_the_workspaces_copy_in_its_place():
    with committed_world() as world, Session(bind=engine) as db:
        ada, ben = (Agent(name=name, agent_type="custom", status="active", workspace_id=world.workspace,
                          configuration={}) for name in ("Ada", "Ben"))
        original, fork, other = (_skill(f"{name} {uuid.uuid4().hex[:8]}", workspace_id=world.workspace)
                                 for name in ("original", "fork", "other"))
        db.add_all([ada, ben, original, fork, other])
        db.flush()
        given = [(ada, original, 7), (ada, other, 3), (ben, original, 0)]
        db.execute(agent_skills.insert(), [
            {"agent_id": agent.id, "skill_id": skill.id, "priority": priority} for agent, skill, priority in given])
        db.commit()

        assert _update_workspace_skill_migrate(db, uuid.UUID(world.workspace), original.id, fork.id) == 2
        db.commit()

        rows = db.execute(select(agent_skills).where(agent_skills.c.agent_id.in_([ada.id, ben.id]))).all()
        assert {tuple(row) for row in rows} == {(ada.id, fork.id, 7), (ada.id, other.id, 3), (ben.id, fork.id, 0)}
        assert [row.details["skill"] for row in world.rows("agent:skill_added")] == [fork.name] * 2
        assert [row.details["skill"] for row in world.rows("agent:skill_removed")] == [original.name] * 2
