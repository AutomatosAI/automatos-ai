"""The skill lists read what they show: the skills to switch on, without their text; a page of skills, with every
file in one query. A marketplace skill edited into the workspace's own keeps its place on each agent. A skill whose tags
were stored as one word, or with a number among them, does not stop a list from being built."""
from __future__ import annotations

import asyncio
import uuid
from contextlib import contextmanager
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import event, select
from sqlalchemy.orm import Session

from api.skills import _get_agent_skills_build, list_skills
from api.workspace_skills import (
    _update_workspace_skill_migrate,
    get_workspace_skill_content,
    list_available_skills,
)
from core.auth.dependencies import UserContext
from core.database.database import engine
from core.models.core import Agent, Skill, SkillFile, agent_skills
from modules.tools.discovery.handlers_marketplace import browse_marketplace_skills
from modules.tools.discovery.handlers_skills import get_skill_content
from services import skill_records
from services.workspace_skill_listing import workspace_skills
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


@pytest.mark.parametrize("stored, shown", [("month", None), ([2026, "budget"], ["2026", "budget"])],
                         ids=["one-word", "a-number"])
def test_a_skill_stored_with_other_tags_still_lists(db_session, reader, stored, shown):
    prefix = f"tags-{uuid.uuid4().hex[:8]}"
    own = _skill(f"{prefix} own", tags=stored, workspace_id=reader.workspace_id)
    db_session.add_all([own, _skill(f"{prefix} shared", tags=stored)])
    db_session.flush()

    listed = workspace_skills(db_session, reader.workspace_id)["items"]
    available = list_available_skills(reader.workspace_id, q=prefix, category=None, ctx=reader, db=db_session)["items"]
    (on_an_agent,), _tokens = _get_agent_skills_build(NS(skills=[own]))
    opened = get_workspace_skill_content(reader.workspace_id, own.id, ctx=reader, db=db_session)
    read = asyncio.run(get_skill_content(db_session, reader.workspace_id, {"skill_id": own.id}))
    browsed = asyncio.run(browse_marketplace_skills(db_session, reader.workspace_id, {"search": prefix}))["skills"]

    assert [(item["name"], item["tags"]) for item in listed] == [(own.name, shown)]
    assert [(item["name"], item["tags"]) for item in available] == [(f"{prefix} shared", shown)]
    assert [(item["name"], item["tags"]) for item in browsed] == [(f"{prefix} shared", shown or [])]
    assert opened["tags"] == read["tags"] == skill_records.skill_record(own)["tags"] == (shown or [])
    assert on_an_agent.tags == (shown or [])


def test_a_tag_stored_as_one_word_is_not_matched_letter_by_letter():
    task = "write a short summary"

    assert skill_records._score(_skill("Quarterly", tags="month"), task, None) == 0
    assert skill_records._score(_skill("Quarterly", tags=["summary"]), task, None) == skill_records.TAG_SCORE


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
