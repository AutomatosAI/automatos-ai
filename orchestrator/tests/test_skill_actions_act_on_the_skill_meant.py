"""The skill actions act on the skill the call means.

* Taking a skill from an agent by name looks among the skills that agent holds: a like-named skill it
  does not hold is never the one removed, and a name it holds nothing for is refused, not "removed".
* A skill loaded or run by name is the one with exactly that name: ``_`` and ``%`` stand for themselves.
* A shared skill edited into the workspace's own copy keeps its place in each agent's order, and its tags.
* A skill's tags are a list of strings: one word in SKILL.md changes none, a number in its list is kept as
  its text, and anything else sent as the tags is refused.

On the real database.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from uuid import UUID, uuid4

import pytest

from tests.helpers_prd289_rooms import db_session  # noqa: F401 - the savepoint session: update_skill commits
from tests.test_prd256_fix_rvw17_card_and_click_agree import _agent, _skill


@pytest.fixture
def cafe(db_session, seed_workspace):  # noqa: F811
    ws = UUID(seed_workspace())
    return NS(db=db_session, ws=ws, tag=uuid4().hex[:8], agent=_agent(db_session, ws, "Analyst"))


def _give(cafe, skill, priority=0):
    from core.models.core import agent_skills

    cafe.db.execute(agent_skills.insert().values(agent_id=cafe.agent.id, skill_id=skill.id, priority=priority))
    cafe.db.flush()


def _held(cafe):
    from core.models.core import agent_skills

    rows = cafe.db.execute(agent_skills.select().where(agent_skills.c.agent_id == cafe.agent.id)).fetchall()
    return {row.skill_id: row.priority for row in rows}


def _unassign(cafe, name):
    from modules.tools.discovery.handlers_agents import unassign_skill_from_agent

    return asyncio.run(unassign_skill_from_agent(cafe.db, cafe.ws, {"agent_id": cafe.agent.id, "skill_name": name}))


def test_a_skill_is_taken_by_name_from_the_ones_the_agent_holds(cafe):
    _skill(cafe.db, cafe.ws, f"data {cafe.tag} analysis")  # the older row, not the agent's
    held = _skill(cafe.db, cafe.ws, f"data {cafe.tag} spreadsheet")
    _give(cafe, held)

    done = _unassign(cafe, f"data {cafe.tag}")

    assert done["success"] is True and (done["skill_id"], done["removed"]) == (held.id, 1)
    assert _held(cafe) == {}


def test_a_name_the_agent_holds_no_skill_for_is_refused(cafe):
    _skill(cafe.db, cafe.ws, f"analysis {cafe.tag}")
    kept = _skill(cafe.db, cafe.ws, f"writing {cafe.tag}")
    _give(cafe, kept)

    refused = _unassign(cafe, f"analysis {cafe.tag}")

    assert refused["success"] is False and kept.name in refused["error"]
    assert set(_held(cafe)) == {kept.id}


@pytest.mark.parametrize("wildcard", ["_", "%"])
def test_a_skill_loaded_by_name_is_the_one_with_exactly_that_name(cafe, wildcard):
    from modules.tools.discovery.handlers_skill_runtime import _resolve_visible_skill

    _skill(cafe.db, cafe.ws, f"growth-plan {cafe.tag}")  # the older row, which the wildcard would match
    named = _skill(cafe.db, cafe.ws, f"growth{wildcard}plan {cafe.tag}")

    assert _resolve_visible_skill(cafe.db, cafe.ws, f"GROWTH{wildcard}PLAN {cafe.tag}").id == named.id


def test_the_workspaces_own_copy_of_a_shared_skill_keeps_its_place_in_the_agents_order(cafe):
    from modules.tools.discovery.handlers_skills import update_skill

    shared = _skill(cafe.db, cafe.ws, f"voice {cafe.tag}", enabled_here=cafe.ws)
    _give(cafe, shared, priority=7)

    done = asyncio.run(update_skill(cafe.db, cafe.ws, {"skill_id": shared.id, "content": "Write short sentences."}))

    assert done["success"] is True, done
    (copy_id, priority), = _held(cafe).items()
    assert copy_id != shared.id and priority == 7


def test_a_shared_skill_edited_on_the_skills_page_keeps_its_place_too(cafe):
    from api.workspace_skills import _update_workspace_skill_migrate

    shared = _skill(cafe.db, cafe.ws, f"voice {cafe.tag}", enabled_here=cafe.ws)
    own_copy = _skill(cafe.db, cafe.ws, f"voice copy {cafe.tag}")
    _give(cafe, shared, priority=7)

    assert _update_workspace_skill_migrate(cafe.db, cafe.ws, shared.id, own_copy.id) == 1

    assert _held(cafe) == {own_copy.id: 7}


@pytest.mark.parametrize("stored, copied", [(["month", "year"], ["month", "year"]), ("month", None)],
                         ids=["a-list", "one-word"])
def test_a_copy_made_on_the_skills_page_takes_a_list_of_tags_and_never_splits_a_word(cafe, stored, copied):
    from api.workspace_skills import UpdateSkillBody, _update_workspace_skill_fork
    from core.models.core import Skill

    shared = _skill(cafe.db, cafe.ws, f"voice {cafe.tag}", enabled_here=cafe.ws)
    shared.tags = stored
    cafe.db.flush()

    done = _update_workspace_skill_fork(
        cafe.db, cafe.ws, shared, UpdateSkillBody(content="Write short sentences."), None, [])

    assert cafe.db.get(Skill, done["skill_id"]).tags == copied


ONE_WORD = "---\nname: weekly\ntags: month\n---\n\nWrite short sentences.\n"


def _update(cafe, skill, content, **sent):
    from modules.tools.discovery.handlers_skills import update_skill

    return asyncio.run(update_skill(cafe.db, cafe.ws, {"skill_id": skill.id, "content": content, **sent}))


def _tagged(cafe, tags, **where):
    skill = _skill(cafe.db, cafe.ws, f"weekly {cafe.tag}", **where)
    skill.tags = tags
    cafe.db.flush()
    return skill


@pytest.mark.parametrize("written, stored", [("month", ["week"]), ("[month, year]", ["month", "year"]),
                                             ("[2026, month]", ["2026", "month"])],
                         ids=["one-word", "a-list", "a-number-in-the-list"])
def test_an_update_takes_the_files_tags_only_as_a_list(cafe, written, stored):
    skill = _tagged(cafe, ["week"])

    done = _update(cafe, skill, ONE_WORD.replace("month", written))

    assert done["success"] is True, done
    cafe.db.refresh(skill)
    assert skill.tags == stored


@pytest.mark.parametrize("stored, copied", [(["month", "year"], ["month", "year"]), ("month", None)],
                         ids=["a-list", "one-word"])
def test_a_copy_an_agent_makes_takes_a_list_of_tags_and_never_splits_a_word(cafe, stored, copied):
    from core.models.core import Skill

    done = _update(cafe, _tagged(cafe, stored, enabled_here=cafe.ws), "Write short sentences.")

    assert done["success"] is True and done["forked"] is True, done
    assert cafe.db.get(Skill, done["skill_id"]).tags == copied


@pytest.mark.parametrize("sent", ["month", [2026], [["month"]]], ids=["one-word", "a-number", "a-list-inside"])
def test_tags_that_are_not_a_list_of_strings_are_refused_and_nothing_is_saved(cafe, sent):
    from core.models.core import Skill
    from modules.tools.discovery.handlers_skills import NOT_A_TAG_LIST, create_workspace_skill

    skill = _tagged(cafe, ["week"])
    name = f"monthly {cafe.tag}"

    updated = _update(cafe, skill, "Write long sentences.", tags=sent)
    made = asyncio.run(create_workspace_skill(
        cafe.db, cafe.ws, {"name": name, "content": "Write short sentences.", "tags": sent}))

    assert updated == made == {"success": False, "error": NOT_A_TAG_LIST}
    cafe.db.refresh(skill)
    assert (skill.tags, skill.prompt_template) == (["week"], None)
    assert cafe.db.query(Skill).filter(Skill.name == name).count() == 0
