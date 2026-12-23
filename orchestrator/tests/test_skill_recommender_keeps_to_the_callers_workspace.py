"""The skill recommender scores the shared skills and the caller's own workspace's
skills, and never names another workspace's skill. The route and ``platform_recommend_skills``
both score through ``services.skill_records.recommend_skills``.

Rows live in the ``db_session`` transaction and are rolled back with it.
"""
from __future__ import annotations

from types import SimpleNamespace as NS
from uuid import UUID

import pytest

PROBE = "zqxprobe"


def _skill(db, name: str, workspace_id):
    from core.models.core import Skill

    skill = Skill(name=f"{PROBE} {name}", description=f"{PROBE} skill", skill_type="cognitive",
                  tags=[PROBE], workspace_id=workspace_id, is_active=True, skill_metadata={})
    db.add(skill)
    db.flush()
    return skill


@pytest.fixture
def two_workspaces(db_session, seed_workspace):
    ours, theirs = UUID(seed_workspace()), UUID(seed_workspace())
    return NS(db=db_session, ours=ours,
              shared=_skill(db_session, "shared", None),
              own=_skill(db_session, "own", ours),
              other=_skill(db_session, "other", theirs),
              ctx=NS(workspace_id=ours, user=NS(id=None, system_role=None)))


def test_the_recommender_names_shared_and_own_skills_but_not_another_workspaces(two_workspaces):
    from api.skills import SkillRecommendationRequest, recommend_skills

    request = SkillRecommendationRequest(task_description=PROBE, limit=20)
    shown = recommend_skills(request, ctx=two_workspaces.ctx, db=two_workspaces.db)

    ids = {r.skill_id for r in shown}
    assert two_workspaces.shared.id in ids and two_workspaces.own.id in ids
    assert two_workspaces.other.id not in ids                              # before: another workspace's skill was named
    assert f"{PROBE} other" not in {r.skill_name for r in shown}


def test_with_no_workspace_only_the_shared_skills_are_scored(two_workspaces):
    from services.skill_records import recommend_skills

    shown = recommend_skills(two_workspaces.db, None, PROBE, limit=20)

    ids = {r["skill_id"] for r in shown}
    assert two_workspaces.shared.id in ids
    assert two_workspaces.own.id not in ids and two_workspaces.other.id not in ids
