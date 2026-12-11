"""GET /api/skills/{skill_id}: a deactivated skill reads as not found to a member, as the skills list leaves it out.

Deleting a skill deactivates it (``DELETE /api/skills/{skill_id}``), and a module switched off deactivates its
skills; the list (``_list_skills_query``) shows active skills only, but the detail read answered a deactivated skill
whole. An admin still reads it, as the admin's list shows every skill. The route is called directly on the
transactional ``db_session``, as test_f204_a_skill_shows_what_it_holds does.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from fastapi import HTTPException

BODY = "Greet each guest by the name on the booking."


@pytest.fixture
def desk(db_session, seed_workspace):
    ws = UUID(seed_workspace())
    return NS(db=db_session, ws=ws, member=NS(workspace_id=ws, user=NS(system_role="user"), admin_all_workspaces=False),
              admin=NS(workspace_id=ws, user=NS(system_role="admin"), admin_all_workspaces=False))


def _skill(desk, active):
    from core.models.core import Skill

    skill = Skill(name=f"front-desk-{uuid.uuid4().hex[:10]}", description="Greets guests.", skill_type="cognitive",
                  prompt_template=BODY, skill_source="workspace-user", skill_version="1.0.0", workspace_id=None,
                  is_active=active, skill_metadata={})
    desk.db.add(skill)
    desk.db.flush()
    return skill


def test_a_member_reads_an_active_skill_and_not_a_deactivated_one(desk):
    from api.skills import get_skill_details

    active, deactivated = _skill(desk, True), _skill(desk, False)

    assert get_skill_details(active.id, ctx=desk.member, db=desk.db).name == active.name
    with pytest.raises(HTTPException) as refused:
        get_skill_details(deactivated.id, ctx=desk.member, db=desk.db)  # before: the record, is_active false
    assert (refused.value.status_code, refused.value.detail) == (404, "Skill not found")


def test_an_admin_still_reads_a_deactivated_skill(desk):
    from api.skills import get_skill_details

    deactivated = _skill(desk, False)

    shown = get_skill_details(deactivated.id, ctx=desk.admin, db=desk.db)
    assert (shown.name, shown.is_active) == (deactivated.name, False)
