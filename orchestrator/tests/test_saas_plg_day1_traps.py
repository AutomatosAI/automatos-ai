"""Regression tests for SaaS PLG and multiplayer Day-1 fixes:

1. ``InviteMemberRequest``, ``WorkspaceInvitation``, and ``handlers_members.invite_member``
   share the least-privilege default role ``DEFAULT_INVITE_ROLE = "viewer"`` (never invalid
   ``"member"``).
2. ``add_operator_note`` / ``patch_fields`` / ``note_the_assign`` stamp ``user:<id>`` (never
   raw email PII) on ``session_notes[].by`` for multi-person human session lanes (``clerk``
   and Enterprise OIDC ``session`` via ``claimed_user_pk``), while preserving ``"you"`` for
   non-human lanes (``anonymous``, ``api_key``, ``sdk_key``, ``device``), single-person
   editions, and ``note_a_close_by_hand`` (matching ``record_approval``).
3. ``PATCH /api/board-tasks/{id}`` (``api.board_tasks.update_task``) threads ``ctx`` through
   and persists ``user:<id>`` on the board task row.
4. ``build_checklist`` provides internal deep links (``/tools``, ``/missions``, ``/team``) on
   actionable onboarding items, and ``get_current_onboarding_checklist`` clamps
   ``plan_seats = 1`` outside ``multi_person`` editions.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from uuid import uuid4

from api import board_task_patch, board_tasks, team, workspaces
from core.models.core import BoardTask
from core.models.workspaces import Workspace
from core.workspaces.invitations import DEFAULT_INVITE_ROLE, WorkspaceInvitation
from services.onboarding_state import build_checklist


def test_invite_defaults_to_least_privilege_viewer_role():
    assert DEFAULT_INVITE_ROLE == "viewer"
    req = team.InviteMemberRequest(email="alex@acme.example")
    assert req.role == "viewer"
    assert WorkspaceInvitation.role.default.arg == "viewer"


def test_operator_note_attributes_user_id_on_human_lanes_only(monkeypatch):
    from config import config
    from core.auth.principal import AUTH_SESSION_CLAIM_SOURCE

    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    task = NS(runtime_ref=None, title="Ship release", review_feedback=None, planning_data=None,
              status="review", workspace_id="ws-1", assigned_agent_id=1)
    clerk_ctx = NS(auth_type="clerk", user=NS(id="user_1", email="priya@acme.example"))
    board_task_patch.patch_fields(task, {"note": "Looks ready for prod"}, ctx=clerk_ctx)

    # Enterprise OIDC session lane: ctx.user.id is email, while claimed_user_pk holds integer PK.
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    session_ctx = NS(
        auth_type="session",
        user=NS(
            id="sam@corp.example",
            email="sam@corp.example",
            raw_claims={"source": AUTH_SESSION_CLAIM_SOURCE, "user_id": 42},
        ),
    )
    monkeypatch.setattr("api.board_card_moves.assign_note", lambda *_a: "Assigned to Builder")
    board_task_patch.note_the_assign(db=None, task=task, agent=2, ctx=session_ctx)

    # Email-shaped user.id without claimed_user_pk must NEVER leak raw email PII.
    session_no_pk = NS(auth_type="session", user=NS(id="leak@corp.example", email="leak@corp.example", raw_claims={}))
    board_task_patch.patch_fields(task, {"note": "Session without PK"}, ctx=session_no_pk)

    clerk_email_id = NS(auth_type="clerk", user=NS(id="email-as-id@acme.example", email="email-as-id@acme.example"))
    board_task_patch.patch_fields(task, {"note": "Clerk email id"}, ctx=clerk_email_id)

    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    monkeypatch.setattr("services.done_needs_an_artifact.a_persons_request", lambda _c: True)
    monkeypatch.setattr("services.done_needs_an_artifact.closed_without", lambda _d, _t: "Closed without deliverable")
    board_task_patch.note_a_close_by_hand(db=None, ctx=clerk_ctx, task=task, new_status="done")

    # Non-human / unauthenticated / ID-less lanes stay "you" even in multi-person SaaS.
    for lane in ("anonymous", "api_key", "sdk_key", "device"):
        non_human = NS(auth_type=lane, user_id="u_9", user=NS(id="u_9", email="x@acme.example"))
        board_task_patch.patch_fields(task, {"note": f"Lane {lane}"}, ctx=non_human)

    id_less_ctx = NS(auth_type="clerk", user=NS(email="only-email@acme.example"))
    board_task_patch.patch_fields(task, {"note": "No user id"}, ctx=id_less_ctx)

    # Single-person local edition always stays "you" even with a Clerk-shaped ctx.
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    board_task_patch.patch_fields(task, {"note": "Local note"}, ctx=clerk_ctx)

    notes = task.runtime_ref["session_notes"]
    assert [(n["by"], n["note"]) for n in notes] == [
        ("user:user_1", "Looks ready for prod"),
        ("user:42", "Assigned to Builder"),
        ("you", "Session without PK"),
        ("you", "Clerk email id"),
        ("you", "Closed without deliverable"),
        ("you", "Lane anonymous"),
        ("you", "Lane api_key"),
        ("you", "Lane sdk_key"),
        ("you", "Lane device"),
        ("you", "No user id"),
        ("you", "Local note"),
    ]
    assert all("@" not in n["by"] for n in notes)


def test_patch_board_task_route_records_user_id_attribution(db_session, monkeypatch):
    from config import config

    ws = Workspace(id=uuid4(), name="PLG Team", slug=f"plg-team-{uuid4().hex[:8]}")
    db_session.add(ws)
    db_session.flush()

    task = BoardTask(workspace_id=ws.id, title="Verify route attribution", status="in_progress")
    db_session.add(task)
    db_session.flush()

    async def _body(payload):
        return payload

    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    saas_ctx = NS(workspace_id=ws.id, auth_type="clerk", user_id="user_priya",
                  user=NS(id="user_priya", email="priya@acme.example"))
    req = NS(json=lambda: _body({"note": "Reviewed from PATCH route"}), headers={})
    asyncio.run(board_tasks.update_task(task.id, req, ctx=saas_ctx, db=db_session))

    api_key_ctx = NS(workspace_id=ws.id, auth_type="api_key", user_id=None, user=NS(id="api_key"))
    req_key = NS(json=lambda: _body({"note": "Automated follow-up"}), headers={})
    asyncio.run(board_tasks.update_task(task.id, req_key, ctx=api_key_ctx, db=db_session))

    db_session.refresh(task)
    notes = (task.runtime_ref or {}).get("session_notes") or []
    assert [(n["by"], n["note"]) for n in notes] == [
        ("user:user_priya", "Reviewed from PATCH route"),
        ("you", "Automated follow-up"),
    ]


def test_onboarding_checklist_includes_internal_deep_links():
    checklist = build_checklist(
        connections_count=0,
        missions_count=0,
        members_count=1,
        plan_seats=5,
        comfort="brand new",
    )
    by_id = {item["id"]: item for item in checklist["items"]}
    assert by_id["connect_second_app"]["href"] == "/tools"
    assert by_id["run_first_mission"]["href"] == "/missions"
    assert by_id["invite_teammate"]["href"] == "/team"
    assert by_id["take_course"]["href"].startswith("https://")


def test_onboarding_checklist_endpoint_hides_invite_item_outside_multi_person(db_session, monkeypatch):
    from config import config

    ws = Workspace(
        id=uuid4(),
        name="Solo Local",
        slug=f"solo-local-{uuid4().hex[:8]}",
        plan_limits={"max_members": 5},
    )
    db_session.add(ws)
    db_session.flush()
    ctx = NS(workspace_id=ws.id)

    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    local_items = {
        item["id"] for item in workspaces.get_current_onboarding_checklist(ctx=ctx, db=db_session)["items"]
    }
    assert "invite_teammate" not in local_items

    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    saas_items = {
        item["id"] for item in workspaces.get_current_onboarding_checklist(ctx=ctx, db=db_session)["items"]
    }
    assert "invite_teammate" in saas_items
