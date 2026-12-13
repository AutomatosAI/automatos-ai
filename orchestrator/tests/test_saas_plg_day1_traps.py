"""Regression tests for SaaS PLG and multiplayer Day-1 fixes:

1. ``InviteMemberRequest`` and ``WorkspaceInvitation`` default to valid role ``"editor"``
   (never invalid ``"member"``).
2. ``add_operator_note`` / ``patch_fields`` / ``note_a_close_by_hand`` stamp the authenticated
   teammate's email on ``session_notes[].by`` instead of always hardcoding ``"you"``, while
   preserving ``"you"`` for anonymous local mode and callers without an email.
3. ``build_checklist`` provides internal deep links (``/tools``, ``/missions``, ``/team``) on
   actionable onboarding items.
"""
from __future__ import annotations

from types import SimpleNamespace as NS

from api import board_task_patch, team
from core.workspaces.invitations import WorkspaceInvitation
from services.onboarding_state import build_checklist


def test_invite_defaults_to_valid_editor_role():
    req = team.InviteMemberRequest(email="alex@acme.example")
    assert req.role == "editor"
    assert WorkspaceInvitation.role.default.arg == "editor"


def test_operator_note_attributes_authenticated_teammate_and_falls_back_to_you(monkeypatch):
    from config import config

    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    task = NS(runtime_ref=None, title="Ship release", review_feedback=None, planning_data=None,
              status="review", workspace_id="ws-1", assigned_agent_id=1)
    clerk_ctx = NS(auth_type="clerk", user=NS(id="user_1", email="priya@acme.example"))
    board_task_patch.patch_fields(task, {"note": "Looks ready for prod"}, ctx=clerk_ctx)

    monkeypatch.setattr("api.board_card_moves.assign_note", lambda *_a: "Assigned to Builder")
    board_task_patch.note_the_assign(db=None, task=task, agent=2, ctx=clerk_ctx)

    monkeypatch.setattr("services.done_needs_an_artifact.a_persons_request", lambda _c: True)
    monkeypatch.setattr("services.done_needs_an_artifact.closed_without", lambda _d, _t: "Closed without deliverable")
    board_task_patch.note_a_close_by_hand(db=None, ctx=clerk_ctx, task=task, new_status="done")

    anon_ctx = NS(auth_type="anonymous", user=NS(id="local", email="local@automatos.local"))
    board_task_patch.patch_fields(task, {"note": "Local operator note"}, ctx=anon_ctx)

    no_email_ctx = NS(auth_type="clerk", user=NS(id="user_2"))
    board_task_patch.patch_fields(task, {"note": "ID-only caller note"}, ctx=no_email_ctx)

    # Local paired device uses auth_type="device" with LOCAL_OPERATOR_EMAIL -> still "you".
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    paired_local_ctx = NS(auth_type="device", user=NS(id="local", email=config.LOCAL_OPERATOR_EMAIL))
    board_task_patch.patch_fields(task, {"note": "Paired local note"}, ctx=paired_local_ctx)

    notes = task.runtime_ref["session_notes"]
    assert [(n["by"], n["note"]) for n in notes] == [
        ("priya@acme.example", "Looks ready for prod"),
        ("priya@acme.example", "Assigned to Builder"),
        ("priya@acme.example", "Closed without deliverable"),
        ("you", "Local operator note"),
        ("you", "ID-only caller note"),
        ("you", "Paired local note"),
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
