"""PRD-304 Wave 2 verification suite: multi-player Kanban, optimistic locking, mentions & Team RBAC."""
from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException
from sqlalchemy import text

from core.auth import people
from services.board_mentions import extract_mention_handles, notify_board_mentions, resolve_mentioned_user_ids
from services.optimistic_lock import assert_lock_version, parse_expected_version


# ── Optimistic concurrency helpers ──────────────────────────────────────────


def test_parse_expected_version_accepts_body_and_if_match_and_rejects_malformed():
    assert parse_expected_version(None, None) is None
    assert parse_expected_version(3, None) == 3
    assert parse_expected_version("4", None) == 4
    assert parse_expected_version(None, '"5"') == 5
    assert parse_expected_version(None, 'W/"7"') == 7
    assert parse_expected_version(None, "*") is None

    for bad in (0, -2, True, "abc"):
        with pytest.raises(HTTPException) as exc_info:
            parse_expected_version(bad, None)
        assert exc_info.value.status_code == 422


def test_assert_lock_version_returns_409_payload_on_mismatch():
    assert_lock_version(2, None, resource="Task #1")
    assert_lock_version(2, 2, resource="Task #1")

    ts = datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc)
    with pytest.raises(HTTPException) as exc_info:
        assert_lock_version(3, 2, resource="Task #1", updated_by="user:42", updated_at=ts)
    assert exc_info.value.status_code == 409
    detail = exc_info.value.detail
    assert detail["current_version"] == 3
    assert detail["updated_by"] == "user:42"
    assert detail["updated_at"] == ts.isoformat()


# ── Board @mentions ─────────────────────────────────────────────────────────


def test_extract_mention_handles_deduplicates_and_ignores_emails():
    handles = extract_mention_handles([
        "Hey @Alice and @bob_dev, check alice@example.com and @alice again!",
        "Also ping @carol-qa.",
    ])
    assert handles == ("alice", "bob_dev", "carol-qa")


def test_board_mentions_resolve_strictly_within_workspace_and_write_notifications(db_session, seed_workspace):
    db = db_session
    db.execute(
        text(
            "CREATE TABLE IF NOT EXISTS notifications ("
            "  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),"
            "  workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,"
            "  user_id INTEGER REFERENCES users(id) ON DELETE CASCADE,"
            "  event_type VARCHAR(50) NOT NULL, title VARCHAR(255) NOT NULL,"
            "  message TEXT, link_type VARCHAR(30), link_id TEXT, agent_id INTEGER, agent_name VARCHAR(100),"
            "  status VARCHAR(20) NOT NULL DEFAULT 'unread', read_at TIMESTAMPTZ, dismissed_at TIMESTAMPTZ,"
            "  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()"
            ")"
        )
    )
    ws_a = seed_workspace()
    ws_b = seed_workspace()
    suffix = uuid4().hex[:8]

    def _mk_user(handle: str) -> int:
        return int(
            db.execute(
                text("INSERT INTO users (email, username, is_active) VALUES (:e, :u, TRUE) RETURNING id"),
                {"e": f"{handle}_{suffix}@example.test", "u": f"{handle}_{suffix}"},
            ).scalar()
        )

    author = _mk_user("author")
    teammate = _mk_user("teammate")
    outsider = _mk_user("outsider")
    db.execute(
        text(
            "INSERT INTO workspace_members (workspace_id, user_id, role, is_active) VALUES "
            "(CAST(:wa AS uuid), :a, 'editor', TRUE), "
            "(CAST(:wa AS uuid), :t, 'editor', TRUE), "
            "(CAST(:wb AS uuid), :o, 'editor', TRUE)"
        ),
        {"wa": ws_a, "wb": ws_b, "a": author, "t": teammate, "o": outsider},
    )
    db.flush()

    resolved = resolve_mentioned_user_ids(
        db, ws_a, (f"author_{suffix}", f"teammate_{suffix}", f"outsider_{suffix}"), exclude_user_id=author,
    )
    assert resolved == [teammate]

    notified = notify_board_mentions(
        db,
        ws_a,
        task_id=999,
        task_title="Ship launch checklist",
        texts=[f"Looping in @teammate_{suffix} and @outsider_{suffix} and @author_{suffix}"],
        author_user_id=author,
    )
    assert notified == [teammate]
    count = db.execute(
        text(
            "SELECT COUNT(*) FROM notifications "
            "WHERE workspace_id = CAST(:ws AS uuid) AND user_id = :uid "
            "AND event_type = 'board_mention' AND link_id = '999'"
        ),
        {"ws": ws_a, "uid": teammate},
    ).scalar()
    assert count == 1


# ── Human assignees validation ──────────────────────────────────────────────


def test_patch_human_assignees_rejects_cross_workspace_users(db_session, seed_workspace):
    from api.board_task_patch import patch_human_assignees
    from core.models.core import BoardTask

    db = db_session
    ws_a = seed_workspace()
    ws_b = seed_workspace()
    suffix = uuid4().hex[:8]
    uid_a = int(
        db.execute(
            text("INSERT INTO users (email, username, is_active) VALUES (:e, :u, TRUE) RETURNING id"),
            {"e": f"mem_a_{suffix}@example.test", "u": f"mem_a_{suffix}"},
        ).scalar()
    )
    uid_b = int(
        db.execute(
            text("INSERT INTO users (email, username, is_active) VALUES (:e, :u, TRUE) RETURNING id"),
            {"e": f"mem_b_{suffix}@example.test", "u": f"mem_b_{suffix}"},
        ).scalar()
    )
    db.execute(
        text(
            "INSERT INTO workspace_members (workspace_id, user_id, role, is_active) VALUES "
            "(CAST(:wa AS uuid), :ua, 'editor', TRUE), "
            "(CAST(:wb AS uuid), :ub, 'editor', TRUE)"
        ),
        {"wa": ws_a, "wb": ws_b, "ua": uid_a, "ub": uid_b},
    )
    db.flush()

    task = BoardTask(workspace_id=ws_a, title="Assign test", status="inbox")
    patch_human_assignees(db, ws_a, task, {"owner_user_id": uid_a, "reviewer_user_id": uid_a})
    assert task.owner_user_id == uid_a
    assert task.reviewer_user_id == uid_a

    with pytest.raises(HTTPException) as exc_info:
        patch_human_assignees(db, ws_a, task, {"owner_user_id": uid_b})
    assert exc_info.value.status_code == 404

    patch_human_assignees(db, ws_a, task, {"owner_user_id": None})
    assert task.owner_user_id is None


# ── Team RBAC: admin scoped role changes (editor <-> viewer only, F152 preserved) ─


def test_admin_can_toggle_editor_viewer_but_cannot_promote_or_demote_admin(db_session, seed_workspace):
    db = db_session
    if db.execute(text("SELECT to_regclass('v_workspace_outputs')")).scalar() is None:
        db.execute(
            text(
                "CREATE OR REPLACE TEMP VIEW v_workspace_outputs AS "
                "SELECT id, workspace_id, artifact_type, deleted_at FROM deliverables"
            )
        )
    ws = seed_workspace()
    suffix = uuid4().hex[:8]

    def _add(role: str) -> int:
        uid = int(
            db.execute(
                text("INSERT INTO users (email, username, is_active) VALUES (:e, :u, TRUE) RETURNING id"),
                {"e": f"{role}_{suffix}_{uuid4().hex[:4]}@example.test", "u": f"{role}_{suffix}_{uuid4().hex[:4]}"},
            ).scalar()
        )
        return int(
            db.execute(
                text(
                    "INSERT INTO workspace_members (workspace_id, user_id, role, is_active) "
                    "VALUES (CAST(:ws AS uuid), :uid, :role, TRUE) RETURNING id"
                ),
                {"ws": ws, "uid": uid, "role": role},
            ).scalar()
        )

    owner_row = _add("owner")
    admin_row = _add("admin")
    editor_row = _add("editor")
    db.flush()

    # Admin can demote editor -> viewer and promote viewer -> editor.
    assert people.change_member_role(db, ws, editor_row, "viewer", actor_role="admin") == "editor"
    assert people.change_member_role(db, ws, editor_row, "editor", actor_role="admin") == "viewer"

    # Admin cannot promote editor -> admin, demote admin -> editor, or touch owner.
    with pytest.raises(people.MembershipRefused):
        people.change_member_role(db, ws, editor_row, "admin", actor_role="admin")
    with pytest.raises(people.MembershipRefused):
        people.change_member_role(db, ws, admin_row, "editor", actor_role="admin")
    with pytest.raises(people.MembershipRefused):
        people.change_member_role(db, ws, owner_row, "editor", actor_role="admin")

    # Owner can still promote editor -> admin and demote admin -> editor (never owner).
    assert people.change_member_role(db, ws, editor_row, "admin", actor_role="owner") == "editor"
    assert people.change_member_role(db, ws, editor_row, "editor", actor_role="owner") == "admin"


# ── Route-level own-draft deletion for editor ───────────────────────────────


def test_editor_can_delete_only_own_inbox_board_task_and_own_unshared_draft_deliverable(db_session, seed_workspace):
    from api.board_tasks import delete_task
    from api.deliverables import delete_deliverable
    from core.models.core import BoardTask
    from services.deliverable_service import DeliverableService

    db = db_session
    if db.execute(text("SELECT to_regclass('v_workspace_outputs')")).scalar() is None:
        db.execute(
            text(
                "CREATE OR REPLACE TEMP VIEW v_workspace_outputs AS "
                "SELECT id, workspace_id, artifact_type, deleted_at FROM deliverables"
            )
        )
    ws = seed_workspace()
    suffix = uuid4().hex[:8]

    def _mk_editor(name: str) -> int:
        uid = int(
            db.execute(
                text("INSERT INTO users (email, username, is_active) VALUES (:e, :u, TRUE) RETURNING id"),
                {"e": f"{name}_{suffix}@example.test", "u": f"{name}_{suffix}"},
            ).scalar()
        )
        db.execute(
            text(
                "INSERT INTO workspace_members (workspace_id, user_id, role, is_active) "
                "VALUES (CAST(:ws AS uuid), :uid, 'editor', TRUE)"
            ),
            {"ws": ws, "uid": uid},
        )
        return uid

    ed1 = _mk_editor("ed1")
    ed2 = _mk_editor("ed2")
    db.flush()

    def _ctx(uid: int, *, clerk_id: str | None = None):
        return SimpleNamespace(
            user=SimpleNamespace(
                id=clerk_id or uid,
                email=None,
                role="user",
                system_role="user",
                clerk_user_id=clerk_id,
            ),
            workspace_id=ws,
            auth_type="clerk",
        )

    # Own inbox draft task (both numeric id and SaaS clerk_user_id): allowed
    t_own = BoardTask(workspace_id=ws, title="Own draft", status="inbox", created_by_type="user", created_by_id=str(ed1))
    clerk_ed1 = f"user_clerk_{suffix}"
    db.execute(text("UPDATE users SET clerk_user_id = :cid WHERE id = :uid"), {"cid": clerk_ed1, "uid": ed1})
    t_own_clerk = BoardTask(
        workspace_id=ws, title="Own clerk draft", status="inbox", created_by_type="user", created_by_id=clerk_ed1,
    )
    # Someone else's inbox draft task: forbidden
    t_other = BoardTask(workspace_id=ws, title="Other draft", status="inbox", created_by_type="user", created_by_id=str(ed2))
    # Own non-inbox task: forbidden
    t_active = BoardTask(workspace_id=ws, title="Own active", status="in_progress", created_by_type="user", created_by_id=str(ed1))
    # Own task moved back to inbox after execution: forbidden (must stay unexecuted draft)
    t_moved_back = BoardTask(
        workspace_id=ws, title="Previously run", status="inbox", created_by_type="user",
        created_by_id=str(ed1), attempts=1, result="Completed output",
    )
    db.add_all([t_own, t_own_clerk, t_other, t_active, t_moved_back])
    db.flush()

    with pytest.raises(HTTPException) as exc1:
        delete_task(t_other.id, ctx=_ctx(ed1), db=db)
    assert exc1.value.status_code == 403

    with pytest.raises(HTTPException) as exc2:
        delete_task(t_active.id, ctx=_ctx(ed1), db=db)
    assert exc2.value.status_code == 403

    with pytest.raises(HTTPException) as exc3:
        delete_task(t_moved_back.id, ctx=_ctx(ed1), db=db)
    assert exc3.value.status_code == 403

    res = delete_task(t_own.id, ctx=_ctx(ed1), db=db)
    assert res["success"] is True

    res_clerk = delete_task(t_own_clerk.id, ctx=_ctx(ed1, clerk_id=clerk_ed1), db=db)
    assert res_clerk["success"] is True

    # Malformed deliverable UUID must return 403, never 500.
    with pytest.raises(HTTPException) as exc_bad_uuid:
        delete_deliverable("not-a-uuid", ctx=_ctx(ed1), db=db)
    assert exc_bad_uuid.value.status_code == 403

    # Deliverable: own unshared draft vs other user's vs ready/shared
    svc = DeliverableService(db, ws)
    d_own = svc.register(
        file_path=f"drafts/own_{suffix}.txt", title="Own draft", status="draft", created_by_user_id=ed1,
    )
    d_other = svc.register(
        file_path=f"drafts/other_{suffix}.txt", title="Other draft", status="draft", created_by_user_id=ed2,
    )
    d_shared = svc.register(
        file_path=f"drafts/shared_{suffix}.txt", title="Shared draft", status="draft",
        extra={"shared": True}, created_by_user_id=ed1,
    )

    with pytest.raises(HTTPException) as de1:
        delete_deliverable(d_other["deliverable_id"], ctx=_ctx(ed1), db=db)
    assert de1.value.status_code == 403

    with pytest.raises(HTTPException) as de2:
        delete_deliverable(d_shared["deliverable_id"], ctx=_ctx(ed1), db=db)
    assert de2.value.status_code == 403

    dres = delete_deliverable(d_own["deliverable_id"], ctx=_ctx(ed1), db=db)
    assert dres["success"] is True


def test_parse_expected_version_rejects_floats_empty_if_match_and_conflicts():
    for bad_body, bad_header in ((1.9, None), (None, ""), (None, '""'), (2, '"3"'), (2**31, None)):
        with pytest.raises(HTTPException) as exc:
            parse_expected_version(bad_body, bad_header)
        assert exc.value.status_code == 422


def test_admin_cannot_invite_admin_role(db_session, seed_workspace):
    import asyncio
    from core.workspaces.invitations import invite_member_to_workspace

    ws = seed_workspace()
    with pytest.raises(ValueError, match="Only the workspace owner can invite an admin"):
        asyncio.run(
            invite_member_to_workspace(
                db=db_session,
                workspace_id=str(ws),
                email=f"escalate_{uuid4().hex[:8]}@example.test",
                role="admin",
                inviter_internal_id=1,
                actor_role="admin",
            )
        )


def test_first_for_update_calls_populate_existing_before_lock():
    from services.optimistic_lock import first_for_update

    calls = []

    class _FakeQuery:
        def populate_existing(self):
            calls.append("populate_existing")
            return self

        def with_for_update(self):
            calls.append("with_for_update")
            return self

        def first(self):
            calls.append("first")
            return "row"

    assert first_for_update(_FakeQuery()) == "row"
    assert calls == ["populate_existing", "with_for_update", "first"]


def test_actor_role_helpers_fail_closed(db_session, seed_workspace):
    from api.team import _actor_workspace_role
    from modules.tools.discovery.handlers_members import _driving_actor_role

    ws = seed_workspace()
    # Authenticated caller whose membership is missing must fail closed ("" not None).
    unmapped_ctx = SimpleNamespace(
        auth_type="clerk",
        workspace_id=ws,
        user=SimpleNamespace(id="user_missing", clerk_user_id="user_missing", system_role="user"),
    )
    assert _actor_workspace_role(db_session, unmapped_ctx) == ""
    # Autonomous chat invite without human driver cannot escalate to admin.
    assert _driving_actor_role(db_session, ws, {}, 1) == "admin"
    # Unmapped human driver fails closed ("" not None).
    assert _driving_actor_role(db_session, ws, {"_driving_user_id": 999999}, 999999) == ""


def test_non_admin_actor_roles_rejected_for_role_change_and_invite(db_session, seed_workspace):
    import asyncio
    from core.workspaces.invitations import invite_member_to_workspace

    db = db_session
    ws = seed_workspace()
    suffix = uuid4().hex[:8]
    uid = int(
        db.execute(
            text("INSERT INTO users (email, username, is_active) VALUES (:e, :u, TRUE) RETURNING id"),
            {"e": f"target_{suffix}@example.test", "u": f"target_{suffix}"},
        ).scalar()
    )
    member_row = int(
        db.execute(
            text(
                "INSERT INTO workspace_members (workspace_id, user_id, role, is_active) "
                "VALUES (CAST(:ws AS uuid), :uid, 'editor', TRUE) RETURNING id"
            ),
            {"ws": ws, "uid": uid},
        ).scalar()
    )
    db.flush()

    for bad_actor in ("", "editor", "viewer"):
        with pytest.raises(people.MembershipRefused):
            people.change_member_role(db, ws, member_row, "viewer", actor_role=bad_actor)
        with pytest.raises(ValueError, match="Only workspace owners or admins can invite members"):
            asyncio.run(
                invite_member_to_workspace(
                    db=db,
                    workspace_id=str(ws),
                    email=f"invitee_{bad_actor}_{suffix}@example.test",
                    role="editor",
                    inviter_internal_id=uid,
                    actor_role=bad_actor,
                )
            )


def test_editor_cannot_launder_left_inbox_task_via_planning_data_reset(db_session, seed_workspace):
    from api.board_task_patch import EVER_LEFT_INBOX_KEY, mark_left_inbox, patch_fields
    from api.board_tasks import delete_task
    from core.models.core import BoardTask

    db = db_session
    ws = seed_workspace()
    suffix = uuid4().hex[:8]
    ed = int(
        db.execute(
            text("INSERT INTO users (email, username, is_active) VALUES (:e, :u, TRUE) RETURNING id"),
            {"e": f"launder_{suffix}@example.test", "u": f"launder_{suffix}"},
        ).scalar()
    )
    db.execute(
        text(
            "INSERT INTO workspace_members (workspace_id, user_id, role, is_active) "
            "VALUES (CAST(:ws AS uuid), :uid, 'editor', TRUE)"
        ),
        {"ws": ws, "uid": ed},
    )
    task = BoardTask(
        workspace_id=ws, title="Completed then reset", status="inbox",
        created_by_type="user", created_by_id=str(ed),
        planning_data={"previous_runs": [{"result": "done"}]},
    )
    mark_left_inbox(task)
    db.add(task)
    db.flush()

    # Attempt to wipe server markers by PATCHing planning_data to {} or None.
    patch_fields(task, {"planning_data": {}})
    assert task.planning_data.get(EVER_LEFT_INBOX_KEY) is True
    assert task.planning_data.get("previous_runs") == [{"result": "done"}]
    patch_fields(task, {"planning_data": None})
    assert task.planning_data.get(EVER_LEFT_INBOX_KEY) is True

    ctx = SimpleNamespace(
        user=SimpleNamespace(id=ed, email=None, role="user", system_role="user", clerk_user_id=None),
        workspace_id=ws,
        auth_type="clerk",
    )
    with pytest.raises(HTTPException) as exc:
        delete_task(task.id, ctx=ctx, db=db)
    assert exc.value.status_code == 403


def test_premigration_and_tool_moved_tasks_cannot_be_laundered_for_editor_delete(db_session, seed_workspace):
    import asyncio
    from uuid import UUID

    from api.board_task_patch import EVER_LEFT_INBOX_KEY
    from api.board_tasks import _notify_patch_mentions, _set_status_by_hand, delete_task
    from core.models.core import BoardTask
    from modules.tools.discovery.handlers_board_tasks import update_board_task_status as tool_update_status

    db = db_session
    ws = seed_workspace()
    suffix = uuid4().hex[:8]
    ed = int(
        db.execute(
            text("INSERT INTO users (email, username, is_active) VALUES (:e, :u, TRUE) RETURNING id"),
            {"e": f"premig_{suffix}@example.test", "u": f"premig_{suffix}"},
        ).scalar()
    )
    db.execute(
        text(
            "INSERT INTO workspace_members (workspace_id, user_id, role, is_active) "
            "VALUES (CAST(:ws AS uuid), :uid, 'editor', TRUE)"
        ),
        {"ws": ws, "uid": ed},
    )
    # Pre-migration done task with no _ever_left_inbox marker yet.
    t_premig = BoardTask(
        workspace_id=ws, title="Pre-migration done", status="done",
        created_by_type="user", created_by_id=str(ed), planning_data={},
    )
    # Fresh inbox task moved to blocked via Auto chat tool then returned to inbox.
    t_tool = BoardTask(
        workspace_id=ws, title="Tool moved", status="inbox",
        created_by_type="user", created_by_id=str(ed), planning_data={},
    )
    db.add_all([t_premig, t_tool])
    db.flush()

    _set_status_by_hand(t_premig, "inbox", None, by="operator")
    assert (t_premig.planning_data or {}).get(EVER_LEFT_INBOX_KEY) is True

    res = asyncio.run(tool_update_status(db, UUID(str(ws)), {"task_id": t_tool.id, "status": "blocked", "blocked_reason": "waiting"}))
    assert res["success"] is True
    db.refresh(t_tool)
    assert (t_tool.planning_data or {}).get(EVER_LEFT_INBOX_KEY) is True
    t_tool.status = "inbox"
    t_tool.blocked_at = None
    t_tool.blocked_reason = None
    db.flush()

    ctx = SimpleNamespace(
        user=SimpleNamespace(id=ed, email=None, role="user", system_role="user", clerk_user_id=None),
        workspace_id=ws,
        auth_type="clerk",
    )
    for t in (t_premig, t_tool):
        with pytest.raises(HTTPException) as exc:
            delete_task(t.id, ctx=ctx, db=db)
        assert exc.value.status_code == 403

    # Unchanged description resent on PATCH must not re-trigger @mention notifications.
    sent = []
    import services.board_mentions as bm

    orig = bm.notify_board_mentions
    bm.notify_board_mentions = lambda *a, **kw: sent.append(a) or []
    try:
        _notify_patch_mentions(
            db, ctx, t_premig, {"description": "ping @teammate"}, prev_description="ping @teammate",
        )
        assert sent == []
        _notify_patch_mentions(
            db, ctx, t_premig, {"description": "ping @teammate updated"}, prev_description="ping @teammate",
        )
        assert len(sent) == 1
    finally:
        bm.notify_board_mentions = orig
