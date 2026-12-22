"""PRD-312 US-312-02 — platform_create_room, server-verified room_id on module records, and parity/claims gates."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session


@pytest.fixture
def db_session(test_engine):
    """Savepoint-joined session so inner db.rollback() on refusal never deassociates the outer transaction."""
    connection = test_engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint")
    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()


def _seed_user(db_session, *, email_prefix: str = "prd312") -> int:
    suffix = uuid4().hex[:8]
    return int(
        db_session.execute(
            text(
                "INSERT INTO users (email, username, clerk_user_id, is_active) "
                "VALUES (:email, :uname, :cid, true) RETURNING id"
            ),
            {
                "email": f"{email_prefix}-{suffix}@example.com",
                "uname": f"{email_prefix}_{suffix}",
                "cid": f"clerk_{email_prefix}_{suffix}",
            },
        ).scalar_one()
    )


def _add_member(db_session, ws_str: str, user_id: int, role: str = "owner") -> None:
    db_session.execute(
        text(
            "INSERT INTO workspace_members (workspace_id, user_id, role, is_active) "
            "VALUES (CAST(:ws AS uuid), :uid, :role, true)"
        ),
        {"ws": ws_str, "uid": user_id, "role": role},
    )
    db_session.flush()


def _seed_board_task(db_session, ws_str: str, *, title: str = "Investigate payments-worker", seq: int = 7) -> int:
    return int(
        db_session.execute(
            text(
                "INSERT INTO board_tasks (workspace_id, title, description, status, workspace_seq) "
                "VALUES (CAST(:ws AS uuid), :title, 'CrashLoopBackOff', 'inbox', :seq) RETURNING id"
            ),
            {"ws": ws_str, "title": title, "seq": seq},
        ).scalar_one()
    )


def _seed_agent(db_session, ws_str: str, *, name: str = "Kube", is_orchestrator: bool = False) -> int:
    from core.models.core import Agent

    ws_uuid = UUID(ws_str)
    row = Agent(
        name=name,
        agent_type="orchestrator" if is_orchestrator else "custom",
        owner_type="workspace",
        owner_id=ws_str,
        workspace_id=ws_uuid,
        slug=f"auto-{ws_str}" if is_orchestrator else f"{name.lower()}-{uuid4().hex[:6]}",
        is_system_agent=is_orchestrator,
        status="active",
    )
    db_session.add(row)
    db_session.flush()
    return int(row.id)


class TestCreateRoomActionAndGates:
    """US-312-02: platform_create_room RBAC, linking, input validation, and security gates."""

    def test_parity_lists_and_availability_gate(self, monkeypatch):
        from config import config
        from core.security.server_key_excluded import A_PERSON_ONLY, EXCLUDED
        from modules.tools.discovery.actions_rooms import rooms_action_available
        from modules.tools.discovery.driver_aware_actions import DRIVER_AWARE_ACTIONS
        from modules.tools.discovery.question_turns import REFUSED_ON_A_QUESTION
        from modules.tools.discovery.room_reads import STARTS_WORK_ELSEWHERE

        assert EXCLUDED["platform_create_room"] == A_PERSON_ONLY
        assert "platform_create_room" in DRIVER_AWARE_ACTIONS
        assert "platform_create_room" in STARTS_WORK_ELSEWHERE
        assert "platform_create_room" in REFUSED_ON_A_QUESTION

        monkeypatch.setattr(config, "ROOMS_ENABLED", False)
        assert rooms_action_available() is False
        monkeypatch.setattr(config, "ROOMS_ENABLED", True)
        assert rooms_action_available() is True

    @pytest.mark.parametrize("edition", ["saas", "local"])
    def test_refuses_headless_in_all_editions_and_blocks_keyed_room_and_end_user_turns(self, monkeypatch, edition):
        from config import config
        from core.security.end_user_turn import EndUser, end_user_turn
        from core.security.room_turn import RoomTurn, room_turn
        from core.security.surface import SERVER_KEY, turn_surface
        from modules.tools.discovery.handlers_rooms import create_room_action
        from modules.tools.execution.owner_reasons import OWNER_REASON

        ws = uuid4()
        monkeypatch.setattr(config, "ROOMS_ENABLED", False)
        off = asyncio.run(create_room_action(MagicMock(), ws, {"title": "War Room", "_driving_user_id": 1}))
        assert off["success"] is False and "switched off" in off[OWNER_REASON]

        monkeypatch.setattr(config, "ROOMS_ENABLED", True)
        monkeypatch.setattr(config, "AUTH_EDITION", edition)
        headless = asyncio.run(create_room_action(MagicMock(), ws, {"title": "War Room"}))
        assert headless["success"] is False and OWNER_REASON in headless

        with turn_surface(SERVER_KEY, ("board:read",), key="sdk:1"):
            keyed = asyncio.run(create_room_action(MagicMock(), ws, {"title": "War Room", "_driving_user_id": 1}))
        assert keyed["success"] is False and OWNER_REASON in keyed

        with room_turn(RoomTurn(room_id="r1", workspace_id=str(ws), asker_id=1)):
            in_room = asyncio.run(create_room_action(MagicMock(), ws, {"title": "War Room", "_driving_user_id": 1}))
        assert in_room["success"] is False and OWNER_REASON in in_room

        with room_turn(RoomTurn(room_id="r1", workspace_id=str(ws), asker_id=None, end_user_record_id="eu-1")):
            eu_room = asyncio.run(create_room_action(MagicMock(), ws, {"title": "War Room", "_driving_user_id": 1}))
        assert eu_room["success"] is False and OWNER_REASON in eu_room

        with end_user_turn(EndUser(record_id="eu-1", workspace_id=str(ws), end_user_id="ext-1")):
            eu_chat = asyncio.run(create_room_action(MagicMock(), ws, {"title": "War Room", "_driving_user_id": 1}))
        assert eu_chat["success"] is False and OWNER_REASON in eu_chat

    def test_executor_strips_spoofed_driving_user_params(self, db_session, seed_workspace, monkeypatch):
        from config import config
        from modules.tools.discovery.platform_executor import PlatformActionExecutor

        monkeypatch.setattr(config, "ROOMS_ENABLED", True)
        monkeypatch.setattr(config, "AUTH_EDITION", "local")
        ws_str = seed_workspace()
        owner_id = _seed_user(db_session, email_prefix="spoof_owner")
        _add_member(db_session, ws_str, owner_id, role="owner")

        executor = PlatformActionExecutor(db=db_session, workspace_id=UUID(ws_str))
        res = asyncio.run(
            executor.execute(
                "platform_create_room",
                {"title": "Spoofed", "_driving_user_id": owner_id, "_driving_super_admin": True},
                caller_context=None,
            )
        )
        assert res["success"] is False

    def test_refuses_viewer_and_invalid_inputs_without_poisoning_session(self, db_session, seed_workspace, monkeypatch):
        from config import config
        from modules.tools.discovery.handlers_rooms import _create_room_sync
        from modules.tools.execution.owner_reasons import OWNER_REASON

        monkeypatch.setattr(config, "ROOMS_ENABLED", True)
        monkeypatch.setattr(config, "AUTH_EDITION", "saas")
        ws_str = seed_workspace()
        viewer_id = _seed_user(db_session, email_prefix="viewer")
        owner_id = _seed_user(db_session, email_prefix="owner_val")
        _add_member(db_session, ws_str, viewer_id, role="viewer")
        _add_member(db_session, ws_str, owner_id, role="owner")

        res = _create_room_sync(db_session, UUID(ws_str), {"title": "Triage", "_driving_user_id": viewer_id})
        assert res["success"] is False
        assert "rooms:create" in res["error"]
        assert "doesn't allow creating rooms" in res[OWNER_REASON]

        # Non-string title / room_kind, overflow agent_ids / link_task_id, oversized agent_ids list.
        for bad in (
            {"title": 123},
            {"title": ["x"]},
            {"title": "Ok", "room_kind": 99},
            {"title": "Ok", "agent_ids": [2**31]},
            {"title": "Ok", "agent_ids": list(range(1, 205))},
            {"title": "Ok", "link_task_id": -5},
            {"title": "Ok", "link_task_id": 0},
            {"title": "Ok", "link_task_id": 999999999999999999},
            {"title": "Ok", "link_task_id": "#999999999999999999"},
        ):
            r = _create_room_sync(db_session, UUID(ws_str), {**bad, "_driving_user_id": owner_id})
            assert r["success"] is False, bad
        # Session must remain healthy (not InFailedSqlTransaction).
        assert db_session.execute(text("SELECT 1")).scalar_one() == 1

    def test_creates_core_room_with_agents_and_auto_and_links_task_with_ticket_label(
        self, db_session, seed_workspace, monkeypatch
    ):
        from config import config
        from core.models.core import BoardTask, Chat
        from modules.tools.discovery.handlers_rooms import _create_room_sync
        from services.rooms.ticket_rooms import linked_room_id_of, linked_task_id_of

        monkeypatch.setattr(config, "ROOMS_ENABLED", True)
        monkeypatch.setattr(config, "AUTH_EDITION", "saas")
        ws_a, ws_b = seed_workspace(), seed_workspace()
        owner_id = _seed_user(db_session, email_prefix="owner")
        other_id = _seed_user(db_session, email_prefix="other")
        _add_member(db_session, ws_a, owner_id, role="owner")
        _add_member(db_session, ws_a, other_id, role="owner")
        _add_member(db_session, ws_b, owner_id, role="owner")

        auto_a = _seed_agent(db_session, ws_a, name="Auto", is_orchestrator=True)
        kube_a = _seed_agent(db_session, ws_a, name="Kube")
        foreign_b = _seed_agent(db_session, ws_b, name="ForeignAgent")

        task_a = _seed_board_task(db_session, ws_a, seq=14)
        task_b = _seed_board_task(db_session, ws_b, seq=99)

        # Cross-workspace task link MUST be refused.
        idor = _create_room_sync(
            db_session,
            UUID(ws_a),
            {"title": "Sneaky Room", "link_task_id": str(task_b), "_driving_user_id": owner_id},
        )
        assert idor["success"] is False and "not found" in idor["error"].lower()

        # Core channel room with agent_ids + include_auto=True MUST actually add workspace agents
        # and refuse/omit cross-workspace agent_ids.
        with_agents = _create_room_sync(
            db_session,
            UUID(ws_a),
            {
                "title": "Payments Triage",
                "room_kind": "channel",
                "agent_ids": [kube_a, foreign_b],
                "include_auto": True,
                "_driving_user_id": owner_id,
            },
        )
        assert with_agents["success"] is True, with_agents
        member_agent_ids = {m["id"] for m in with_agents["members"] if m["type"] == "agent"}
        assert kube_a in member_agent_ids
        assert auto_a in member_agent_ids
        assert foreign_b not in member_agent_ids
        assert any(m["type"] == "user" and m["id"] == owner_id for m in with_agents["members"])

        # Linked room creation by ticket number (#0014) formats ticket label (never raw DB PK).
        linked = _create_room_sync(
            db_session,
            UUID(ws_a),
            {"title": "Incident #14", "link_task_id": "#0014", "_driving_user_id": owner_id},
        )
        assert linked["success"] is True
        assert linked["linked_task_id"] == task_a
        assert linked["already_linked"] is False
        assert "#0014" in linked["message"]
        if task_a != 14:
            assert f"#{task_a}" not in linked["message"]

        room_row = db_session.query(Chat).filter(Chat.id == UUID(linked["room_id"])).first()
        task_row = db_session.query(BoardTask).filter(BoardTask.id == task_a).first()
        assert linked_task_id_of(room_row) == task_a
        assert str(linked_room_id_of(task_row)) == linked["room_id"]

        # Same member calling again gets truthful already_linked message (not "Opened room").
        again = _create_room_sync(
            db_session,
            UUID(ws_a),
            {"title": "Incident #14", "link_task_id": "#0014", "_driving_user_id": owner_id},
        )
        assert again["success"] is True
        assert again["already_linked"] is True
        assert "already linked" in again["message"].lower()
        assert not again["message"].startswith("Opened room")

        # Another workspace member who is NOT a member of the linked room gets TicketAlreadyHasRoom refusal.
        conflict = _create_room_sync(
            db_session,
            UUID(ws_a),
            {"title": "Duplicate", "link_task_id": str(task_a), "_driving_user_id": other_id},
        )
        assert conflict["success"] is False
        assert "already" in conflict["error"].lower()


class TestVerifyRecordRoomIdAndEndToEnd:
    """US-312-02: server-verified room_id for /chat -> module record FIELD_ROOM population."""

    def _target(self, module_id: str = "automatos.war-room", *, has_rooms_socket: bool = False):
        parts = (NS(socket="rooms", form="data"),) if has_rooms_socket else ()
        return NS(
            module_id=module_id,
            state=NS(package=NS(module_id=module_id), manifest=NS(id=module_id, parts=parts), left_out=()),
        )

    def test_verify_record_room_id_security_edges_and_fail_closed_left_out(self, db_session, seed_workspace, monkeypatch):
        from config import config
        from core.models.core import Chat
        from core.models.rooms import CHAT_KIND_ROOM, ROOM_KIND_PRODUCT
        from modules.tools.discovery.handlers_rooms import _create_room_sync
        from services.module_host.records.reach import RecordsProblem
        from services.module_host.records.room_verify import (
            BAD_ROOM_ID,
            ROOMS_OFF,
            ROOM_NOT_FOUND,
            ROOM_TURN_MISMATCH,
            verify_record_room_id,
        )
        from services.rooms import members as room_members

        monkeypatch.setattr(config, "ROOMS_ENABLED", True)
        monkeypatch.setattr(config, "AUTH_EDITION", "saas")
        ws_a, ws_b = seed_workspace(), seed_workspace()
        alice = _seed_user(db_session, email_prefix="alice")
        bob = _seed_user(db_session, email_prefix="bob")
        _add_member(db_session, ws_a, alice, role="owner")
        _add_member(db_session, ws_a, bob, role="owner")

        created = _create_room_sync(db_session, UUID(ws_a), {"title": "Incident Room", "_driving_user_id": alice})
        assert created["success"] is True
        room_id = created["room_id"]
        target = self._target()

        # 1. Valid member + no declared module room kinds -> succeeds; blank whitespace -> None.
        with patch("services.module_host.records.room_verify.stored_room_kinds", return_value=()):
            assert verify_record_room_id(
                db_session, ws_a, target, user_id=alice, requested_room_id=room_id, current_turn_room_id=None
            ) == room_id
            assert verify_record_room_id(
                db_session, ws_a, target, user_id=alice, requested_room_id="   ", current_turn_room_id=None
            ) is None

        # 2. ROOMS_ENABLED=False -> 403 ROOMS_OFF.
        monkeypatch.setattr(config, "ROOMS_ENABLED", False)
        with pytest.raises(RecordsProblem) as exc_off:
            verify_record_room_id(
                db_session, ws_a, target, user_id=alice, requested_room_id=room_id, current_turn_room_id=None
            )
        assert exc_off.value.message == ROOMS_OFF
        monkeypatch.setattr(config, "ROOMS_ENABLED", True)

        # 3. Cross-workspace IDOR & non-member IDOR -> BOTH return 404 ROOM_NOT_FOUND (no oracle).
        for ws_try, uid_try in ((ws_b, alice), (ws_a, bob)):
            with pytest.raises(RecordsProblem) as exc_nf:
                verify_record_room_id(
                    db_session, ws_try, target, user_id=uid_try, requested_room_id=room_id, current_turn_room_id=None
                )
            assert exc_nf.value.message == ROOM_NOT_FOUND

        # 4. Non-room chat (kind='user') and ROOM_KIND_PRODUCT are refused as ROOM_NOT_FOUND.
        dm_chat = Chat(user_id=alice, workspace_id=UUID(ws_a), title="DM", kind="user")
        prod_room = Chat(
            user_id=alice, workspace_id=UUID(ws_a), title="Prod", kind=CHAT_KIND_ROOM, room_kind=ROOM_KIND_PRODUCT
        )
        db_session.add_all([dm_chat, prod_room])
        db_session.flush()
        room_members.add_member(db_session, prod_room, user_id=alice, role="owner", added_by_user_id=alice)
        db_session.flush()
        for bad_chat in (dm_chat, prod_room):
            with pytest.raises(RecordsProblem) as exc_bad_chat:
                verify_record_room_id(
                    db_session, ws_a, target, user_id=alice, requested_room_id=str(bad_chat.id), current_turn_room_id=None
                )
            assert exc_bad_chat.value.message == ROOM_NOT_FOUND

        # 5. Fail-closed when module declares a rooms socket whose stored_room_kinds is empty (left_out).
        target_with_socket = self._target(has_rooms_socket=True)
        with patch("services.module_host.records.room_verify.stored_room_kinds", return_value=()):
            with pytest.raises(RecordsProblem) as exc_closed:
                verify_record_room_id(
                    db_session, ws_a, target_with_socket, user_id=alice, requested_room_id=room_id, current_turn_room_id=None
                )
        assert "does not match" in exc_closed.value.message

        # 6. Malformed & non-string room_id -> 422 BAD_ROOM_ID.
        for bad_val in ("not-a-uuid", 123, True, {}, []):
            with pytest.raises(RecordsProblem) as exc_bad:
                verify_record_room_id(
                    db_session, ws_a, target, user_id=alice, requested_room_id=bad_val, current_turn_room_id=None
                )
            assert exc_bad.value.message == BAD_ROOM_ID, bad_val

        # 7. Inside an active room turn (including synthetic non-UUID room id): mismatch -> 403 ROOM_TURN_MISMATCH.
        other_room = str(uuid4())
        assert verify_record_room_id(
            db_session, ws_a, target, user_id=alice, requested_room_id=None, current_turn_room_id=room_id
        ) == room_id
        for turn_rid in (room_id, "r1"):
            with pytest.raises(RecordsProblem) as exc_mismatch:
                verify_record_room_id(
                    db_session, ws_a, target, user_id=alice, requested_room_id=other_room, current_turn_room_id=turn_rid
                )
            assert exc_mismatch.value.message == ROOM_TURN_MISMATCH

    def test_end_to_end_platform_create_module_record_and_built_in_reach_with_room_id(self, test_engine, monkeypatch):
        from config import config
        from core.models.core import Chat
        from core.models.rooms import CHAT_KIND_ROOM, MEMBER_ROLE_OWNER, ROOM_KIND_CHANNEL
        from modules.tools.discovery import handlers_module_records as rec_tools
        from services.module_host import entitlement
        from services.module_host.built_in.tools import ModuleRecordsReach
        from services.module_host.entitlement import ProviderRegistry
        from services.module_host.records import declared as declared_module
        from services.module_host.records.access import Caller
        from services.module_host.records.reach import RecordsProblem
        from services.module_host.records.written import ROOM_CORE_FILLS
        from services.rooms import members as room_members
        from tests import helpers_prd288_w1_modules as h
        from tests import helpers_prd288_w3_page_versions as p
        from tests import helpers_prd290_w1_brings as b
        from tests.test_prd297_w1_room_field import ONE_PAGE, ROOM_DOC

        declared_module.clear_cache()
        monkeypatch.setattr(config, "AUTH_EDITION", "local")
        monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
        monkeypatch.setattr(config, "ROOMS_ENABLED", True)
        monkeypatch.setattr(entitlement, "REGISTRY", ProviderRegistry())

        db, finish = h.savepoint_session(test_engine)
        try:
            ws = h.workspace(db)
            _owner_ctx, owner_pk = h.member(db, ws, "owner")
            _outsider_ctx, outsider_pk = h.member(db, ws, "owner")
            room = Chat(
                user_id=owner_pk, workspace_id=ws, title="Incident Alpha", kind=CHAT_KIND_ROOM, room_kind=ROOM_KIND_CHANNEL
            )
            db.add(room)
            db.flush()
            room_members.add_member(db, room, user_id=owner_pk, role=MEMBER_ROLE_OWNER, added_by_user_id=owner_pk)
            mid = p.install_on(db, ws, owner_pk, records=ROOM_DOC, listed=p.list_page(("title",)), one=ONE_PAGE)
            auto = b.auto(db, ws)
            db.commit()

            said = {"_driving_user_id": owner_pk, "_turn_id": f"turn-{uuid4().hex}", "_agent_id": auto.id}

            # 1. written.py STILL refuses `room` inside `data`.
            in_data = asyncio.run(
                rec_tools.create_module_record(
                    db, ws, {**said, "module_id": mid, "type": "incident", "data": {"title": "Bad", "room": str(room.id)}}
                )
            )
            assert in_data["success"] is False
            assert ROOM_CORE_FILLS.format(name='"room"') in in_data["error"]

            # 2. platform_create_module_record with verified top-level room_id populates FIELD_ROOM outside a room turn.
            ok = asyncio.run(
                rec_tools.create_module_record(
                    db,
                    ws,
                    {**said, "module_id": mid, "type": "incident", "data": {"title": "From /chat"}, "room_id": str(room.id)},
                )
            )
            assert ok["success"] is True, ok
            assert ok[rec_tools.RECORD_DATA_KEY]["data"]["room"] == {"member": True, "title": "Incident Alpha"}

            # 3. ModuleRecordsReach.create(..., room_id=...) populates FIELD_ROOM and refuses non-member room_id.
            reach_owner = ModuleRecordsReach(
                db=db,
                workspace_id=ws,
                module_id=mid,
                caller=Caller(role="owner"),
                user_id=owner_pk,
                super_admin=False,
                agent_id=auto.id,
                agent_name=auto.name,
                room_id=None,
            )
            built_ok = reach_owner.create("incident", {"title": "Via built-in"}, room_id=str(room.id))
            assert built_ok["data"]["room"] == {"member": True, "title": "Incident Alpha"}

            reach_outsider = ModuleRecordsReach(
                db=db,
                workspace_id=ws,
                module_id=mid,
                caller=Caller(role="owner"),
                user_id=outsider_pk,
                super_admin=False,
                agent_id=auto.id,
                agent_name=auto.name,
                room_id=None,
            )
            with pytest.raises(RecordsProblem):
                reach_outsider.create("incident", {"title": "Outsider spoof"}, room_id=str(room.id))
        finally:
            declared_module.clear_cache()
            finish()


class TestClaimsBackedRoomAndLink:
    """US-312-02: 'opened' backed by create_room; 'linked' backed ONLY when newly linked; 'connected' NOT widened."""

    def test_unlinked_linked_and_already_linked_claims(self):
        from consumers.chatbot.claims_backed import unbacked_where
        from consumers.chatbot.receipts import receipt

        r_plain = receipt(
            "platform_create_room",
            {"title": "Payments Triage"},
            {"success": True, "room_id": str(uuid4()), "title": "Payments Triage"},
        )
        assert "linked" not in r_plain["effect"].lower()
        assert unbacked_where("I've opened the Payments Triage room.", [r_plain]) == []
        assert unbacked_where("I've linked ticket #0001 to the room.", [r_plain]) != []

        r_linked = receipt(
            "platform_create_room",
            {"title": "Incident #42", "link_task_id": "#0042"},
            {"success": True, "room_id": str(uuid4()), "title": "Incident #42", "linked_task_id": 42, "already_linked": False},
        )
        assert "linked" in r_linked["effect"].lower()
        assert unbacked_where("I've opened the room and linked ticket #0042.", [r_linked]) == []
        # Linked room MUST NOT widen "connected" claims.
        assert unbacked_where("I've connected your GitHub account.", [r_linked]) != []

        # already_linked=True MUST NOT back "linked", "opened", or "created" for the room.
        r_existing = receipt(
            "platform_create_room",
            {"title": "Incident #42", "link_task_id": "#0042"},
            {"success": True, "room_id": str(uuid4()), "title": "Incident #42", "linked_task_id": 42, "already_linked": True},
        )
        assert "linked" not in r_existing["effect"].lower()
        assert unbacked_where("I've linked ticket #0042 to the room.", [r_existing]) != []
        assert unbacked_where("I've opened the Incident #42 room.", [r_existing]) != []
        assert unbacked_where("I've created the Incident #42 room.", [r_existing]) != []

        # "opened" family is scoped to room sentences so opening non-room things never triggers the not-done line.
        from tests.helpers_receipts_rule import call as rule_call
        from tests.helpers_receipts_rule import line as not_done_line

        for non_room_claim in (
            "I've opened a ticket for this.",
            "I've opened the report.",
            "I've opened an incident in the War Room.",
            "I've opened the ticket with a room link.",
        ):
            assert not_done_line(non_room_claim, rule_call("platform_create_task")) is None, non_room_claim
        # Opening a room without creating/opening a room DOES trigger the not-done line.
        assert not_done_line("I've opened the incident room.", rule_call("platform_create_task")) is not None
        # A Composio app's own open action backs no room.
        r_app = receipt("GITHUB_OPEN_PULL_REQUEST", {}, {"success": True})
        assert unbacked_where("I've opened the room.", [r_app]) != []

        # widget_open_callback_form still backs "I've opened ...".
        r_widget = receipt("widget_open_callback_form", {}, {"success": True})
        assert unbacked_where("I've opened the callback form for you.", [r_widget]) == []

    def test_question_turns_allows_explicit_open_or_spin_up_instruction_beside_how_to(self):
        from modules.tools.discovery.question_turns import asks_how

        assert asks_how("How do I create a room?") is True
        assert asks_how("How do I create a room? Open a room called Payments.") is False
        assert asks_how("How do I create a room? Spin up an incident room for checkout.") is False
