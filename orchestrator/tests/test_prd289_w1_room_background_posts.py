"""PRD-289 Wave 1 (§5.3 "the background", §5.11, US-109): a scheduled task, a Watch or a Mission posts
into a room as it posts into a chat, as its agent.

Through ``services.chat_messenger`` (``post_background_message`` / ``deliver_background_message``):

* a post into a room is saved by ``save_room_message`` with the agent as author (``author_agent_id``,
  role ``assistant``) and the same ``source`` provenance a chat post carries; the room's event is
  ``notify_room_event`` and never ``notify_chat_event``; no ``auto_message`` notice is sent;
* a room is honoured by its membership, not its creator: a member who is not the creator posts there;
* the post is refused (None, nothing saved) when no agent is named, when the agent is not an active
  member (never added, or removed since), or when the person it acts for is not an active member;
* the room's event is committed with the post (a NOTIFY is sent only on commit);
* a scheduled task acts for the person who scheduled it (``created_by_user_id``): its run's output and
  its "filed" line post into the room while they are a member, and are refused once they have left;
* a personal chat's post is unchanged: no author, ``notify_chat_event`` to its owner, the notice sent.

And each producer names its agent: a Watch's ``owner_agent_id`` (verdicts and the cancelled report),
a scheduled task's agent (its output, the cli lane's queued line, the ticket it filed: the agent that
scheduled it), a click's acting agent, and a Mission's launching agent (``origin_agent_id``, set by the
server beside ``origin_chat_id`` and stripped from a caller's config).

Real Postgres for the messenger (a transaction rolled back at the end); the producers with the
messenger recorded. Not run locally: CI is the first run.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
from sqlalchemy import text

import services.chat_messenger as messenger
from core.models.core import Chat
from core.models.rooms import CHAT_KIND_ROOM, MEMBER_ROLE_OWNER, ROOM_KIND_CHANNEL
from services.chat_messenger import BACKGROUND_LABEL, deliver_background_message, post_background_message
from services.rooms import members

SAID = "Watched it. 8.4/10, passed."


def _person(db, clerk: str) -> int:
    tag = uuid.uuid4().hex[:10]
    return db.execute(text("INSERT INTO users (username, email, is_active, clerk_user_id) "
                           "VALUES (:u, :e, true, :c) RETURNING id"),
                      {"u": f"prd289b-{tag}", "e": f"prd289b-{tag}@example.invalid", "c": clerk}).scalar_one()


def _agent(db, workspace, name: str) -> int:
    return db.execute(text(
        "INSERT INTO agents (name, agent_type, workspace_id, status, configuration) "
        "VALUES (:n, 'custom', CAST(:w AS uuid), 'active', CAST(:c AS jsonb)) RETURNING id"),
        {"n": name, "w": str(workspace), "c": json.dumps({})}).scalar_one()


@pytest.fixture
def heard(monkeypatch):
    """Every chat event, room event and ``auto_message`` notice, recorded instead of sent."""
    import services.board_events as board_events
    import services.notification_events.auto_message as auto_message

    said = NS(chat=[], room=[], notices=[])
    monkeypatch.setattr(board_events, "notify_chat_event", lambda db, **kw: said.chat.append(kw))
    monkeypatch.setattr(board_events, "notify_room_event", lambda db, **kw: said.room.append(kw))
    monkeypatch.setattr(auto_message, "announce", lambda message, source: said.notices.append(message.id))
    return said


@pytest.fixture
def world(db_session, seed_workspace):
    db = db_session
    workspace = uuid.UUID(seed_workspace())
    clerk, colleague_clerk, outsider_clerk = (f"user_{uuid.uuid4().hex[:12]}" for _ in range(3))
    owner, colleague = _person(db, clerk), _person(db, colleague_clerk)
    _person(db, outsider_clerk)  # in the workspace's database, in no room
    agent, stranger = _agent(db, workspace, "Scout"), _agent(db, workspace, "Lurker")
    room = Chat(user_id=owner, workspace_id=workspace, title=f"room-{uuid.uuid4().hex[:8]}", kind=CHAT_KIND_ROOM,
                room_kind=ROOM_KIND_CHANNEL)
    personal = Chat(user_id=owner, workspace_id=workspace, title=f"personal-{uuid.uuid4().hex[:8]}")
    db.add_all([room, personal])
    db.flush()
    members.add_member(db, room, user_id=owner, role=MEMBER_ROLE_OWNER)
    members.add_member(db, room, user_id=colleague)
    members.add_member(db, room, agent_id=agent, added_by_user_id=owner)
    return NS(db=db, workspace=workspace, owner=owner, clerk=clerk, colleague=colleague,
              colleague_clerk=colleague_clerk, outsider_clerk=outsider_clerk, agent=agent, stranger=stranger,
              room=room, personal=personal)


def _post(world, chat, **overrides):
    fields = dict(workspace_id=world.workspace, text=SAID, source={"origin": "watcher", "event": "watch_verdict"},
                  chat_id=str(chat.id), clerk_user_id=world.clerk, link_type="watch", link_id="w-1",
                  author_agent_id=world.agent)
    fields.update(overrides)
    return post_background_message(world.db, **fields)


def _row(db, message_id):
    return db.execute(text("SELECT chat_id, role, parts, source, author_user_id, author_agent_id, mentions "
                           "FROM messages WHERE id = :id"), {"id": message_id}).one()


def _count(db, chat_id) -> int:
    return db.execute(text("SELECT count(*) FROM messages WHERE chat_id = :c"), {"c": chat_id}).scalar_one()


# --------------------------------------------------------------------------- a post into a room


def test_a_post_into_a_room_is_its_agents_and_emits_the_rooms_event(world, heard):
    message = _post(world, world.room)

    row = _row(world.db, message.id)
    assert (row.chat_id, row.role, row.author_agent_id, row.author_user_id) == (
        world.room.id, "assistant", world.agent, None)
    assert row.parts == [{"type": "text", "text": SAID}]
    assert row.source == {"label": BACKGROUND_LABEL, "origin": "watcher", "event": "watch_verdict",
                          "link_type": "watch", "link_id": "w-1"}
    assert heard.room == [{"workspace_id": world.workspace, "chat_id": world.room.id, "message_id": message.id}]
    assert heard.chat == []


def test_a_rooms_post_sends_no_notice(world, heard):
    message = deliver_background_message(
        world.db, workspace_id=world.workspace, text=SAID, source={"origin": "scheduled_task"},
        chat_id=str(world.room.id), link_type="scheduled_task", link_id="7", author_agent_id=world.agent)

    assert message is not None and message.author_agent_id == world.agent
    assert heard.notices == []


def test_a_member_who_did_not_create_the_room_has_their_watch_post_there(world, heard):
    message = _post(world, world.room, clerk_user_id=world.colleague_clerk)

    assert message is not None and _row(world.db, message.id).chat_id == world.room.id
    auto_threads = world.db.execute(text("SELECT count(*) FROM chats WHERE user_id = :u AND kind = 'auto'"),
                                    {"u": world.colleague}).scalar_one()
    assert auto_threads == 0


def test_a_scheduled_tasks_post_with_no_person_needs_only_its_agent(world, heard):
    message = _post(world, world.room, clerk_user_id=None, source={"origin": "scheduled_task"})

    assert message is not None and message.author_agent_id == world.agent


@pytest.mark.parametrize("case", ["no agent", "an agent that is no member", "an agent removed since",
                                  "a person who is no member", "a person who left"])
def test_a_post_the_room_refuses_saves_nothing(world, heard, case):
    overrides = {
        "no agent": {"author_agent_id": None},
        "an agent that is no member": {"author_agent_id": world.stranger},
        "an agent removed since": {},
        "a person who is no member": {"clerk_user_id": world.outsider_clerk},
        "a person who left": {"clerk_user_id": world.colleague_clerk},
    }[case]
    if case == "an agent removed since":
        members.mark_left(world.db, world.room.id, agent_id=world.agent)
    if case == "a person who left":
        members.mark_left(world.db, world.room.id, user_id=world.colleague)

    assert _post(world, world.room, **overrides) is None
    assert deliver_background_message(world.db, **{
        "workspace_id": world.workspace, "text": SAID, "source": {"origin": "watcher"}, "chat_id": str(world.room.id),
        "clerk_user_id": world.clerk, "author_agent_id": world.agent, **overrides}) is None
    assert _count(world.db, world.room.id) == 0
    assert (heard.room, heard.chat, heard.notices) == ([], [], [])


def test_a_rooms_post_commits_after_its_event(world, monkeypatch):
    import services.board_events as board_events

    order = []
    monkeypatch.setattr(board_events, "notify_room_event", lambda db, **kw: order.append(("event", kw["chat_id"])))
    commit = world.db.commit
    monkeypatch.setattr(world.db, "commit", lambda: (order.append(("commit", None)), commit())[1])

    message = _post(world, world.room)

    assert message is not None
    assert order[-2:] == [("event", world.room.id), ("commit", None)]


def _scheduled(world, by_clerk):
    return NS(id=7, workspace_id=world.workspace, target_agent_id=world.agent, created_by_agent_id=world.agent,
              description="the weekly digest", origin_chat_id=world.room.id, created_by_user_id=by_clerk)


def _ran(world, task, monkeypatch):
    import modules.agents.factory.agent_factory as factory_mod
    from services.scheduled_task_service import ScheduledTaskService

    class _Factory:
        def __init__(self, db_session):
            pass

        async def execute_with_prompt(self, **kwargs):
            return {"result": "Here is the weekly digest."}

    monkeypatch.setattr(factory_mod, "AgentFactory", _Factory)
    asyncio.run(ScheduledTaskService._deliver(world.db, task, task.id))


def test_a_scheduled_task_posts_into_the_room_while_its_scheduler_is_a_member(world, heard, monkeypatch):
    _ran(world, _scheduled(world, world.colleague_clerk), monkeypatch)

    assert _count(world.db, world.room.id) == 1


def test_a_scheduled_task_whose_scheduler_left_the_room_posts_nothing(world, heard, monkeypatch):
    from services.scheduled_task_steps import tell_the_chat

    members.mark_left(world.db, world.room.id, user_id=world.colleague)
    task = _scheduled(world, world.colleague_clerk)

    _ran(world, task, monkeypatch)
    tell_the_chat(world.db, task, NS(id=88, number=None, title="Send the report"))

    assert _count(world.db, world.room.id) == 0
    assert heard.room == []


# --------------------------------------------------------------------------- a personal chat


def test_a_personal_chats_post_is_unchanged(world, heard):
    message = deliver_background_message(
        world.db, workspace_id=world.workspace, text=SAID, source={"origin": "watcher", "event": "watch_verdict"},
        chat_id=str(world.personal.id), clerk_user_id=world.clerk, link_type="watch", link_id="w-1",
        author_agent_id=world.agent)

    row = _row(world.db, message.id)
    assert (row.chat_id, row.role, row.author_agent_id, row.author_user_id, row.mentions) == (
        world.personal.id, "assistant", None, None, None)
    assert row.source == {"label": BACKGROUND_LABEL, "origin": "watcher", "event": "watch_verdict",
                          "link_type": "watch", "link_id": "w-1"}
    assert heard.chat == [{"workspace_id": world.workspace, "chat_id": str(world.personal.id), "user_id": world.owner}]
    assert heard.room == [] and heard.notices == [message.id]


# --------------------------------------------------------------------------- the producers name their agent


@pytest.fixture
def delivered(monkeypatch):
    calls = []
    monkeypatch.setattr(messenger, "deliver_background_message", lambda db, **kw: calls.append(kw))
    return calls


def test_a_watch_posts_as_its_agent(monkeypatch, delivered):
    from core.services.notification_dispatcher import NotificationDispatcher
    from services.watch_notifications import dispatch_watch_notification

    async def _dispatch(self, **kwargs):
        return {}

    monkeypatch.setattr(NotificationDispatcher, "dispatch", _dispatch)
    watch = NS(id=uuid.uuid4(), workspace_id=uuid.uuid4(), created_by=None, origin_chat_id=uuid.uuid4(),
               owner_agent_id=31, title="Watch: the report")
    db = MagicMock()
    db.query.return_value.filter.return_value.first.return_value = None

    assert asyncio.run(dispatch_watch_notification(db, watch, event_type="watch_verdict", title="t", message="m"))
    assert [call["author_agent_id"] for call in delivered] == [31]


def test_a_watchs_cancelled_report_posts_as_its_agent(delivered):
    from services.watch_service import _say_cancelled_in_chat

    watch = NS(id=uuid.uuid4(), workspace_id=uuid.uuid4(), created_by=None, origin_chat_id=uuid.uuid4(),
               owner_agent_id=31, title="Watch: the report")
    _say_cancelled_in_chat(MagicMock(), watch, "mission", str(uuid.uuid4()), "stopped by its owner")

    assert [call["author_agent_id"] for call in delivered] == [31]


def test_a_scheduled_tasks_output_posts_as_the_agent_that_ran_it(monkeypatch, delivered):
    import modules.agents.factory.agent_factory as factory_mod
    from services.scheduled_task_service import ScheduledTaskService

    class _Factory:
        def __init__(self, db_session):
            pass

        async def execute_with_prompt(self, **kwargs):
            return {"result": "Here is the weekly digest."}

    monkeypatch.setattr(factory_mod, "AgentFactory", _Factory)
    asyncio.run(ScheduledTaskService._trigger_agent_chat(
        workspace_id=str(uuid.uuid4()), agent_id=42, message="[Scheduled task 7] digest", db=MagicMock(),
        origin_chat_id=str(uuid.uuid4()), task_id=7))

    assert [call["author_agent_id"] for call in delivered] == [42]


def test_a_filed_ticket_is_said_by_the_agent_that_scheduled_it(delivered):
    from services.scheduled_task_steps import tell_the_chat

    task = NS(workspace_id=uuid.uuid4(), origin_chat_id=uuid.uuid4(), created_by_agent_id=17, target_agent_id=None)
    tell_the_chat(MagicMock(), task, NS(id=88, number=None, title="Send the report"))

    assert [call["author_agent_id"] for call in delivered] == [17]
    assert [call["clerk_user_id"] for call in delivered] == [None]  # no person scheduled it


def test_a_clicks_result_is_said_by_its_acting_agent(delivered):
    from services.click_results import CHAT_LANE, said_in_the_chat

    grant = NS(id=5, workspace_id=uuid.uuid4(), agent_id=23, tool_name="platform_create_task", question_md=None,
               details={"lane": CHAT_LANE, "conversation_id": str(uuid.uuid4()),
                        "executed_result": {"success": True}, "caller_context": {"user_id": "user_x"}})
    said_in_the_chat(MagicMock(), grant)

    assert [call["author_agent_id"] for call in delivered] == [23]


def test_a_missions_narration_posts_as_the_agent_that_launched_it(delivered):
    from services import coordinator_service as cs

    run = NS(id=uuid.uuid4(), workspace_id=uuid.uuid4(), created_by="user_abc", plan={"tasks": []},
             config={"origin_chat_id": str(uuid.uuid4()), messenger.ORIGIN_AGENT_KEY: 9})
    cs._narrate_mission(MagicMock(), run, "Mission complete: the report", level="run", event="run_completed")

    assert [call["author_agent_id"] for call in delivered] == [9]


def test_a_mission_launched_in_a_turn_records_its_agent_beside_its_chat_and_a_caller_cannot():
    from modules.tools.discovery.handlers_missions import _narration_origin

    chat = str(uuid.uuid4())
    assert _narration_origin({"_origin_chat_id": chat, "_agent_id": 9}) == {
        "origin_chat_id": chat, messenger.ORIGIN_AGENT_KEY: 9}
    assert _narration_origin({"_origin_chat_id": chat}) == {"origin_chat_id": chat}
    assert _narration_origin({"_agent_id": 9}) == {}
    caller = {"origin_chat_id": chat, "chat_id": chat, messenger.ORIGIN_AGENT_KEY: 666, "keep": "yes"}
    assert messenger.strip_caller_narration_origin(caller) == {"keep": "yes"}
