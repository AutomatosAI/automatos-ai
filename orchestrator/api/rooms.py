"""Rooms: chats with people and agents in them (PRD-289 Wave 1, §5.2, US-103, US-104).

Routes for making a room, the caller's rooms, search over them, and a room and its messages. Changing a
room's members, leaving, renaming and deleting are ``api/rooms_members.py``. What each answers is
``services.rooms.views``; the request bodies are ``api/rooms_models.py``.

| Route | Gate | |
|---|---|---|
| ``POST /api/rooms`` | ``rooms:create`` | make a room; the maker is its room owner (201). A module's kind adds its agents; ``leftOut`` names those that did not join, and why (PRD-290 §5.4) |
| ``GET /api/rooms/kinds`` | ``rooms:create`` | the kinds a room can be made of here: core's, then those of the modules on in the workspace (PRD-290 §5.4) |
| ``GET /api/rooms?agent_id=&limit=`` | ``rooms:read`` | the caller's rooms, most recent activity first; with ``agent_id``, those that agent is an active member of (PRD-291) |
| ``GET /api/rooms/search?q=&days=`` | ``rooms:read`` | messages over the caller's rooms only, of the last ``days`` |
| ``GET /api/rooms/asks?agent_id=&limit=&before=`` | ``rooms:read`` | one agent's asks, from the caller's rooms only (PRD-289 W2) |
| ``GET /api/rooms/replies?agent_id=&limit=&before=`` | ``rooms:read`` | one agent's replies, from the caller's rooms only (PRD-291 US-307) |
| ``GET /api/rooms/{room_id}`` | ``rooms:read`` + member | the room, its members, the caller's role, whether they muted it |
| ``GET /api/rooms/{room_id}/messages`` | ``rooms:read`` + member | messages, paged back by ``before`` |
| ``POST /api/rooms/{room_id}/read`` | ``rooms:read`` + member | advance the caller's ``last_read_at`` watermark monotonically |
| ``POST /api/rooms/{room_id}/messages`` | ``rooms:post`` + room owner or member | post (201); mentioned agents answer (a stream, ``api/rooms_turns.py``); mentioned people are pushed |
| ``POST /api/rooms/{room_id}/cancel`` | ``rooms:post`` + the post's asker or the room's owner | stop one post's turns |

Every route: 404 while ``ROOMS_ENABLED`` is off; authenticated by the shared hybrid context and scoped to
the caller's workspace; refused to a server key and a widget key (403 by the gate or ``the_person``, 404
by ``room_for_member``). A room the caller may not open is 404 "Room not found", never 403.

``/search``, ``/asks``, ``/kinds`` and ``/replies`` are declared before ``/{room_id}``: routes match in declaration order, so below it
``/api/rooms/search`` would resolve as ``room_id="search"`` (the ``api/chat.py`` PRD-220 lesson).
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from api.rooms_common import CREATE_ROOMS, POST_IN_ROOMS, READ_ROOMS, refusal, rooms_enabled, the_person
from api.rooms_models import ID_MAX, CancelTurnRequest, CreateRoomRequest, PostMessageRequest
from api.rooms_turns import MESSAGE_ID_HEADER, checked_agents, stop_post, turn_in_flight, turn_plan, turns_stream
from core.auth.dependencies import RequestContext
from core.auth.workspace_permission import require_workspace_permission
from core.database.database import get_db
from core.models.rooms import MEMBER_ROLE_MEMBER, MEMBER_ROLE_OWNER
from core.utils.timestamps import utc_iso
from services.board_events import notify_room_event
from services.notification_events import room_mention
from services.rooms import manage, reads
from services.rooms.kind_rooms import make_room
from services.rooms.kinds import KindRefused, offered_kinds
from services.rooms.access import room_for_member
from services.rooms.ask_views import AskCursorRefused, agent_asks_page
from services.rooms.audit import RoomNotSaved
from services.rooms.eligibility import JoinRefused
from services.rooms.members import MemberRefused, mark_read
from services.rooms.mentions import MentionRefused, room_mentions
from services.rooms.messages import RoomMessageRefused, save_room_message
from services.rooms.reply_views import ReplyCursorRefused, agent_replies_page

router = APIRouter(prefix="/api/rooms", tags=["Rooms"], dependencies=[Depends(rooms_enabled)])

ROOMS_LISTED_DEFAULT = 100
ROOMS_LISTED_MAX = 200
SEARCH_RESULTS_DEFAULT = 20
SEARCH_RESULTS_MAX = 100
SEARCH_WORDS_MAX = 200
SEARCH_DAYS_DEFAULT = 30
SEARCH_DAYS_MAX = 365
MESSAGES_PAGE_DEFAULT = 50
MESSAGES_PAGE_MAX = 100
ASKS_PAGE_DEFAULT = 50
ASKS_PAGE_MAX = 100
REPLIES_PAGE_DEFAULT = 50
REPLIES_PAGE_MAX = 100
NO_WORDS = "Search for at least one word."
# A room's viewers read; its owners and members post (PRD-289 §5.2).
POSTING_ROLES = frozenset({MEMBER_ROLE_OWNER, MEMBER_ROLE_MEMBER})
# The headers a browser on another origin must read (``main.py`` exposes them through CORS): a post's stream
# names the person's saved message by ``MESSAGE_ID_HEADER``.
ROOM_HEADERS = (MESSAGE_ID_HEADER,)
VIEWERS_READ = "A viewer in this room can read it but not post."


@router.post("", status_code=status.HTTP_201_CREATED)
def create_room(
    body: CreateRoomRequest,
    ctx: RequestContext = Depends(require_workspace_permission(CREATE_ROOMS)),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Make a room with its first members; the maker is its room owner. 422 (nothing made) for a member
    who may not join, a room past a limit, or a module's kind whose module is not on. A module's kind adds its
    agents and Auto (PRD-290 §5.4); ``leftOut`` lists, by name and with the reason, those that did not join."""
    creator = the_person(db, ctx)
    members = [manage.NewMember(kind=member.type, id=member.id, role=member.role) for member in body.members]
    try:
        made = make_room(
            db,
            workspace_id=ctx.workspace_id,
            creator_id=creator,
            title=body.title,
            room_kind=body.room_kind,
            members=members,
            agent_ids=body.agent_ids,
            include_auto=body.include_auto,
        )
    except (JoinRefused, MemberRefused, RoomNotSaved, KindRefused) as refused:
        raise refusal(refused) from None
    detail = reads.room_detail(db, made.room, MEMBER_ROLE_OWNER)
    return {**detail, "leftOut": [item.view() for item in made.left_out]}


@router.get("/kinds")
def list_room_kinds(
    ctx: RequestContext = Depends(require_workspace_permission(CREATE_ROOMS)),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """The kinds a room can be made of in this workspace: core's, then those of the modules on in it, each
    ``{name, label, module, auto, agents}`` (``agents``: how many agents the kind names)."""
    the_person(db, ctx)
    return {"kinds": offered_kinds(db, ctx.workspace_id)}


@router.get("")
def list_rooms(
    limit: int = Query(ROOMS_LISTED_DEFAULT, ge=1, le=ROOMS_LISTED_MAX),
    agent_id: Optional[int] = Query(None, gt=0, le=ID_MAX),
    ctx: RequestContext = Depends(require_workspace_permission(READ_ROOMS)),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """The caller's rooms in this workspace, most recent activity first; with ``agent_id``, only those the agent
    is an active member of (PRD-291 §4.3). Never a room the caller is not in."""
    rooms = reads.rooms_of(db, ctx.workspace_id, the_person(db, ctx), limit, agent_id=agent_id)
    return {"rooms": rooms}


@router.get("/search")
def search_rooms(
    q: str = Query(..., min_length=1, max_length=SEARCH_WORDS_MAX),
    limit: int = Query(SEARCH_RESULTS_DEFAULT, ge=1, le=SEARCH_RESULTS_MAX),
    days: int = Query(SEARCH_DAYS_DEFAULT, ge=1, le=SEARCH_DAYS_MAX),
    ctx: RequestContext = Depends(require_workspace_permission(READ_ROOMS)),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Messages holding ``q``, newest first, of the last ``days``, over the rooms the caller is an active
    member of."""
    words = q.strip()
    if not words:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=NO_WORDS)
    return reads.search_messages(db, ctx.workspace_id, the_person(db, ctx), words, limit, days=days)


@router.get("/asks")
def get_agent_asks(
    agent_id: int = Query(..., gt=0, le=ID_MAX),
    before: Optional[str] = Query(None),
    limit: int = Query(ASKS_PAGE_DEFAULT, ge=1, le=ASKS_PAGE_MAX),
    ctx: RequestContext = Depends(require_workspace_permission(READ_ROOMS)),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """One agent's asks, sent and received, newest first, from the rooms of this workspace the caller is an
    active member of, whatever their role; ``before`` (an ask id) pages further back. No ask text."""
    try:
        return agent_asks_page(db, ctx.workspace_id, the_person(db, ctx), agent_id, limit=limit, before=before)
    except AskCursorRefused as refused:
        raise refusal(refused) from None


@router.get("/replies")
def get_agent_replies(
    agent_id: int = Query(..., gt=0, le=ID_MAX),
    before: Optional[str] = Query(None),
    limit: int = Query(REPLIES_PAGE_DEFAULT, ge=1, le=REPLIES_PAGE_MAX),
    ctx: RequestContext = Depends(require_workspace_permission(READ_ROOMS)),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """One agent's replies, newest first, from the rooms of this workspace the caller is an active member of,
    whatever their role; ``before`` (a message id) pages further back. Each with a short excerpt of its text
    (``services.rooms.reply_views``)."""
    try:
        return agent_replies_page(db, ctx.workspace_id, the_person(db, ctx), agent_id, limit=limit, before=before)
    except ReplyCursorRefused as refused:
        raise refusal(refused) from None


@router.get("/{room_id}")
def get_room(
    room_id: str,
    ctx: RequestContext = Depends(require_workspace_permission(READ_ROOMS)),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """The room, its members, the caller's room role, and whether an agent's turn runs in it now."""
    opened = room_for_member(db, ctx, room_id)
    detail = reads.room_detail(db, opened.room, opened.member.role, opened.member.muted)
    return {**detail, "turnInFlight": turn_in_flight(str(opened.room.id))}


@router.get("/{room_id}/messages")
def get_room_messages(
    room_id: str,
    before: Optional[str] = Query(None),
    limit: int = Query(MESSAGES_PAGE_DEFAULT, ge=1, le=MESSAGES_PAGE_MAX),
    ctx: RequestContext = Depends(require_workspace_permission(READ_ROOMS)),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """A page of the room's messages, oldest first; ``before`` (a message id) pages further back."""
    opened = room_for_member(db, ctx, room_id)
    try:
        return reads.messages_page(db, opened.room, before=before, limit=limit)
    except reads.CursorRefused as refused:
        raise refusal(refused) from None


@router.post("/{room_id}/read")
def mark_room_read(
    room_id: str,
    ctx: RequestContext = Depends(require_workspace_permission(READ_ROOMS)),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Advance the caller's read watermark (``last_read_at``) for this room monotonically; 404 for a non-member."""
    opened = room_for_member(db, ctx, room_id)
    read_at = mark_read(db, opened.member)
    db.commit()
    return {"roomId": str(opened.room.id), "lastReadAt": utc_iso(read_at)}


def _poster(db: Session, ctx: RequestContext, room_id: str) -> Any:
    """The room, opened for a member who may post in it; 403 for a room viewer."""
    opened = room_for_member(db, ctx, room_id)
    if opened.member.role not in POSTING_ROLES:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=VIEWERS_READ)
    return opened


@router.post("/{room_id}/messages", status_code=status.HTTP_201_CREATED, response_model=None)
def post_room_message(
    room_id: str,
    body: PostMessageRequest,
    ctx: RequestContext = Depends(require_workspace_permission(POST_IN_ROOMS)),
    db: Session = Depends(get_db),
) -> Any:
    """Post in the room as the caller. With no agent mentioned: the saved message (201). With agents
    mentioned (as data): their turns, as a stream (``api/rooms_turns.py``). A room viewer may not post
    (403); a mention of a non-member, of more agents than allowed or of one that can't answer is refused
    (422), and of any agent by a caller who may not run agents (403): nothing is saved. Each person
    mentioned is pushed after the commit, off the request (``services.notification_events.room_mention``)."""
    opened = _poster(db, ctx, room_id)
    try:
        mentions = room_mentions(db, opened.room, body.mention_list())
        agents = checked_agents(db, ctx, opened.room, mentions)
        saved = save_room_message(db, opened.room, body.message_parts(), author_user_id=opened.member.user_id,
                                  mentions=mentions, reply_to_message_id=body.replyTo)
    except (MentionRefused, RoomMessageRefused) as refused:
        raise refusal(refused) from None
    notify_room_event(db, workspace_id=opened.room.workspace_id, chat_id=opened.room.id, message_id=saved.id)
    db.commit()
    room_mention.announce(workspace_id=opened.room.workspace_id, room_id=opened.room.id, message_id=saved.id,
                          author_user_id=opened.member.user_id, mentions=mentions)
    if not agents:
        return reads.one_message(db, saved)
    plan = turn_plan(db, ctx, opened.room, saved, opened.member.user_id, agents)
    db.rollback()  # the turns open their own session; this one's transaction ends here (api/chat.py F105)
    return turns_stream(plan)


@router.post("/{room_id}/cancel")
def cancel_room_turn(
    room_id: str,
    body: CancelTurnRequest,
    ctx: RequestContext = Depends(require_workspace_permission(POST_IN_ROOMS)),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Stop one post: the agents' turns running for the message ``messageId`` names, and those still to run
    in that post, stop, each leaving its note; another post in the room runs on. Its author or the room's
    owner may stop it (403 for another member, and for a viewer); a message of no post in this room is 404.
    ``cancelled`` is false when nothing of that post is in flight."""
    opened = _poster(db, ctx, room_id)
    return {"cancelled": stop_post(db, opened, body.messageId)}
