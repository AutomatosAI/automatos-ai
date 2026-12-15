"""Reading and posting in a product's room, for its end users, and an agent's post (PRD-303 §5.3 to §5.6, US-C2 to
US-C4).

Routes for a product's backend only, on its server key (``server_key_only``); 404 unless ``ROOMS_ENABLED`` and
``PRODUCTS_ENABLED`` are both on. A room is a product room of the key's own workspace or it does not exist (404).

| Route | Key scope | |
|---|---|---|
| ``GET /api/product-rooms/{room_id}/messages?endUserId=&before=&limit=`` | ``rooms:read`` | a page of messages, read for an end user who is an active member |
| ``POST /api/product-rooms/{room_id}/messages`` | ``rooms:post`` | a message written by an end user who is an active member (201); with agents mentioned, the stream of their turns |
| ``POST /api/product-rooms/{room_id}/agent-posts`` | ``rooms:post`` | an agent member posts once; ``Idempotency-Key`` required (201) |

**Acting for an end user.** Reading and posting each name the end user the call is for (``endUserId``). Each call
checks that they are an active member of the room and that their consent is on record with no erase started; a
call for anyone else is the same 404 as an unknown room (``access.product_room_for_end_user``). A post reads their
consent record again, ``FOR SHARE``, in the transaction that saves it (``product_posts.save_end_user_post``), so an
erase that began since the check refuses it (the same 404) and one that begins meanwhile waits, then removes it.

**A post.** Its mentions name agents by public id and end users by end-user id, each an active member; at most
``ROOM_MAX_MENTIONS_PER_MESSAGE`` agents, each a lean agent that can answer now (422 otherwise, nothing saved). With
no agent mentioned the answer is the saved message; with agents, their turns, one at a time, as a stream
(``api/rooms_turns.turns_stream``), ``X-Room-Message-Id`` naming the saved message. It carries only what shows a
reply being written (``services.rooms.product_stream``): each turn starting (the agent by its public id), its text,
text to take off the screen (narration, a replaced draft), a refusal or failure in one fixed sentence, and its end
with the id of what it saved. The turns run for the end user, as the
key's service user, with no person's authority, and run reads only (``core.security.room_turn``, PRD-303 D4).

**App context.** A post may carry ``appContext`` (a string or a JSON value, up to ``APP_CONTEXT_MAX_CHARS`` once
rendered; 422 past it, before anything is saved). It is added to the system prompt of each turn that post starts,
and is never saved: not in a message, a page of history, the room's field or a trace (which keeps its size).
**An agent in a room answers in front of everyone, so app context for a room turn holds only what every member of
that room may see.** Core cannot check that; the product keeps it.

**A picture** (PRD-310). A post may carry one picture, ``picture: {mediaType, data}`` (JPEG or PNG, base64), and
then its text may be empty. It is checked in code before anything is saved (422 for a bad one, 413 past
``PICTURE_MAX_BYTES``; ``modules.attachments.turn_picture``), and so is every mentioned agent's model (422 "This
agent's model can't read pictures"). Each mentioned agent gets the picture in its own turn; with none mentioned it
goes nowhere. The saved message keeps ``{"type": "picture", "mediaType"}`` in its place, which a page shows as
``{"type": "picture"}``; the bytes are kept nowhere.

**An agent post.** ``{agentId, instruction, appContext?}``: the agent (an active member, by public id; 404
otherwise) runs one turn with no asker, reads only and waits for no one, and posts one reply as itself, its
``source`` naming the key. The instruction is that turn's request, marked as the product's words; it is saved
nowhere. The same ``Idempotency-Key`` with the same body answers the message already posted (``Idempotent-
Replayed: true``) and starts nothing (404 when that message is gone); with a different body, 409. The room runs one
turn at a time: when it cannot be had in time the answer is 503 "busy", nothing is posted and the key is free to
retry. The turn runs on the route's worker thread, so a room has one agent post waiting or running in a process at
most: another for it is "busy" at once (``in_flight.take_agent_post``). A turn that posted nothing (it failed) is
503 too, and the same key runs it again; any other failure frees the key and is raised. The reply's ``source``
carries a marker made from the key and the ``Idempotency-Key`` (``_post_marker``, never shown to a product): a
request that holds the key and finds a reply so marked in the room, within the key's window, answers it as a replay
and runs nothing, so a process that died after the reply was saved and before it was recorded posts it once.
"""
from __future__ import annotations

import logging
import uuid
from datetime import timedelta
from typing import Annotated, Any, Dict, List, Optional

import anyio
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Response, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from api.agent_execute import IDEMPOTENCY_HEADER, IDEMPOTENCY_KEY, IDEMPOTENCY_KEY_MAX, REPLAYED_HEADER
from api.chat_server_key import service_user_for
from api.chat_turn_keys import (
    KEY_WINDOW_HOURS, Replay, claim, done_answer_id, fields_hash, posted_once, record_answer, release,
)
from api.product_rooms import POST_KEY, READ_KEY
from api.product_rooms_models import AgentPostRequest, ProductPostRequest
from api.rooms import MESSAGES_PAGE_DEFAULT, MESSAGES_PAGE_MAX
from api.rooms_common import product_rooms_enabled, refusal
from api.rooms_turns import turns_stream
from core.auth.dependencies import RequestContext
from core.database.database import get_db
from core.models.core import Message
from core.models.end_users import END_USER_ID_MAX, END_USER_ID_PATTERN
from modules.attachments.turn_picture import PictureRefused, checked_picture, picture_marker
from services.board_events import notify_room_event
from services.rooms import reads
from services.rooms.access import ROOM_NOT_FOUND, product_room_for_end_user, product_room_for_key
from services.rooms.in_flight import free_agent_post, take_agent_post
from services.rooms.mentions import MentionRefused
from services.rooms.messages import RoomMessageRefused
from services.rooms.product_posts import (
    AppContextRefused, SeatGone, agent_member, agent_post_plan, agents_read_pictures, answering_agents,
    end_user_turn_plan, internal_mentions, rendered_app_context, save_end_user_post,
)
from services.rooms.product_stream import for_a_product, kept_from_a_product
from services.rooms.product_views import agent_public_ids, messages_page, one_message
from services.rooms.roster import UNNAMED_PERSON
from services.rooms.turn_input import NAME_LIMIT, quoted
from services.rooms.turns import POST_MARKER_KEY, RoomBusy, post_once

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/product-rooms", tags=["Product rooms"], dependencies=[Depends(product_rooms_enabled)])

AGENT_POST = "agent-post"  # the hash's own field: a key's agent post is never the same request as its chat turn
AGENT_NOT_A_MEMBER = "That agent is not a member of this room."
KEY_REQUIRED = f"An agent post needs an {IDEMPOTENCY_HEADER} header: send the same one when you retry."
KEY_MALFORMED = f"{IDEMPOTENCY_HEADER} must be 1 to {IDEMPOTENCY_KEY_MAX} visible ASCII characters"
ROOM_BUSY = "The room is busy: nothing was posted. Try again in a moment with the same Idempotency-Key."
NOT_POSTED = "The agent could not post now: nothing was posted. Try again with the same Idempotency-Key."
MESSAGE_GONE = "That message is no longer in the room."
POST_MARKER_SPACE = uuid.uuid5(uuid.NAMESPACE_URL, "automatos:product-rooms:agent-post")


@router.get("/{room_id}/messages")
def get_messages(
    room_id: str,
    end_user_id: str = Query(..., alias="endUserId", min_length=1, max_length=END_USER_ID_MAX,
                             pattern=END_USER_ID_PATTERN),
    before: Optional[str] = Query(None),
    limit: int = Query(MESSAGES_PAGE_DEFAULT, ge=1, le=MESSAGES_PAGE_MAX),
    ctx: RequestContext = Depends(READ_KEY),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """A page of the room's messages, oldest first, read for ``endUserId``; ``before`` (a message id) pages back."""
    seat = product_room_for_end_user(db, ctx, room_id, end_user_id)
    try:
        return messages_page(db, seat.room, before=before, limit=limit)
    except reads.CursorRefused as refused:
        raise refusal(refused) from None


@router.post("/{room_id}/messages", status_code=status.HTTP_201_CREATED, response_model=None)
def post_message(
    room_id: str,
    body: ProductPostRequest,
    ctx: RequestContext = Depends(POST_KEY),
    db: Session = Depends(get_db),
) -> Any:
    """Save a message written by ``endUserId``. With no agent mentioned: the saved message (201). With agents
    mentioned: their turns, as a stream, each given the post's app context in its prompt only."""
    seat = product_room_for_end_user(db, ctx, room_id, body.endUserId)
    try:
        app_context = rendered_app_context(body.appContext)
        picture = checked_picture(body.picture, sender=quoted(seat.member.display_name, NAME_LIMIT, UNNAMED_PERSON))
        mentions = internal_mentions(db, seat.room, body.mention_list())
        agents = answering_agents(db, seat.room, mentions)
        if picture is not None:
            agents_read_pictures(db, seat.room, agents)
        runs_as = service_user_for(db, ctx.api_key_id) if agents else None
        saved = save_end_user_post(db, seat, _marked(body.message_parts(), picture), mentions, body.replyTo)
    except (AppContextRefused, MentionRefused, RoomMessageRefused) as refused:
        raise refusal(refused) from None
    except PictureRefused as refused:  # its words name no byte of the picture
        raise HTTPException(status_code=refused.status_code, detail=str(refused)) from None
    except SeatGone:  # their erase began since the seat was checked: the same 404 as for anyone not seated
        db.rollback()
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=ROOM_NOT_FOUND) from None
    notify_room_event(db, workspace_id=seat.room.workspace_id, chat_id=seat.room.id, message_id=saved.id)
    db.commit()
    if not agents:
        return one_message(db, saved)
    plan = end_user_turn_plan(db, seat, saved, agents, runs_as_user_id=runs_as, app_context=app_context,
                              picture=picture)
    shown = for_a_product(agent_public_ids(db, agents))
    db.rollback()  # the turns open their own session; this one's transaction ends here (api/rooms.py)
    return turns_stream(plan, shown, whole=kept_from_a_product)


def _marked(parts: List[Dict[str, Any]], picture: Any) -> List[Dict[str, Any]]:
    """The post's parts as saved: its text parts, then the picture's marker when it carried one (PRD-310)."""
    return [*parts, picture_marker(picture)] if picture is not None else parts


def _checked_key(raw: Optional[str]) -> str:
    if raw is None:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=KEY_REQUIRED)
    if not IDEMPOTENCY_KEY.fullmatch(raw):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=KEY_MALFORMED)
    return raw


def _request_hash(room_id: Any, body: AgentPostRequest) -> str:
    """What defines an agent post: the room and the whole body."""
    return fields_hash({"kind": AGENT_POST, "roomId": str(room_id), **body.model_dump(mode="json")})


def _post_marker(ctx: RequestContext, key: str) -> str:
    """What marks the reply an agent post saves: a name-based UUID of the server key's id and its
    Idempotency-Key. An identifier, not a secret: it says which request a reply answers, and is never shown to a
    product."""
    return str(uuid.uuid5(POST_MARKER_SPACE, f"{ctx.api_key_id}:{key}"))


def _marked_reply(db: Session, room: Any, marker: str) -> Optional[Any]:
    """The reply a request under this key saved in the room within the key's window, or None: found when its
    process ended after the reply was saved and before it was recorded (its key's row then reads as dead)."""
    return (db.query(Message.id)
            .filter(Message.chat_id == room.id, Message.source[POST_MARKER_KEY].astext == marker,
                    Message.created_at > func.now() - timedelta(hours=KEY_WINDOW_HOURS))
            .order_by(Message.created_at, Message.id)
            .first())


def _the_message(db: Session, message_id: Any) -> Dict[str, Any]:
    """The posted message; 404 when it is gone (its room was deleted since, or no answer is on record)."""
    db.expire_all()  # the turn saved it on a session of its own
    row = db.get(Message, uuid.UUID(str(message_id))) if message_id is not None else None
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=MESSAGE_GONE)
    return one_message(db, row)


def _plan(db: Session, ctx: RequestContext, room: Any, body: AgentPostRequest, marker: str) -> Any:
    """The post's turn, once the agent is a member that can answer now; 404 or 422 otherwise."""
    try:
        agent_id = agent_member(db, room, body.agentId)
        app_context = rendered_app_context(body.appContext)
    except (AppContextRefused, MentionRefused) as refused:
        raise refusal(refused) from None
    if agent_id is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=AGENT_NOT_A_MEMBER)
    return agent_post_plan(db, room, agent_id, api_key_id=ctx.api_key_id,
                           runs_as_user_id=service_user_for(db, ctx.api_key_id), instruction=body.instruction,
                           app_context=app_context, post_marker=marker)


def _busy(db: Session, row_id: Any) -> HTTPException:
    release(db, row_id)
    return HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=ROOM_BUSY)


def _posted(db: Session, ctx: RequestContext, room: Any, body: AgentPostRequest, row_id: Any,
            marker: str) -> Optional[str]:
    """The agent's turn run once under the held key; the id of the reply it posted, or None. A request refused
    before its turn ran, or that failed, frees the key again (``chat_turn_keys.release``). The turn runs on this
    worker thread, so a room has one agent post waiting or running in this process at most
    (``in_flight.take_agent_post``): another is "busy" at once, and holds no thread while the first waits."""
    if not take_agent_post(room.id):
        raise _busy(db, row_id)
    try:
        plan = _plan(db, ctx, room, body, marker)
        db.rollback()  # the turn opens its own session
        return anyio.from_thread.run(post_once, plan)
    except RoomBusy:
        raise _busy(db, row_id) from None
    except HTTPException:
        release(db, row_id)
        raise
    except Exception:  # noqa: BLE001 - logged, the key freed for a retry, and raised on
        logger.exception("[product-rooms] agent post in room %s failed before it posted", room.id)
        db.rollback()
        release(db, row_id)
        raise
    finally:
        free_agent_post(room.id)


@router.post("/{room_id}/agent-posts", status_code=status.HTTP_201_CREATED)
def post_as_agent(
    room_id: str,
    body: AgentPostRequest,
    response: Response,
    idempotency_key: Annotated[Optional[str], Header(alias=IDEMPOTENCY_HEADER)] = None,
    ctx: RequestContext = Depends(POST_KEY),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Ask an agent member to post once; the message it posted. A repeat of the same request answers that message
    again and starts nothing."""
    key = _checked_key(idempotency_key)
    room = product_room_for_key(db, ctx, room_id)
    held = claim(db, ctx, key, _request_hash(room.id, body), done=posted_once)
    if isinstance(held, Replay):
        response.headers[REPLAYED_HEADER] = "true"
        return _the_message(db, done_answer_id(db, ctx, key))
    marker = _post_marker(ctx, key)
    earlier = _marked_reply(db, room, marker)
    if earlier is not None:  # posted by a request that died before it recorded the reply: answered, not run again
        record_answer(db, held, room.id, earlier.id)
        response.headers[REPLAYED_HEADER] = "true"
        return _the_message(db, earlier.id)
    saved_id = _posted(db, ctx, room, body, held, marker)
    record_answer(db, held, room.id, saved_id)
    if saved_id is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=NOT_POSTED)
    return _the_message(db, saved_id)


__all__ = ["AGENT_NOT_A_MEMBER", "KEY_MALFORMED", "KEY_REQUIRED", "MESSAGE_GONE", "NOT_POSTED", "ROOM_BUSY", "router"]
