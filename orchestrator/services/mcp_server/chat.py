"""PRD-299 Wave 2, US-203 (section 5.6): ``chat_with_agent``, a server key's chat turn over MCP.

One of the route's scoped tools (``route_tools``), opened by the key scope ``agents:chat``. It is
PRD-274's keyed chat turn, the one ``POST /api/chat`` runs for a server key, and keeps every rule of it
because it runs that same turn: ``api.chat._chat_turn`` with the wrappers ``api.chat_server_key`` puts
on it. There is no second copy of a rule here.

- **What it is sent.** ``agent_id`` (the lean agent's public id), ``message``, and optionally
  ``chat_id``, ``model``, ``end_user_id`` and ``idempotency_key``; any other argument is refused. A
  key's turn has no mission, plan or spoken mode: the turn is built with all three off.
- **Whose turn it is.** The request context the server-key gate built for this request
  (``core.auth.server_key_gate``, kept on the key's caller as ``request_context``): the same function
  builds it for ``POST /api/chat``, from the same key row. So the turn runs as the key's own service
  user, with a lean agent of the key's workspace, a model on the key's list and the agent's, and an end
  user only with their consent on record.
- **A refusal.** Each refusal of the turn (an integer agent id, Auto or any agent that is not lean,
  another workspace's agent, a model off a list, a chat that is not the key's, an end user with no
  consent, a repeat of a running ``idempotency_key``) is answered as a failure in the turn's own words,
  before any message is saved.
- **The answer.** The turn's stream is read to its end, and the answer is the reply as the turn saved it
  (its text parts, ``api.chat_turn_keys.answer_texts``, which an idempotent repeat replays too), with the
  chat's id and the reply's id. An error line in the stream is a failure.
- **How long it waits.** At most ``TURN_WAIT_SECONDS``. Then the tool stops reading, as a client that
  goes away does: the turn goes on to its end (``services.chat_turns.run_detached_turn`` records only
  that its reader left), and its end is recorded under its ``idempotency_key``.
- **Limits.** The route charges each tools/call to the key's requests a minute and checks its tokens a
  minute (``services.key_limits``), the checks the REST gate makes, and this turn's tokens count towards
  the key's minute as its REST turns do (the chats its service user owns). Its arguments are at most
  ``MAX_CHAT_ARGUMENTS_CHARS`` characters of JSON.
- **The key's turn.** The runner runs the tool on the server key's turn; the turn's detached task is
  started while that mark is set, so it carries it, and the chat service keeps it for the turn
  (``a_chat_turns_surface``). The agent may call only what its own tools grant and the key's scopes open.
"""
from __future__ import annotations

import asyncio
import json
import logging
from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import Any, ContextManager, Dict, Mapping, Optional, Tuple
from uuid import UUID

from core.auth.scopes import AGENTS_CHAT
from services.mcp_server.route_tools import RouteTool

logger = logging.getLogger(__name__)

CHAT_TOOL = "chat_with_agent"
# A chat message, with the few short arguments beside it. The REST turn's body may be up to main.py's
# MAX_BODY_SIZE (10 MB); this is well under that and under the route's bound on a write's arguments.
MAX_CHAT_ARGUMENTS_CHARS = 100_000
TURN_WAIT_SECONDS = 90  # how long the tool reads a turn before it answers that the turn is still running
AGENT_ID, MESSAGE, CHAT_ID, MODEL, END_USER_ID, IDEMPOTENCY_KEY = (
    "agent_id", "message", "chat_id", "model", "end_user_id", "idempotency_key")
ARGUMENTS = (AGENT_ID, MESSAGE, CHAT_ID, MODEL, END_USER_ID, IDEMPOTENCY_KEY)
OPTIONAL_TEXT = (CHAT_ID, MODEL, END_USER_ID, IDEMPOTENCY_KEY)
TEXT_FRAME, DATA_FRAME, ERROR_FRAME = "0:", "d:", "e:"  # the AI SDK data stream the chat route answers with
FRAME_PREFIX_CHARS = 2
CHAT_ID_FRAME = "chat-id"
REPLAYED = "true"

ONLY_THESE = f"{CHAT_TOOL} takes only these arguments: {', '.join(ARGUMENTS)}."
NO_MESSAGE = "message must be the text to say to the agent."
NOT_TEXT = "{name} must be text."
NOT_AN_END_USER_ID = ("end_user_id is the product's own id for the person: letters, digits and . _ : @ -, "
                      "up to 128 characters.")
NOT_A_KEYS_CALL = f"{CHAT_TOOL} runs only on a server key's call."
TURN_FAILED = "The agent's turn failed before it answered."
NO_ANSWER = "The agent's turn ended without an answer."
STILL_RUNNING_KEYED = ("The agent's turn{where} is still running. Call {tool} again with the same arguments, "
                       "idempotency_key included, once it has answered: that call reads its answer.")
STILL_RUNNING_UNKEYED = ("The agent's turn{where} is still running, and its answer will be saved there. It was "
                         "sent with no idempotency_key, so this key cannot read that answer back: send one to "
                         "read a long turn's answer later.")

DESCRIPTION = (
    "Chat with a lean agent of this key's workspace, named by its public id, and get its reply. The key "
    "chats as its own service user: chat_id continues a chat this key started. model must be on this key's "
    "model list and the agent's. end_user_id names the person the turn is for (their consent must be on "
    "record). The same idempotency_key runs a turn once and reads its answer again."
)
PROPERTIES: Mapping[str, Any] = {
    AGENT_ID: {"type": "string", "format": "uuid", "description": "The lean agent's public id (a UUID)."},
    MESSAGE: {"type": "string", "description": "What to say to the agent."},
    CHAT_ID: {"type": "string", "description": "A chat_id an earlier answer gave: continue that chat."},
    MODEL: {"type": "string", "description": "A model id on this key's model list and the agent's."},
    END_USER_ID: {"type": "string", "description": "The product's own id for the person the turn is for."},
    IDEMPOTENCY_KEY: {"type": "string", "description": "Runs the turn once; a repeat reads its answer."},
}


class _Refused(Exception):
    """A call the turn refuses; its message is what the key reads."""


@dataclass(frozen=True)
class _Read:
    """What the tool read of a turn's stream."""

    replayed: bool = False
    chat_id: Optional[str] = None
    message_id: Optional[str] = None
    texts: Tuple[str, ...] = ()
    error: Optional[Mapping[str, Any]] = None
    timed_out: bool = False


async def chat_with_agent(arguments: Dict[str, Any], caller: Any) -> Dict[str, Any]:
    """``chat_with_agent``'s run (``RouteTool.run``): the key's chat turn, read to its end, on the key's
    turn. A refusal, an error line and a turn still running are answered as failures."""
    from core.auth.server_key_gate import is_server_key

    ctx = getattr(caller, "request_context", None)
    if not is_server_key(ctx):
        return _failure(NOT_A_KEYS_CALL)
    key = arguments.get(IDEMPOTENCY_KEY)
    try:
        request = chat_request(arguments)
        response = await _started_turn(request, ctx, key)
    except _Refused as refused:
        return _failure(str(refused))
    return await _answer(await _read_to_the_end(response), request, ctx, key)


async def _answer(read: _Read, request: Any, ctx: Any, key: Optional[str]) -> Dict[str, Any]:
    """The tool's answer to a turn it read: its reply, or a failure saying why there is none yet."""
    if read.error is not None:
        return _failure(_error_sentence(read.error))
    if read.timed_out:
        template = STILL_RUNNING_KEYED if key is not None else STILL_RUNNING_UNKEYED
        return _failure(template.format(where=f" in chat {read.chat_id}" if read.chat_id else "", tool=CHAT_TOOL))
    message_id, saved = await asyncio.to_thread(_saved_reply, ctx, read, key)
    if read.chat_id is None or (saved is None and not read.texts):
        return _failure(NO_ANSWER)
    reply = saved if saved is not None else "".join(read.texts)
    return {"success": True, "result": {"chat_id": read.chat_id, "message_id": message_id,
                                        "agent_id": str(request.agentId), "reply": reply}}


def chat_request(arguments: Mapping[str, Any]) -> Any:
    """The turn's ``api.chat_models.ChatRequest`` for these arguments, in no mission, plan or spoken mode;
    ``_Refused`` saying why when they cannot make one. The agent is named as the call names it: the turn
    itself refuses an integer, or an agent that is not a lean one of the key's workspace."""
    from pydantic import ValidationError

    from api.chat_models import ChatRequest

    if set(arguments) - set(ARGUMENTS):
        raise _Refused(ONLY_THESE)
    message = arguments.get(MESSAGE)
    if not isinstance(message, str) or not message.strip():
        raise _Refused(NO_MESSAGE)
    for name in OPTIONAL_TEXT:
        if arguments.get(name) is not None and not isinstance(arguments[name], str):
            raise _Refused(NOT_TEXT.format(name=name))
    try:
        return ChatRequest(message={"content": message}, agentId=arguments.get(AGENT_ID), id=arguments.get(CHAT_ID),
                           model=arguments.get(MODEL), endUserId=arguments.get(END_USER_ID),
                           missionMode=False, planMode=False, spokenMode=False)
    except ValidationError as invalid:
        raise _Refused(_invalid_sentence(invalid)) from None


def _invalid_sentence(invalid: Any) -> str:
    """What the key reads for a request the body's own checks refuse: only the agent's id and the end
    user's id can fail them once the text arguments are text."""
    from api.chat_server_key import NAME_IT_BY_PUBLIC_ID

    fields = {str(error.get("loc", ("",))[0]) for error in invalid.errors()}
    return NOT_AN_END_USER_ID if "endUserId" in fields else NAME_IT_BY_PUBLIC_ID


async def _started_turn(request: Any, ctx: Any, idempotency_key: Optional[str]) -> Any:
    """The chat route's turn for the key (``api.chat._chat_turn``, as ``POST /api/chat`` runs it): its
    streaming response, or ``_Refused`` in the turn's own words. The session is closed off the loop."""
    from fastapi import HTTPException

    from api import chat
    from core.database.database import SessionLocal

    db = SessionLocal()
    try:
        return await chat._chat_turn(request, ctx, db, idempotency_key=idempotency_key)
    except HTTPException as refused:
        logger.info("[mcp-server] %s refused for %s: %s", CHAT_TOOL, ctx.user.id, refused.status_code)
        raise _Refused(str(refused.detail)) from None
    finally:
        # Shielded: a request cancelled here still gives its connection back.
        await asyncio.shield(asyncio.to_thread(db.close))


async def _read_to_the_end(response: Any) -> _Read:
    """Every frame of the turn's response, for at most ``TURN_WAIT_SECONDS``. Past that the reading stops,
    as a client's that goes away does, and the turn goes on to its end."""
    from api.agent_execute import REPLAYED_HEADER

    read = _Read(replayed=response.headers.get(REPLAYED_HEADER) == REPLAYED)
    frames = response.body_iterator
    try:
        async with asyncio.timeout(TURN_WAIT_SECONDS):
            async for chunk in frames:
                read = _taken(read, chunk)
    except TimeoutError:
        logger.info("[mcp-server] %s stopped reading chat %s after %ss", CHAT_TOOL, read.chat_id, TURN_WAIT_SECONDS)
        read = replace(read, timed_out=True)
    finally:
        aclose = getattr(frames, "aclose", None)
        if aclose is not None:
            await aclose()
    return read


def _taken(read: _Read, chunk: Any) -> _Read:
    """``read`` with every frame of ``chunk`` taken in: a new value."""
    text = chunk.decode("utf-8") if isinstance(chunk, bytes) else str(chunk)
    for line in text.splitlines():
        read = _with_frame(read, line)
    return read


def _with_frame(read: _Read, line: str) -> _Read:
    """``read`` with one frame taken in: a text line, the first error line, the first chat-id frame. Any
    other frame (receipts, progress, usage, finish) changes nothing."""
    prefix, body = line[:FRAME_PREFIX_CHARS], line[FRAME_PREFIX_CHARS:]
    if prefix not in (TEXT_FRAME, DATA_FRAME, ERROR_FRAME):
        return read
    try:
        value = json.loads(body)
    except ValueError:
        return read
    if prefix == TEXT_FRAME and isinstance(value, str):
        return replace(read, texts=(*read.texts, value))
    if prefix == ERROR_FRAME and isinstance(value, Mapping) and read.error is None:
        return replace(read, error=dict(value))
    if isinstance(value, Mapping) and value.get("type") == CHAT_ID_FRAME and read.chat_id is None:
        message_id = value.get("messageId")
        return replace(read, chat_id=str(value.get("chatId") or "") or None,
                       message_id=str(message_id) if message_id else None)
    return read


def _error_sentence(error: Mapping[str, Any]) -> str:
    """What the key reads of the turn's error line: the turn's own sentence when it classified the failure
    (it carries a ``code``, ``consumers.chatbot.turn_errors``), else one plain sentence; an unclassified
    line is an exception's text, kept for the backend log."""
    if error.get("code") and isinstance(error.get("message"), str) and error["message"].strip():
        return error["message"]
    logger.warning("[mcp-server] %s: the turn failed with an unclassified error", CHAT_TOOL)
    return TURN_FAILED


def _saved_reply(ctx: Any, read: _Read, idempotency_key: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """The reply's id and its text as the turn saved it, in the key's workspace (threadpool, a session of
    its own). A turn's chat-id frame names the id its reply is saved under; a replayed answer's id is the
    one its idempotency_key's row recorded. ``(None, None)`` when no saved reply is found."""
    from api.chat_turn_keys import answer_texts
    from core.database.database import SessionLocal
    from core.models import Chat, Message

    db = SessionLocal()
    try:
        message_id = read.message_id or (_replayed_answer_id(db, ctx, idempotency_key) if read.replayed else None)
        ids = _as_uuids(message_id, read.chat_id)
        if ids is None:
            return None, None
        parts = (db.query(Message.parts).join(Chat, Chat.id == Message.chat_id)
                 .filter(Message.id == ids[0], Message.chat_id == ids[1], Chat.workspace_id == ctx.workspace_id)
                 .first())
        return (str(ids[0]), "".join(answer_texts(parts[0]))) if parts is not None else (None, None)
    finally:
        db.close()


def _replayed_answer_id(db: Any, ctx: Any, idempotency_key: Optional[str]) -> Optional[Any]:
    """The answer's message id the key's ``idempotency_key`` row recorded (``api.chat_turn_keys``)."""
    from core.models.chat_turn_keys import ChatTurnKey

    if idempotency_key is None:
        return None
    row = (db.query(ChatTurnKey.answer_message_id)
           .filter(ChatTurnKey.workspace_id == ctx.workspace_id, ChatTurnKey.api_key_id == UUID(str(ctx.api_key_id)),
                   ChatTurnKey.idempotency_key == idempotency_key)
           .first())
    return row[0] if row else None


def _as_uuids(message_id: Any, chat_id: Optional[str]) -> Optional[Tuple[UUID, UUID]]:
    """Both ids as UUIDs; None when either is missing or is not one."""
    if not message_id or not chat_id:
        return None
    try:
        return UUID(str(message_id)), UUID(str(chat_id))
    except ValueError:
        return None


def _failure(sentence: str) -> Dict[str, Any]:
    return {"success": False, "error": sentence, "tool": CHAT_TOOL}


def a_chat_turns_surface(widget_mode: bool, scopes: Any, team: Any, agent_lock: Any) -> ContextManager[None]:
    """The surface a chat turn runs on (``StreamingChatService.stream_response_with_agent``): a widget
    turn's own mark, with its key's scopes, team lock and agent lock; on a server key's turn (this tool's:
    the runner set the mark, and the turn's task copied it), the key's mark, left as it is; on any other
    turn, none."""
    from core.security.surface import WIDGET, server_key_turn, turn_surface

    if widget_mode:
        return turn_surface(WIDGET, scopes, team, agent_lock)
    if server_key_turn():
        return nullcontext()
    return turn_surface(None, scopes, team, agent_lock)


CHAT_WITH_AGENT = RouteTool(
    name=CHAT_TOOL, scope=AGENTS_CHAT, description=DESCRIPTION, run=chat_with_agent, properties=PROPERTIES,
    required=(AGENT_ID, MESSAGE), read_only=False, max_arguments_chars=MAX_CHAT_ARGUMENTS_CHARS,
)

__all__ = ["CHAT_TOOL", "CHAT_WITH_AGENT", "MAX_CHAT_ARGUMENTS_CHARS", "TURN_WAIT_SECONDS", "a_chat_turns_surface",
           "chat_request", "chat_with_agent"]
