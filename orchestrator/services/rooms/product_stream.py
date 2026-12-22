"""The stream an end user's post answers, as a product receives it (PRD-303 §5.4, §5.5).

A person's post answers every frame its agents' turns send (``services.rooms.turns.produce``): their reasoning,
narration, tool calls, usage, memory notices and internal ids among them. A product relays what it receives to its
end users, so its stream carries only what is needed to show a reply being written (``shown_to_a_product``), each a
line of the same data-stream protocol, for each agent in turn:

* its turn starting: ``d:{"type": "room-turn", "data": {"agentId": <public id>, "agentName", "replyTo"}}``, where
  the people's stream names the agent by its internal id;
* its reply's text as it arrives: ``0:"<text>"``;
* text it showed that is not the reply (narration before a tool call, or a draft the retry replaced), to take off
  the screen: ``d:{"type": "room-turn-withdraw", "data": {"agentId": <public id>, "text": <exact text>}}``; the
  product removes the last exact occurrence of ``text`` from that agent's reply as shown (the rule the web app
  follows for the people's ``narration`` frame);
* a refusal or a failure: ``e:{"message": PRODUCT_TURN_ERROR, "code"?}``, one fixed sentence, ``code`` kept only
  when it is one of ``PUBLIC_ERROR_CODES`` (a busy room's comes between turns). What went wrong goes to the log:
  an error's words may name a provider, a model or an internal id;
* its turn ending: ``d:{"type": "room-turn-end", "data": {"agentId": <public id>, "messageId": <id or null>}}``,
  ``messageId`` naming the reply, or the agent's note, it saved (null when it saved neither).

Every other frame is dropped, and a failure of the turns themselves ends the stream with the same fixed error
(``kept_from_a_product``). The people's stream is unchanged.
"""
from __future__ import annotations

import json
import logging
from typing import Any, AsyncIterator, Callable, Mapping, Optional, Tuple

from consumers.chatbot.turn_errors import (
    CODE_MODEL_UNAVAILABLE,
    CODE_PROVIDER_FAILED,
    CODE_RATE_LIMITED,
    CODE_TURN_FAILED,
    CODE_TURN_STOPPED,
)
from services.chat_turns import error_frame, is_error_frame
from services.rooms.turns import (
    CODE_AGENT_NOT_IN_ROOM,
    CODE_ASKER_NOT_IN_ROOM,
    CODE_ROOM_BUSY,
    ROOM_TURN_FRAME,
    AgentCall,
    Progress,
    Shown,
)

logger = logging.getLogger(__name__)

ROOM_TURN_END_FRAME = "room-turn-end"
ROOM_TURN_WITHDRAW_FRAME = "room-turn-withdraw"
NARRATION_FRAME = "narration"  # consumers.chatbot.streaming.narration_frame: text shown that is not the reply
PRODUCT_TURN_ERROR = "The agent could not reply this time."
PUBLIC_ERROR_CODES = frozenset({
    CODE_RATE_LIMITED, CODE_MODEL_UNAVAILABLE, CODE_PROVIDER_FAILED, CODE_TURN_FAILED, CODE_TURN_STOPPED,
    CODE_ROOM_BUSY, CODE_AGENT_NOT_IN_ROOM, CODE_ASKER_NOT_IN_ROOM,
})
TEXT_PREFIX = "0"
DATA_PREFIX = "d"
ERROR_PREFIX = "e"


def _data_line(kind: str, data: Mapping[str, Any]) -> str:
    return f"d:{json.dumps({'type': kind, 'data': dict(data)})}\n"


def _parsed(line: str) -> Tuple[str, Any]:
    """A line's prefix and its JSON payload; ``("", None)`` for a line that is not one."""
    prefix, colon, payload = line.partition(":")
    if not colon:
        return "", None
    try:
        return prefix, json.loads(payload)
    except ValueError:
        return "", None


def _error_line(payload: Any) -> str:
    """The fixed error a product receives for an ``e:`` line; the line's own words go to the log only."""
    detail = payload if isinstance(payload, Mapping) else {}
    code = detail.get("code")
    if detail.get("message") != PRODUCT_TURN_ERROR:
        logger.info("[product_stream] a turn's error, shown to a product as fixed text: code=%s message=%s",
                    code, detail.get("message"))
    return error_frame(PRODUCT_TURN_ERROR, code if code in PUBLIC_ERROR_CODES else None)


def _withdraw_line(payload: Mapping[str, Any], public_id: Optional[str]) -> str:
    """A narration frame as the product's withdraw frame: the exact text to take off the screen; "" for none."""
    data = payload.get("data") if isinstance(payload.get("data"), Mapping) else {}
    text = data.get("text")
    if not isinstance(text, str) or not text:
        return ""
    return _data_line(ROOM_TURN_WITHDRAW_FRAME, {"agentId": public_id, "text": text})


def _shown_line(line: str, call: AgentCall, public_id: Optional[str]) -> str:
    """``line`` as a product receives it; "" when it is not shown."""
    prefix, payload = _parsed(line)
    if prefix == TEXT_PREFIX and isinstance(payload, str):
        return line + "\n"
    if prefix == ERROR_PREFIX:
        return _error_line(payload)
    if prefix != DATA_PREFIX or not isinstance(payload, Mapping):
        return ""
    if payload.get("type") == NARRATION_FRAME:
        return _withdraw_line(payload, public_id)
    if payload.get("type") == ROOM_TURN_FRAME:
        data = payload.get("data") if isinstance(payload.get("data"), Mapping) else {}
        return _data_line(ROOM_TURN_FRAME, {"agentId": public_id, "agentName": call.name,
                                            "replyTo": data.get("replyTo")})
    return ""


def shown_to_a_product(progress: Progress, public_ids: Mapping[int, Optional[str]]) -> Shown:
    """What each agent's frames become on a product's stream (``turns.produce``'s ``shown``): the lines above,
    then its turn's end, read once its frames are through (its reply or note is saved by then)."""
    async def _shown(call: AgentCall, frames: AsyncIterator[str]) -> AsyncIterator[str]:
        public_id = public_ids.get(call.agent_id)
        async for chunk in frames:
            for line in str(chunk).splitlines():
                shown = _shown_line(line, call, public_id)
                if shown:
                    yield shown
        yield _data_line(ROOM_TURN_END_FRAME, {"agentId": public_id,
                                               "messageId": progress.saved.get(call.agent_id)})
    return _shown


async def kept_from_a_product(frames: AsyncIterator[str]) -> AsyncIterator[str]:
    """The whole of a product's stream (``api.rooms_turns.turns_stream``'s ``whole``): every error line as the fixed
    one (a busy room's comes from ``turns.produce`` itself, past ``shown``), and a failure of the turns, which the
    people's stream reports in its own words (``services.chat_turns``), logged and ended with the fixed error."""
    try:
        async for chunk in frames:
            yield _error_line(_parsed(chunk.strip())[1]) if is_error_frame(chunk) else chunk
    except Exception:
        logger.exception("[product_stream] a product's turns failed")
        yield error_frame(PRODUCT_TURN_ERROR, CODE_TURN_FAILED)
    finally:
        close = getattr(frames, "aclose", None)
        if close is not None:
            await close()


def for_a_product(public_ids: Mapping[int, Optional[str]]) -> Callable[[Progress], Shown]:
    """``api.rooms_turns.turns_stream``'s ``shown`` for a product's post: its agents named by ``public_ids``."""
    return lambda progress: shown_to_a_product(progress, public_ids)


__all__ = [
    "PRODUCT_TURN_ERROR", "PUBLIC_ERROR_CODES", "ROOM_TURN_END_FRAME", "ROOM_TURN_WITHDRAW_FRAME",
    "for_a_product", "kept_from_a_product", "shown_to_a_product",
]
