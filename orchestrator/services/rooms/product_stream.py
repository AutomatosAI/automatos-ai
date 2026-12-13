"""The stream an end user's post answers, as a product receives it (PRD-303 §5.4, §5.5).

A person's post answers every frame its agents' turns send (``services.rooms.turns.produce``): their reasoning,
narration, tool calls, usage, memory notices and internal ids among them. A product relays what it receives to its
end users, so its stream carries only what is needed to show a reply being written (``shown_to_a_product``), each a
line of the same data-stream protocol, for each agent in turn:

* its turn starting: ``d:{"type": "room-turn", "data": {"agentId": <public id>, "agentName", "replyTo"}}``, where
  the people's stream names the agent by its internal id;
* its reply's text as it arrives: ``0:"<text>"``;
* a refusal or a failure, in words: ``e:{"message", "code"?}`` (a busy room's comes between turns);
* its turn ending: ``d:{"type": "room-turn-end", "data": {"agentId": <public id>, "messageId": <id or null>}}``,
  ``messageId`` naming the reply, or the agent's note, it saved (null when it saved neither).

Every other frame is dropped. The people's stream is unchanged.
"""
from __future__ import annotations

import json
from typing import Any, AsyncIterator, Callable, Mapping, Optional, Tuple

from services.chat_turns import error_frame
from services.rooms.turns import ROOM_TURN_FRAME, AgentCall, Progress, Shown

ROOM_TURN_END_FRAME = "room-turn-end"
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
    message = payload.get("message") if isinstance(payload, Mapping) else None
    if not isinstance(message, str):
        return ""
    code = payload.get("code")
    return error_frame(message, code if isinstance(code, str) else None)


def _shown_line(line: str, call: AgentCall, public_id: Optional[str]) -> str:
    """``line`` as a product receives it; "" when it is not shown."""
    prefix, payload = _parsed(line)
    if prefix == TEXT_PREFIX and isinstance(payload, str):
        return line + "\n"
    if prefix == ERROR_PREFIX:
        return _error_line(payload)
    if prefix == DATA_PREFIX and isinstance(payload, Mapping) and payload.get("type") == ROOM_TURN_FRAME:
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


def for_a_product(public_ids: Mapping[int, Optional[str]]) -> Callable[[Progress], Shown]:
    """``api.rooms_turns.turns_stream``'s ``shown`` for a product's post: its agents named by ``public_ids``."""
    return lambda progress: shown_to_a_product(progress, public_ids)


__all__ = ["ROOM_TURN_END_FRAME", "for_a_product", "shown_to_a_product"]
