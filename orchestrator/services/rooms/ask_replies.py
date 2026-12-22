"""An agent answers an ask from a turn other than the ask's own (PRD-289 Wave 2, §5.5, US-202).

``answer_ask`` is ``platform_reply_to_ask``'s write: the ask must be addressed to the calling agent (the mark's),
in this room (the mark's), of the chain of the person the turn acts for (the ask's ``root_user_id`` is the mark's
``asker_id``: a turn another member started never answers an ask of someone else's chain, whose ids every member
can see), not yet answered (``waiting`` or ``timed_out``), and the turn must not be the ask's own (there, the
turn's reply is the answer). An ask of another person's chain is answered as an ask that does not exist. In one
transaction: the reply message (the caller's, answering the ask's message), the room's event for it, and the ask
answered (``ask_states.mark_answered``: its audit row, the room's event for the ask's message and, when its asker
does not wait, the asker's follow-up turn queued). The room's row is locked (KEY SHARE) before the ask's row, the
order a room's delete takes them in (``ask_checks.lock_the_room_row``).
"""
from __future__ import annotations

from typing import Any

from core.models.core import Message
from services.board_events import notify_room_event
from services.rooms.ask_checks import lock_the_room_row
from services.rooms.ask_states import ANSWERABLE, locked_ask, mark_answered
from services.rooms.ask_store import AskNotMade
from services.rooms.messages import save_room_message
from services.rooms.one_transaction import HeldOpen

NO_SUCH_ASK = "No ask to you in this room has that id. Nothing was sent."
YOUR_REPLY_IS_THE_ANSWER = "This turn answers that ask: your reply to this turn is the answer. Nothing was sent."
ALREADY_SETTLED = "That ask is already answered or was refused. Nothing was sent."


def _refused(db: Any, said: str) -> AskNotMade:
    db.rollback()  # lets the ask's row lock go
    return AskNotMade(said)


def _same_person(ask: Any, mark: Any) -> bool:
    """Whether the ask belongs to the chain of the person the turn acts for (``ask_store.chain_of``'s test)."""
    if not mark.asker_id:  # PRD-303: a turn an end user asked for is in no person's chain
        return False
    return ask.root_user_id is not None and int(ask.root_user_id) == int(mark.asker_id)


def answer_ask(db: Any, room: Any, mark: Any, ask_id: Any, body: str) -> Message:
    """The calling agent's reply to the ask ``ask_id``, saved with the ask answered (see the module docstring); the
    reply. ``AskNotMade`` (nothing saved) for an ask that is not the caller's in this room and this person's chain,
    the turn's own, or already settled; ``RoomNotSaved`` when its audit row could not be written (nothing saved
    either)."""
    ask = locked_ask(db, ask_id) if lock_the_room_row(db, room.id) else None
    if (ask is None or str(ask.chat_id) != str(room.id) or int(ask.to_agent_id) != int(mark.agent_id)
            or not _same_person(ask, mark)):
        raise _refused(db, NO_SUCH_ASK)
    if str(ask.message_id) == str(mark.message_id):
        raise _refused(db, YOUR_REPLY_IS_THE_ANSWER)
    if ask.state not in ANSWERABLE or ask.reply_message_id is not None:
        raise _refused(db, ALREADY_SETTLED)
    reply = save_room_message(HeldOpen(db), room, [{"type": "text", "text": body}], author_agent_id=int(mark.agent_id),
                              reply_to_message_id=ask.message_id)
    notify_room_event(db, workspace_id=room.workspace_id, chat_id=room.id, message_id=reply.id)
    mark_answered(db, ask, reply)
    db.commit()
    return reply


__all__ = ["ALREADY_SETTLED", "NO_SUCH_ASK", "YOUR_REPLY_IS_THE_ANSWER", "answer_ask"]
