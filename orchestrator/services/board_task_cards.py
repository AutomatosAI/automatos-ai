"""The tickets of the board's list (``GET /api/v1/tasks``): which rows it reads and how much of each.

A plain list pages by age. The board's own view (``finished_limit``) reads every open ticket, whatever
its age, and only the newest finished ones.

``view=card`` is the light answer a board card is drawn from. It has every field of the full one except:

* ``raw_prompt``, ``review_feedback`` and ``result`` are left out; ``has_result`` says whether the ticket
  has an answer, which ``GET /api/v1/tasks/{id}`` gives in full;
* ``description`` is cut to its first ``CARD_DESCRIPTION_CHARS`` characters;
* ``planning_data`` holds only ``CARD_PLANNING_KEYS``, those of them the ticket has.

The database does the cutting, so the long texts and the ticket's history never leave it. What the
answer works out from them (why a ticket waits in Review, how often it was sent back, the draft a
failed redo keeps) comes from the short stand-ins read here, through the same functions as the full
answer, so both views say the same.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from sqlalchemy import and_, case, func, literal_column
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Query

from core.models.core import BoardTask
from core.services.ticket_reasons import (
    ATTEMPTS_STOPPED_PREFIX, FILE_MISSING_NOTE_PREFIX, NEVER_REPORTED_PREFIX, NOTHING_DONE_NOTE_PREFIX,
    SAYS_NOT_DONE_NOTE_PREFIX,
)

CARD_VIEW = "card"
# A card shows two lines of the description; this fills them at any width a column has.
CARD_DESCRIPTION_CHARS = 300
# What the web's cards read of a ticket's planning data.
CARD_PLANNING_KEYS = ("playbook_id", "recipe_id", "execution_id", "step_progress", "approval_action")
LEFT_OUT_OF_A_CARD = frozenset({"raw_prompt", "review_feedback", "result"})
# The board windows only these; every other ticket is open and always shown.
BOARD_FINISHED = ("done", "cancelled", "closed")

# The columns a card's row does not read whole.
_LONG_COLUMNS = frozenset({"description", "raw_prompt", "result", "review_feedback", "planning_data"})
# The notes in a result that say why its ticket is in Review, in the order ``review_reason`` looks for them.
_RESULT_NOTES = (FILE_MISSING_NOTE_PREFIX, NOTHING_DONE_NOTE_PREFIX, SAYS_NOT_DONE_NOTE_PREFIX)
_FEEDBACK_CHARS = max(len(NEVER_REPORTED_PREFIX), len(ATTEMPTS_STOPPED_PREFIX))
_HAS_TEXT = "text"
_PLANNING = "planning__"
_PREVIOUS_RUNS = f"{_PLANNING}previous_runs"
_BRIEF_AGREED_AT = f"{_PLANNING}brief_agreed_at"
# The ticket's earlier runs without their results, which only a failed ticket with no result of its own
# shows (``kept_draft``). The CASE keeps a value that is no array from ``jsonb_array_elements``.
_PREVIOUS_RUNS_SQL = (
    "(SELECT jsonb_agg(CASE WHEN board_tasks.status = 'failed' AND coalesce(board_tasks.result, '') = '' "
    "  THEN listed.run ELSE listed.run - CAST('result' AS text) END ORDER BY listed.place) "
    "FROM jsonb_array_elements(CASE WHEN jsonb_typeof(board_tasks.planning_data -> 'previous_runs') = 'array' "
    "  THEN board_tasks.planning_data -> 'previous_runs' ELSE CAST('[]' AS jsonb) END) "
    "  WITH ORDINALITY AS listed(run, place) "
    "WHERE jsonb_typeof(listed.run) = 'object')"
)


class _CardTicket(SimpleNamespace):
    """A ticket's row as the card view reads it: a BoardTask's columns, the long ones cut or stood in for.
    Never a BoardTask, so that no session can write the cut texts back."""

    to_dict = BoardTask.to_dict


def read_tickets(query: Query, *, view: Optional[str], limit: int, offset: int,
                 finished_limit: Optional[int]) -> List[Any]:
    """The rows of ``query`` (the workspace's tickets, filtered) that the list answers, newest first. With
    ``finished_limit``: every open ticket, then that many finished ones, and no paging."""
    if not finished_limit:
        return _read(query.order_by(BoardTask.created_at.desc()).offset(offset).limit(limit), view)
    open_tickets = query.filter(~BoardTask.status.in_(BOARD_FINISHED)).order_by(BoardTask.created_at.desc())
    finished = (query.filter(BoardTask.status.in_(BOARD_FINISHED))
                .order_by(func.coalesce(BoardTask.completed_at, BoardTask.updated_at).desc())
                .limit(finished_limit))
    return _read(open_tickets, view) + _read(finished, view)


def as_viewed(served: List[Dict[str, Any]], view: Optional[str]) -> List[Dict[str, Any]]:
    """The served tickets as ``view`` answers them: cards for ``view=card``, else unchanged."""
    return [_card(ticket) for ticket in served] if view == CARD_VIEW else served


def _read(query: Query, view: Optional[str]) -> List[Any]:
    if view != CARD_VIEW:
        return query.all()
    return [_card_ticket(row._asdict()) for row in query.with_entities(*_card_columns()).all()]


def _card_columns() -> List[Any]:
    """Every column of a ticket, each long one replaced by the part of it a card needs."""
    whole = [getattr(BoardTask, c.key) for c in BoardTask.__table__.columns if c.key not in _LONG_COLUMNS]
    planning = [BoardTask.planning_data[key].label(_PLANNING + key) for key in CARD_PLANNING_KEYS]
    return [
        *whole, *planning,
        func.left(BoardTask.description, CARD_DESCRIPTION_CHARS).label("description"),
        func.left(BoardTask.review_feedback, _FEEDBACK_CHARS).label("review_feedback"),
        _result_stand_in().label("result"),
        BoardTask.planning_data[("previous_briefs", -1, "at")].label(_BRIEF_AGREED_AT),
        literal_column(_PREVIOUS_RUNS_SQL, type_=JSONB).label(_PREVIOUS_RUNS),
    ]


def _result_stand_in() -> Any:
    """A few characters that read as the result does: the note that explains a ticket in Review, a word
    for any other text, and an empty, blank or missing result as it is."""
    in_review = BoardTask.status == "review"
    notes = [(and_(in_review, BoardTask.result.contains(note, autoescape=True)), note) for note in _RESULT_NOTES]
    return case(*notes, (BoardTask.result.regexp_match(r"\S"), _HAS_TEXT), else_=func.left(BoardTask.result, 1))


def _card_ticket(columns: Dict[str, Any]) -> _CardTicket:
    """The row's columns as a ticket, its planning data put back together from the parts read."""
    planning = {
        **{key: columns[_PLANNING + key] for key in CARD_PLANNING_KEYS},
        "previous_runs": columns[_PREVIOUS_RUNS],
        "previous_briefs": [{"at": columns[_BRIEF_AGREED_AT]}],
    }
    own = {key: value for key, value in columns.items() if not key.startswith(_PLANNING)}
    return _CardTicket(**own, raw_prompt=None, planning_data=planning)


def _card(ticket: Dict[str, Any]) -> Dict[str, Any]:
    """A ticket served from a ``_CardTicket``, without the stand-ins."""
    planning = {key: ticket["planning_data"][key] for key in CARD_PLANNING_KEYS
                if ticket["planning_data"][key] is not None}
    kept = {key: value for key, value in ticket.items() if key not in LEFT_OUT_OF_A_CARD}
    return {**kept, "planning_data": planning or None, "has_result": bool((ticket["result"] or "").strip())}


__all__ = ["BOARD_FINISHED", "CARD_DESCRIPTION_CHARS", "CARD_PLANNING_KEYS", "CARD_VIEW", "as_viewed", "read_tickets"]
