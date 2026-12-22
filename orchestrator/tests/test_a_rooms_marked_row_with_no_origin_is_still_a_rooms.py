"""A row the server marked as a room's is a room's with no origin chat too (``later_work.kept_rows``).

The list skipped its room check when no row on the page named an origin chat, so a
scheduled task or Watch marked as a room's but with no origin chat was listed to
readers outside the room (the calendar, the analytics snapshot, a tool outside a
room's turn). The mark is read for that page now: the marked row is left out, an
unmarked one is listed as before, and still no read is made (no chat is named).
"""
from __future__ import annotations

from types import SimpleNamespace as NS
from uuid import uuid4


def _row(marked):
    return NS(id=uuid4().hex, origin_chat_id=None, marked=marked)


class _NoReads:
    """A session no read may reach: the page names no chat."""

    def execute(self, *args, **kwargs):
        raise AssertionError("no chat is named, so nothing is read")


def test_a_marked_row_with_no_origin_is_left_out_for_a_reader_outside_its_room():
    from services.rooms.later_work import kept_rows

    room_row, plain_row = _row(True), _row(False)

    kept = kept_rows(_NoReads(), uuid4(), [room_row, plain_row], reader_id=None, marked_of=lambda row: row.marked)

    assert kept == [plain_row]


def test_a_page_with_no_origin_and_no_mark_is_listed_whole():
    from services.rooms.later_work import kept_rows

    rows = [_row(False), _row(False)]

    assert kept_rows(_NoReads(), uuid4(), rows, reader_id=None, marked_of=lambda row: row.marked) == rows
