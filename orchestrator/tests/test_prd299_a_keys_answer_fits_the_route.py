"""PRD-299: a server key's answer is one the route can write whole. No database.

The route writes at most ``MAX_TOOL_RESULT_CHARS`` of an answer and cuts a longer text wherever that
falls. A key's client parses its answer, so a cut answer was JSON no client could read, written as a
success: a board with more open tickets than one reply holds answered ``platform_board_snapshot`` so.

- an answer that fits, and a failure, are returned as they are;
- a long list ends early, as late as fits, and ``shortened`` says how many rows are listed and of how
  many; the longest list is the one shortened, and a second one only when the first is not enough;
- a page that ends early says where the next one starts after the rows it lists, never after rows it
  left out; a count that is not a page's is left as the action gave it;
- an answer with no list to shorten, and a bare list (which can hold no note), are answered as a
  failure that says the call ran and how long its answer was;
- ``runner.run_tool`` answers every call of a key's so.

The board's own part (a key's default, the count of every open ticket, the route end to end) is in
tests/test_prd299_w1_key_reads_tasks.py.
"""
from __future__ import annotations

import asyncio
import json

import pytest

from services.mcp_server import answer_fit, runner
from services.session_tools import MAX_TOOL_RESULT_CHARS
from services.session_tools_rpc import GENERIC_TOOL_FAILURE, render_result

TOOL = "platform_list_things"
MANY = 400
WIDE_TEXT = 15_000


def _rows(count: int, width: int = 120):
    return [{"name": f"row {n}", "title": "t" * width, "status": "blocked"} for n in range(count)]


def _nested(body):
    return {"success": True, "tool": TOOL, "result": body}


def _flat(body):
    return {"success": True, "tool": TOOL, **body}


def _reply(answer):
    return render_result(answer)


def _text(answer) -> str:
    return _reply(answer)["content"][0]["text"]


def test_an_answer_that_fits_and_a_failure_are_returned_as_they_are():
    short, failed = _nested({"rows": _rows(3)}), {"success": False, "error": "no such ticket", "tool": TOOL}
    assert answer_fit.fitted(short) is short and answer_fit.fitted(failed) is failed


def test_unfitted_a_long_answer_is_json_cut_part_way_and_written_as_a_success():
    """Why it is fitted: what the route alone makes of it."""
    reply = _reply(_nested({"rows": _rows(MANY)}))
    assert reply["isError"] is False and len(_text(_nested({"rows": _rows(MANY)}))) > MAX_TOOL_RESULT_CHARS
    with pytest.raises(ValueError):
        json.loads(reply["content"][0]["text"])


@pytest.mark.parametrize("shaped", [_nested, _flat])
def test_a_long_list_ends_early_and_the_answer_says_by_how_much(shaped):
    rows = _rows(MANY)
    reply = _reply(answer_fit.fitted(shaped({"rows": rows, "total": MANY})))
    text = reply["content"][0]["text"]
    answer = json.loads(text)
    listed = answer["shortened"]["lists"]["rows"]
    assert reply["isError"] is False and len(text) <= MAX_TOOL_RESULT_CHARS
    assert listed["of"] == MANY and 1 <= listed["listed"] < MANY
    assert answer["rows"] == rows[:listed["listed"]] and answer["total"] == MANY
    assert answer["shortened"]["note"] == answer_fit.SHORTENED_NOTE
    one_more = shaped({"shortened": answer["shortened"], "rows": rows[:listed["listed"] + 1], "total": MANY})
    assert len(_text(one_more)) > MAX_TOOL_RESULT_CHARS  # as late as fits: one more row would not


def test_the_longest_list_is_the_one_shortened():
    recent, counts = _rows(5), {"blocked": MANY}
    answer = json.loads(_text(answer_fit.fitted(_nested({"recent": recent, "rows": _rows(MANY), "counts": counts}))))
    assert set(answer["shortened"]["lists"]) == {"rows"}
    assert answer["recent"] == recent and answer["counts"] == counts


def test_a_second_list_is_shortened_when_the_first_is_not_enough():
    wide = _rows(3, width=WIDE_TEXT)  # 45,000 characters: over the bound by itself
    text = _text(answer_fit.fitted(_nested({"wide": wide, "rows": _rows(MANY)})))
    answer = json.loads(text)
    assert len(text) <= MAX_TOOL_RESULT_CHARS
    assert answer["shortened"]["lists"] == {"rows": {"listed": 1, "of": MANY}, "wide": {"listed": 2, "of": 3}}
    assert answer["wide"] == wide[:2] and len(answer["rows"]) == 1


def _page(offset: int, total: int, rows):
    """A page as ``board_task_list._envelope`` answers it: ``rows`` from ``offset`` of ``total``."""
    after = offset + len(rows)
    return {"success": True, "tool": TOOL, "total": total, "offset": offset, "limit": len(rows),
            "returned": len(rows), "next_offset": after if after < total else None, "tasks": rows}


@pytest.mark.parametrize("offset, total", [(0, 3 * MANY), (MANY, 2 * MANY)])  # a first page, and a last one
def test_a_page_that_ends_early_says_where_the_next_one_starts(offset, total):
    """Its own ``next_offset`` is after the rows left out (null on the last page): a reader paging on by
    it skipped them. The page reads as the one a smaller limit answers."""
    rows = _rows(MANY)
    answer = json.loads(_text(answer_fit.fitted(_page(offset, total, rows))))
    listed = answer["shortened"]["lists"]["tasks"]["listed"]
    assert 1 <= listed < MANY and answer["tasks"] == rows[:listed]
    assert answer["returned"] == listed and answer["next_offset"] == offset + listed
    assert (answer["total"], answer["offset"], answer["limit"]) == (total, offset, MANY)


def test_a_count_that_is_not_a_pages_is_left_as_the_action_gave_it():
    """What a count beside a list counts is the action's to say (a Mission's tasks, every row there is):
    the note says it may be of the whole list, and no ``next_offset`` is made up for it."""
    answer = json.loads(_text(answer_fit.fitted(_flat({"rows": _rows(MANY), "count": MANY, "returned": 7}))))
    assert answer["shortened"]["lists"]["rows"]["of"] == MANY and len(answer["rows"]) < MANY
    assert answer["count"] == MANY and answer["returned"] == 7 and "next_offset" not in answer
    assert "may be of the whole list" in answer["shortened"]["note"]


def test_a_page_that_would_need_a_second_list_shortened_is_a_failure():
    """One list's rows say where a page sits; with two cut, nothing says which."""
    wide = _rows(3, width=WIDE_TEXT)
    reply = _reply(answer_fit.fitted({**_page(0, MANY, _rows(MANY)), "wide": wide}))
    assert reply["isError"] is True and "The call ran" in reply["content"][0]["text"]


@pytest.mark.parametrize("body", [
    {"content": "x" * (MAX_TOOL_RESULT_CHARS + 1)},
    _rows(MANY),
    {"shortened": "the action's own", "rows": _rows(MANY)},
])
def test_an_answer_no_shortening_fits_is_a_failure_that_says_the_call_ran(body):
    """One long text has no list to shorten, a bare list can hold no note, and an answer with a
    ``shortened`` of its own has no room for one: none of them is cut silently."""
    whole = _nested(body)
    reply = _reply(answer_fit.fitted(whole))
    text = reply["content"][0]["text"]
    assert reply["isError"] is True and GENERIC_TOOL_FAILURE not in text
    assert text == "\n".join((
        answer_fit.TOO_LONG.format(chars=len(_text_uncut(whole)), bound=MAX_TOOL_RESULT_CHARS),
        answer_fit.TOO_LONG_HINT,
    ))
    assert "The call ran" in text and f"{MAX_TOOL_RESULT_CHARS:,}" in text


def _text_uncut(answer) -> str:
    from services.session_tools_rpc import written_text

    return written_text(answer)


def test_every_call_of_a_keys_is_answered_fitted(monkeypatch):
    async def long_answer(tool, arguments, caller):
        return _nested({"rows": _rows(MANY)})

    monkeypatch.setattr(runner, "_run_on_the_keys_turn", long_answer)
    answer = asyncio.run(runner.run_tool(None, {}, None))
    assert json.loads(_text(answer))["shortened"]["lists"]["rows"]["of"] == MANY
