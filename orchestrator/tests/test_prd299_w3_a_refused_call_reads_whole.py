"""PRD-299: the executor's own refusal of a call reaches a session, and a server key's MCP client, whole.

``render_result`` gives a session one fixed sentence in place of any failure text that looks like an
internal fault, and takes a text longer than a short refusal for one. The executor's refusal of a parameter
an action does not take lists every parameter the action does take, so for a large action it is long: it is
read whole, because it tells the caller how to send the call again. Anything else long, and anything that
carries an internal fault's marks, is still replaced.
"""
from __future__ import annotations

from types import SimpleNamespace as NS

from modules.tools.execution.unified_executor import unknown_params_error
from services.session_tools_rpc import GENERIC_TOOL_FAILURE, LONGEST_REFUSAL_CHARS, render_result

ACTION = "platform_a_large_action"
FIELDS = 60


def _large_action():
    props = {f"field_number_{n}": {"type": "string"} for n in range(FIELDS)}
    return NS(parameters={"properties": props, "required": ["field_number_0"]}, misplaced=None)


def _refusal() -> str:
    return unknown_params_error(ACTION, _large_action(), ["targets"], {"field_number_0": "x", "targets": ["a"]})


def _read(error: str) -> str:
    rendered = render_result({"success": False, "error": error})
    assert rendered["isError"] is True
    return rendered["content"][0]["text"]


def test_the_executors_refusal_of_a_parameter_is_read_whole_whatever_its_length():
    refusal = _refusal()
    assert len(refusal) > LONGEST_REFUSAL_CHARS
    assert refusal.startswith(f"'{ACTION}' does not take ['targets'], so nothing was done.")
    assert _read(refusal) == refusal


def test_any_other_long_failure_text_is_still_replaced_by_the_fixed_sentence():
    assert _read("the read failed " * LONGEST_REFUSAL_CHARS) == GENERIC_TOOL_FAILURE


def test_a_refusal_that_carries_an_internal_faults_marks_is_still_replaced():
    assert _read(f"{_refusal()}\nTraceback (most recent call last)") == GENERIC_TOOL_FAILURE


def test_a_short_refusal_is_read_as_it_was_written():
    assert _read("That ticket is not on the board.") == "That ticket is not on the board."
