"""A value a step saves again after a review sent the work back is the one the review reads.

Each finished step filed a copy of every value saved so far under its own name, so the review's old copy of the draft
hid the new one: the review read the draft it had just turned down.
"""
from __future__ import annotations

from modules.tools.builtin.scratchpad_tool import handle_scratchpad_write
from tests.helpers_prd298_review_gate import build_then_review, run_gated, said, verdict
from tests.test_prd251w1_generate_tools import _Pad


def test_the_review_reads_the_revised_value(monkeypatch):
    drafts, read = iter(["first draft", "second draft"]), []

    def on_call(kwargs):
        pad = kwargs["scratchpad"]
        if kwargs["step_order"] == 1:
            handle_scratchpad_write(key="draft", value=next(drafts), scratchpad=pad, step_order=1)
        else:
            read.append((pad.get_exports()["draft"], pad.step_exports(2)))

    run = run_gated(monkeypatch, steps=build_then_review(), pad=_Pad, on_call=on_call, outcomes=[
        said("Built it."), said(verdict("request_changes", "Shorter.")), said("Built it again."),
        said(verdict("approve"))])

    assert run.execution.status == "completed"
    assert read == [("first draft", {}), ("second draft", {})]  # and the review holds no copy of its own


def test_of_two_steps_that_saved_the_same_key_the_later_steps_value_is_read():
    """Whatever order the store gives the steps in, and step 10 comes after step 2."""
    pad = _Pad("exec-pad")
    for step_order in (10, 2):
        handle_scratchpad_write(key="draft", value=f"step {step_order}'s", scratchpad=pad, step_order=step_order)
    handle_scratchpad_write(key="outline", value="step 2's", scratchpad=pad, step_order=2)

    assert pad.get_exports() == {"draft": "step 10's", "outline": "step 2's"}
