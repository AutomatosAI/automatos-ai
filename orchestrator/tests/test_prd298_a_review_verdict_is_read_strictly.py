"""PRD-298 US-102 — a review step's verdict is read strictly.

The verdict is the last JSON object in the step's answer that has a ``verdict``
key, in a code fence or not. ``approve``, ``request_changes`` and ``escalate`` are
read with case, spaces and hyphens forgiven. No such object, a fourth value and
broken JSON are all unreadable, and an unreadable verdict is never approve.
"""
from __future__ import annotations

import json

import pytest

from core.playbook_review_gate import UNREADABLE, parse_verdict


def _fenced(obj):
    return f"Here is my review.\n\n```json\n{json.dumps(obj)}\n```"


def _bare(obj):
    return f"Here is my review.\n{json.dumps(obj)}"


@pytest.mark.parametrize("name", ["approve", "request_changes", "escalate"])
@pytest.mark.parametrize("wrap", [_fenced, _bare])
def test_each_verdict_is_read_fenced_or_not(name, wrap):
    assert parse_verdict(wrap({"verdict": name, "feedback": "Point one."})).verdict == name


@pytest.mark.parametrize("said, read", [
    ("REQUEST CHANGES", "request_changes"),
    ("Request-Changes", "request_changes"),
    ("  Approve ", "approve"),
    ("ESCALATE", "escalate"),
    ("request  -  changes", "request_changes"),
])
def test_case_spaces_and_hyphens_are_forgiven(said, read):
    assert parse_verdict(_bare({"verdict": said})).verdict == read


@pytest.mark.parametrize("answer", [
    "The change looks good to me, approve.",                      # no object
    _bare({"verdict": "approved"}),                               # a fourth value
    _bare({"verdict": "lgtm"}),
    _bare({"verdict": 1}),
    '{"verdict": "approve", "feedback": "fine"',                  # broken JSON
    "{'verdict': 'approve'}",                                     # not JSON
    "{verdict: approve}",
    _bare({"result": "approve"}),                                 # an object with no verdict key
    "",
])
def test_anything_else_is_unreadable_and_never_approve(answer):
    read = parse_verdict(answer)
    assert read.verdict == UNREADABLE and not read.readable


def test_the_last_object_with_a_verdict_wins():
    answer = (f"First draft of my view: {json.dumps({'verdict': 'approve'})}\n"
              f"On a second look:\n{json.dumps({'verdict': 'request_changes', 'feedback': 'Add the test.'})}")
    assert parse_verdict(answer).verdict == "request_changes"


def test_a_last_object_with_a_bad_verdict_is_unreadable_even_after_a_good_one():
    answer = f"{json.dumps({'verdict': 'approve'})}\nThen: {json.dumps({'verdict': 'maybe'})}"
    assert parse_verdict(answer).verdict == UNREADABLE


def test_an_object_without_a_verdict_after_the_verdict_does_not_hide_it():
    answer = f"{json.dumps({'verdict': 'escalate'})}\nFor the record: {json.dumps({'files': 3})}"
    assert parse_verdict(answer).verdict == "escalate"


def test_the_feedback_is_the_objects_feedback():
    read = parse_verdict(_fenced({"verdict": "request_changes", "feedback": "1. Add the test.\n2. Rename x."}))
    assert read.feedback == "1. Add the test.\n2. Rename x."


def test_a_list_of_points_is_the_feedback_one_per_line():
    read = parse_verdict(_bare({"verdict": "request_changes", "feedback": ["Add the test.", "Rename x."]}))
    assert read.feedback == "- Add the test.\n- Rename x."


def test_with_no_feedback_the_rest_of_the_answer_is_the_feedback():
    answer = "The import is wrong and the test is missing.\n\n```json\n{\"verdict\": \"request_changes\"}\n```"
    assert parse_verdict(answer).feedback == "The import is wrong and the test is missing."


def test_an_unreadable_answer_keeps_the_whole_answer_for_the_owner():
    assert parse_verdict("  The change looks fine to me.  ").feedback == "The change looks fine to me."
