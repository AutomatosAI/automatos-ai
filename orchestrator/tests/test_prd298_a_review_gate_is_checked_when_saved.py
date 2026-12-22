"""PRD-298 US-101 — a review gate that could not work is refused when the Playbook is saved.

``WorkflowTemplate.validate_steps`` (the API's create and update both call it)
refuses, naming the step and the reason: a gate on a generate_document step; a
``send_back_to`` that is not a whole number, names no step, names this step or a
later one, or names a generate_document step; a ``max_loops`` outside 1-5; any
other key in the gate; a gate on a step whose error_handling is skip. A valid gate
is stored as given. Orders are read as the run reads them: a step Auto added
carries ``step_number`` and no ``order``.
"""
from __future__ import annotations

import pytest
from fastapi import HTTPException

from core.models.core import WorkflowTemplate
from core.playbook_steps import steps_as_written
from tests import test_f277_a_playbook_is_found_by_the_number_the_list_shows as f277

cafe = f277.cafe             # F277's workspace with its playbooks and the Analyst, a fixture

BUILD = {"step_id": "s1", "order": 1, "agent_id": 7, "prompt_template": "Write the change."}
TESTS = {"step_id": "s2", "order": 2, "agent_id": 7, "prompt_template": "Run the tests."}
DOC = {"step_id": "d1", "order": 2, "type": "generate_document", "title": "Report"}


def _review(order=3, **gate):
    return {"step_id": f"s{order}", "order": order, "agent_id": 7, "prompt_template": "Review the change.",
            "review_gate": gate}


def _check(steps):
    return WorkflowTemplate(steps=steps).validate_steps()


def test_a_valid_gate_passes_and_is_kept_as_given():
    steps = [BUILD, TESTS, _review(send_back_to=1, max_loops=3)]
    assert _check(steps) == (True, None)
    assert steps[2]["review_gate"] == {"send_back_to": 1, "max_loops": 3}


def test_max_loops_may_be_left_out():
    assert _check([BUILD, _review(order=2, send_back_to=1)]) == (True, None)


@pytest.mark.parametrize("gate, reason", [
    ({"send_back_to": "1"}, "send_back_to must be a whole number: the order of the earlier step that redoes the work"),
    ({"send_back_to": True}, "send_back_to must be a whole number: the order of the earlier step that redoes the work"),
    ({}, "send_back_to must be a whole number: the order of the earlier step that redoes the work"),
    ({"send_back_to": 9}, "send_back_to 9 names no step of this Playbook"),
    ({"send_back_to": 3}, "send_back_to 3 names this step or a later one; it must name an earlier step"),
    ({"send_back_to": 1, "max_loops": 0}, "max_loops must be a whole number from 1 to 5"),
    ({"send_back_to": 1, "max_loops": 6}, "max_loops must be a whole number from 1 to 5"),
    ({"send_back_to": 1, "max_loops": 2.5}, "max_loops must be a whole number from 1 to 5"),
    ({"send_back_to": 1, "rounds": 2}, "takes only send_back_to and max_loops, not rounds"),
])
def test_a_gate_that_could_not_work_is_refused_naming_the_step_and_why(gate, reason):
    assert _check([BUILD, TESTS, _review(**gate)]) == (False, f"Step 3's review_gate: {reason}.")


def test_a_later_step_is_refused():
    steps = [BUILD, {**_review(order=2), "review_gate": {"send_back_to": 3}}, {**TESTS, "order": 3}]
    assert _check(steps) == (False, "Step 2's review_gate: send_back_to 3 names this step or a later one; "
                                    "it must name an earlier step.")


def test_a_gate_that_is_not_an_object_is_refused():
    ok, message = _check([BUILD, {**_review(order=2), "review_gate": 1}])
    assert not ok and message.startswith("Step 2's review_gate: must be an object")


def test_a_gate_on_a_document_step_is_refused():
    steps = [BUILD, {**DOC, "review_gate": {"send_back_to": 1}}]
    assert _check(steps) == (False, "Step 2's review_gate: a generate_document step cannot review; "
                                    "put the gate on the agent step that does.")


def test_a_gate_that_sends_back_to_a_document_step_is_refused():
    steps = [BUILD, DOC, _review(send_back_to=2)]
    assert _check(steps) == (False, "Step 3's review_gate: send_back_to 2 names a generate_document step; "
                                    "it must name an agent step.")


def test_a_review_step_cannot_be_skipped():
    steps = [BUILD, {**_review(order=2, send_back_to=1), "error_handling": "skip"}]
    assert _check(steps) == (False, "Step 2's review_gate: a review step cannot be skipped: "
                                    "its error_handling must be stop.")


def test_a_null_gate_is_no_gate():
    assert _check([BUILD, {**TESTS, "review_gate": None}]) == (True, None)


def test_steps_auto_added_are_read_by_their_place_as_the_run_reads_them():
    """platform_add_playbook_step writes step_number and no order; the API's update takes them as written."""
    added = [{"step_id": "a1", "step_number": 1, "agent_id": 7, "prompt_template": "Write the change."},
             {"step_id": "a2", "step_number": 2, "agent_id": 7, "prompt_template": "Review the change.",
              "review_gate": {"send_back_to": 1}}]
    assert _check(steps_as_written(added)) == (True, None)
    assert _check(steps_as_written([added[0], {**added[1], "review_gate": {"send_back_to": 2}}]))[0] is False


# ── the API's update and create both refuse it ───────────────────────────────

def _edit(cafe, playbook, steps):
    from api.workflow_recipes import update_workflow_recipe

    return update_workflow_recipe(str(playbook.id), ctx=cafe.ctx, recipe_data={"steps": steps}, db=cafe.db)


def _with_analyst(cafe, *steps):
    return [{**step, "agent_id": cafe.analyst} for step in steps]


def test_the_update_route_refuses_a_gate_that_could_not_work(cafe):
    playbook = f277._playbook(cafe)
    steps = _with_analyst(cafe, BUILD, _review(order=2, send_back_to=2))

    with pytest.raises(HTTPException) as refused:
        _edit(cafe, playbook, steps)

    assert (refused.value.status_code, refused.value.detail) == (
        400, "Invalid steps: Step 2's review_gate: send_back_to 2 names this step or a later one; "
             "it must name an earlier step.")


def test_the_update_route_stores_a_valid_gate_as_given(cafe):
    playbook = f277._playbook(cafe)

    _edit(cafe, playbook, _with_analyst(cafe, BUILD, _review(order=2, send_back_to=1, max_loops=4)))

    cafe.db.refresh(playbook)
    assert playbook.steps[1]["review_gate"] == {"send_back_to": 1, "max_loops": 4}


def test_the_create_route_refuses_a_gate_that_could_not_work(cafe):
    from api.workflow_recipes import create_workflow_recipe

    steps = _with_analyst(cafe, BUILD, _review(order=2, send_back_to=1, max_loops=9))
    with pytest.raises(HTTPException) as refused:
        create_workflow_recipe(ctx=cafe.ctx, db=cafe.db, recipe_data={
            "template_id": "prd298-refused", "name": "Build and review", "description": "PRD-298",
            "template_definition": {"steps": []}, "steps": steps})

    assert (refused.value.status_code, refused.value.detail) == (
        400, "Invalid steps: Step 2's review_gate: max_loops must be a whole number from 1 to 5.")
