"""Auto moves a Playbook step with ``order`` on ``platform_update_playbook_step``.

``order`` is described as the step's new place, but the update only wrote it into
the step's ``order`` key: the step kept its place in the stored list and no other
step was renumbered, so two steps could share an order and which ran first was
left to a stable sort. Now ``order`` is the step's new 0-based place in the order
the steps run (0 puts it first, a place past the end puts it last, as
``list.insert`` reads it, and as ``platform_add_playbook_step`` reads its own
``order``). The steps are stored in that order and renumbered as an add or delete
renumbers them; every review gate stays on its step and keeps naming the step it
named, and a move that would run a gate before that step is refused.
"""
from __future__ import annotations

import asyncio
import copy
from types import SimpleNamespace as NS
from uuid import UUID, uuid4

import pytest

PLAN, WRITE, TEST, REVIEW, SHIP = ("Plan the change.", "Write the change.", "Test the change.",
                                   "Review the change.", "Ship the change.")


def _step(n, prompt, **extra):
    """A step as Auto builds it: a ``step_number`` and no ``order``."""
    return {"step_id": f"s{n}", "step_number": n, "prompt_template": prompt, "agent_id": None,
            "error_handling": "stop", "output_key": None, **extra}


def _ordered(*prompts, orders=None):
    """Steps as Studio or the API saves them: each carries an ``order`` (1, 2, 3... unless given)."""
    orders = orders or list(range(1, len(prompts) + 1))
    return [{**_step(n + 1, prompt), "order": order} for n, (prompt, order) in enumerate(zip(prompts, orders))]


@pytest.fixture
def shop(db_session, seed_workspace):
    from core.models.core import WorkflowTemplate

    ws = UUID(seed_workspace())

    def playbook(steps):
        made = WorkflowTemplate(template_id=f"move-{uuid4().hex[:8]}", name=f"Change {uuid4().hex[:6]}",
                                workspace_id=ws, description="Plan, write and ship a change",
                                template_definition={"steps": list(steps)}, steps=list(steps), created_by="move")
        db_session.add(made)
        db_session.flush()
        return made

    return NS(db=db_session, ws=ws, playbook=playbook)


def _move(shop, playbook, step_index, order, **params):
    from modules.tools.discovery import handlers_playbooks

    return asyncio.run(handlers_playbooks.update_playbook_step(
        shop.db, shop.ws, {"playbook_id": playbook.id, "step_index": step_index, "order": order, **params}))


def _prompts(playbook):
    return [step["prompt_template"] for step in playbook.steps]


# ── where the step goes ─────────────────────────────────────────────────────

def test_a_step_moved_forward_runs_at_its_new_place(shop):
    playbook = shop.playbook([_step(1, PLAN), _step(2, WRITE), _step(3, SHIP)])

    reply = _move(shop, playbook, 0, 2)

    assert reply["success"] is True
    assert _prompts(playbook) == [WRITE, SHIP, PLAN]
    assert reply["step_index"] == 2
    assert reply["changes"] == ["moved to step_index 2 (it now runs 3 of 3)"]
    assert reply["message"] == f"Step 0 of '{playbook.name}' updated: moved to step_index 2 (it now runs 3 of 3)."


def test_a_step_moved_backward_runs_at_its_new_place(shop):
    playbook = shop.playbook(_ordered(PLAN, WRITE, SHIP))

    reply = _move(shop, playbook, 2, 0)

    assert reply["success"] is True
    assert _prompts(playbook) == [SHIP, PLAN, WRITE]
    assert reply["step_index"] == 0
    assert reply["message"] == f"Step 2 of '{playbook.name}' updated: moved to step_index 0 (it now runs 1 of 3)."


def test_a_place_past_the_end_puts_the_step_last(shop):
    playbook = shop.playbook([_step(1, PLAN), _step(2, WRITE), _step(3, SHIP)])

    reply = _move(shop, playbook, 0, 99)

    assert reply["success"] is True
    assert _prompts(playbook) == [WRITE, SHIP, PLAN]
    assert reply["step_index"] == 2


# ── how the steps are numbered ──────────────────────────────────────────────

def test_stored_orders_are_renumbered_by_place_and_a_run_keeps_the_move(shop):
    playbook = shop.playbook(_ordered(PLAN, WRITE, SHIP, orders=[10, 20, 30]))

    reply = _move(shop, playbook, 0, 1)

    assert reply["success"] is True
    steps = playbook.steps
    assert _prompts(playbook) == [WRITE, PLAN, SHIP]
    assert [s["order"] for s in steps] == [1, 2, 3] and [s["step_number"] for s in steps] == [1, 2, 3]
    assert sorted(steps, key=lambda s: s.get("order", 0)) == steps          # the run's own sort keeps it there


def test_a_playbook_auto_built_gets_no_order_and_its_step_numbers_follow_the_move(shop):
    playbook = shop.playbook([_step(1, PLAN), _step(2, WRITE), _step(3, SHIP)])

    reply = _move(shop, playbook, 2, 0)

    assert reply["success"] is True
    assert _prompts(playbook) == [SHIP, PLAN, WRITE]
    assert all("order" not in s for s in playbook.steps)
    assert [s["step_number"] for s in playbook.steps] == [1, 2, 3]


def test_a_playbook_with_duplicate_orders_comes_out_in_run_order_numbered_by_place(shop):
    # Stored out of run order, two steps sharing order 1 (as the old update could leave them):
    # a run takes PLAN, WRITE (stable sort on order 1), then SHIP.
    playbook = shop.playbook(_ordered(SHIP, PLAN, WRITE, orders=[2, 1, 1]))

    reply = _move(shop, playbook, 2, 0)                                       # WRITE first

    assert reply["success"] is True
    steps = playbook.steps
    assert _prompts(playbook) == [WRITE, PLAN, SHIP]
    assert [s["order"] for s in steps] == [1, 2, 3] and [s["step_number"] for s in steps] == [1, 2, 3]
    assert reply["step_index"] == 0


# ── review gates ────────────────────────────────────────────────────────────

def test_a_gate_keeps_naming_its_target_when_the_target_moves_but_stays_before_it(shop):
    steps = _ordered(PLAN, WRITE, TEST, REVIEW)
    steps[3] = {**steps[3], "review_gate": {"send_back_to": 2, "max_loops": 3}}  # back to WRITE
    playbook = shop.playbook(steps)

    reply = _move(shop, playbook, 1, 0)                                       # WRITE first

    assert reply["success"] is True
    assert _prompts(playbook) == [WRITE, PLAN, TEST, REVIEW]
    assert playbook.steps[3]["review_gate"] == {"send_back_to": 1, "max_loops": 3}   # still WRITE, now order 1
    assert all("review_gate" not in s for s in playbook.steps[:3])


def test_a_review_step_moved_earlier_keeps_its_gate_and_its_target(shop):
    playbook = shop.playbook([_step(1, WRITE), _step(2, TEST), _step(3, REVIEW, review_gate={"send_back_to": 1})])

    reply = _move(shop, playbook, 2, 1)

    assert reply["success"] is True
    assert _prompts(playbook) == [WRITE, REVIEW, TEST]
    assert playbook.steps[1]["review_gate"] == {"send_back_to": 1}
    assert reply["step_index"] == 1


def test_a_gate_set_in_the_same_call_names_its_step_by_the_order_seen_before_the_move(shop):
    playbook = shop.playbook(_ordered(PLAN, REVIEW, WRITE))

    reply = _move(shop, playbook, 1, 2, review_gate={"send_back_to": 3})     # 3 was WRITE

    assert reply["success"] is True
    assert _prompts(playbook) == [PLAN, WRITE, REVIEW]
    assert playbook.steps[2]["review_gate"] == {"send_back_to": 2}           # WRITE, now order 2
    assert reply["changes"] == ["review_gate set", "moved to step_index 2 (it now runs 3 of 3)"]


def test_a_move_that_runs_a_gate_before_its_target_is_refused_and_nothing_changes(shop):
    steps = _ordered(WRITE, REVIEW, SHIP)
    steps[1] = {**steps[1], "review_gate": {"send_back_to": 1}}
    playbook = shop.playbook(steps)
    stored, snapshot = playbook.steps, copy.deepcopy(playbook.steps)

    reply = _move(shop, playbook, 0, 2, find="the change", replace="the fix")   # WRITE after REVIEW

    assert reply == {"success": False, "playbook_id": playbook.id, "error": (
        "The review gate on step 2 sends work back to step 1, which would then run after it, so the step was "
        "not moved. Pick another place, or change that gate's send_back_to (or remove the gate: review_gate "
        "null) first. Nothing changed.")}
    assert playbook.steps is stored and playbook.steps == snapshot           # the prompt edit is not kept either


@pytest.mark.parametrize("orders, step_index, order, gate, said", [
    ([10, 20, 30], 2, 1, {"send_back_to": 1}, "Step 30's review_gate: send_back_to 1 names no step of this Playbook."),
    ([1, 2, 3], 1, 2, {"send_back_to": 2},
     "Step 2's review_gate: send_back_to 2 names this step or a later one; it must name an earlier step."),
    ([1, 2, 3], 2, 1, {"send_back_to": True},
     "Step 3's review_gate: send_back_to must be a whole number: the order of the earlier step that redoes the work."),
], ids=["no-step", "itself", "not-a-number"])
def test_a_gate_set_with_a_move_that_names_no_other_step_is_refused_as_it_is_without_the_move(
        shop, orders, step_index, order, gate, said):
    # The move renumbers the steps, so the order named could then belong to a step the caller never
    # named: 1 would be PLAN's (no-step), 2 would be REVIEW's (itself), True reads as order 1.
    playbook = shop.playbook(_ordered(PLAN, WRITE, REVIEW, orders=orders))
    stored, snapshot = playbook.steps, copy.deepcopy(playbook.steps)
    refused = {"success": False, "playbook_id": playbook.id, "error": f"{said} Nothing changed."}

    assert _move(shop, playbook, step_index, order, review_gate=gate) == refused
    assert _move(shop, playbook, step_index, None, review_gate=gate) == refused   # the same edit with no move
    assert playbook.steps is stored and playbook.steps == snapshot


# ── nothing to move, and bad places ─────────────────────────────────────────

@pytest.mark.parametrize("step_index, order", [(1, 1), (2, 2), (2, 7)], ids=["middle", "last", "past-the-end"])
def test_the_place_the_step_already_runs_at_says_nothing_changed(shop, step_index, order):
    playbook = shop.playbook(_ordered(PLAN, WRITE, SHIP))
    stored, snapshot = playbook.steps, copy.deepcopy(playbook.steps)

    reply = _move(shop, playbook, step_index, order)

    assert reply == {"success": False, "playbook_id": playbook.id, "error": (
        f"Step {step_index} already runs where order {order} puts it (a 0-based place in the order the steps "
        "run), so nothing changed.")}
    assert playbook.steps is stored and playbook.steps == snapshot


def test_a_negative_order_is_refused_and_nothing_changes(shop):
    playbook = shop.playbook(_ordered(PLAN, WRITE, SHIP))
    snapshot = copy.deepcopy(playbook.steps)

    reply = _move(shop, playbook, 1, -1)

    assert reply["success"] is False
    assert reply["error"] == ("order is the step's new 0-based place in the order the steps run (0 puts it first): "
                              "a whole number from 0. Nothing changed.")
    assert playbook.steps == snapshot


def test_steps_a_run_could_not_sort_are_not_moved():
    from modules.tools.discovery.playbook_step_gates import steps_with_moved

    steps = _ordered(PLAN, WRITE, SHIP, orders=[1, "two", 3])

    assert steps_with_moved(steps, 0, 2) == (steps, None, (
        "The steps could not be put in the order a run takes them (every step must be an object, and every order "
        "a whole number), so the step was not moved. Nothing changed."))


# ── with other edits, and the stored steps ──────────────────────────────────

def test_a_move_and_a_prompt_edit_in_one_call_are_both_applied(shop):
    playbook = shop.playbook([_step(1, WRITE), _step(2, TEST), _step(3, SHIP)])

    reply = _move(shop, playbook, 0, 2, find="the change", replace="the fix")

    assert reply["success"] is True
    assert _prompts(playbook) == [TEST, SHIP, "Write the fix."]
    assert reply["changes"] == ["prompt_template: one passage replaced", "moved to step_index 2 (it now runs 3 of 3)"]
    assert reply["message"] == (f"Step 0 of '{playbook.name}' updated: prompt_template: one passage replaced, "
                                "moved to step_index 2 (it now runs 3 of 3).")


def test_a_move_never_edits_the_stored_steps_in_place(shop):
    playbook = shop.playbook(_ordered(PLAN, WRITE, SHIP))
    stored, snapshot = playbook.steps, copy.deepcopy(playbook.steps)

    reply = _move(shop, playbook, 0, 2)

    assert reply["success"] is True and _prompts(playbook) == [WRITE, SHIP, PLAN]
    assert stored == snapshot                                                 # the old list and its dicts as they were
    assert playbook.steps is not stored
    assert all(new is not old for new in playbook.steps for old in stored)


# ── what the tool says ──────────────────────────────────────────────────────

def test_the_update_tools_order_says_it_is_a_0_based_place_not_a_steps_order():
    from modules.tools.discovery.action_registry import get_action_registry

    said = get_action_registry().get("platform_update_playbook_step").parameters["properties"]["order"]["description"]

    assert "0-based place in the order the steps run" in said
    assert "Not a step's order: review_gate's send_back_to is that." in said
    assert "A review_gate set in the same call names its step by the orders shown before the move." in said
