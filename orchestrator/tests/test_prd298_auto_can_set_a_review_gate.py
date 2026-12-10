"""PRD-298 US-112 — Auto sets, shows and keeps a step's review gate.

``platform_add_playbook_step`` and ``platform_update_playbook_step`` take
``review_gate`` and check it by the same rules as a save through the API; null on
update removes it. A step Auto adds or deletes moves the steps after it, so each
gate is re-pointed at the step it named, and a step a gate sends work back to is
not deleted while that gate names it. ``platform_get_playbook`` shows each step's
order (what ``send_back_to`` names) and its gate. Auto builds steps with a
``step_number`` and no ``order``, as these Playbooks are.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS
from uuid import UUID, uuid4

import pytest

WRITE, REVIEW, PLAN = "Write the change.", "Review the change.", "Plan the change."


def _step(n, prompt, **extra):
    return {"step_id": f"s{n}", "step_number": n, "prompt_template": prompt, "agent_id": None,
            "error_handling": "stop", "output_key": None, **extra}


@pytest.fixture
def shop(db_session, seed_workspace):
    from core.models.core import WorkflowTemplate

    ws = UUID(seed_workspace())

    def playbook(steps):
        made = WorkflowTemplate(template_id=f"prd298-{uuid4().hex[:8]}", name=f"Change {uuid4().hex[:6]}",
                                workspace_id=ws, description="Write and review a change",
                                template_definition={"steps": list(steps)}, steps=list(steps), created_by="prd298")
        db_session.add(made)
        db_session.flush()
        return made

    return NS(db=db_session, ws=ws, playbook=playbook)


def _call(shop, handler, **params):
    from modules.tools.discovery import handlers_playbooks

    return asyncio.run(getattr(handlers_playbooks, handler)(shop.db, shop.ws, params))


def _reviewed(shop, send_back_to=1):
    return shop.playbook([_step(1, WRITE), _step(2, REVIEW, review_gate={"send_back_to": send_back_to})])


# ── add ─────────────────────────────────────────────────────────────────────

def test_a_step_added_with_a_gate_keeps_it(shop):
    playbook = shop.playbook([_step(1, WRITE)])

    reply = _call(shop, "add_playbook_step", playbook_id=playbook.id, prompt_template=REVIEW,
                  review_gate={"send_back_to": 1, "max_loops": 3})

    assert reply["success"] is True
    assert playbook.steps[1]["review_gate"] == {"send_back_to": 1, "max_loops": 3}
    assert [s["step_number"] for s in playbook.steps] == [1, 2]


def test_a_gate_that_names_its_own_step_is_refused_and_nothing_is_added(shop):
    playbook = shop.playbook([_step(1, WRITE)])

    reply = _call(shop, "add_playbook_step", playbook_id=playbook.id, prompt_template=REVIEW,
                  review_gate={"send_back_to": 2})

    assert reply == {"success": False, "error": ("Step 2's review_gate: send_back_to 2 names this step or a "
                                                 "later one; it must name an earlier step. No step was added.")}
    assert [s["prompt_template"] for s in playbook.steps] == [WRITE]


def test_a_step_put_first_moves_the_gate_with_the_step_it_named(shop):
    playbook = _reviewed(shop)
    before = playbook.steps

    reply = _call(shop, "add_playbook_step", playbook_id=playbook.id, prompt_template=PLAN, order=0)

    assert reply["success"] is True
    assert [s["prompt_template"] for s in playbook.steps] == [PLAN, WRITE, REVIEW]
    assert playbook.steps[2]["review_gate"] == {"send_back_to": 2}       # still the write step, now step 2
    assert before[1]["review_gate"] == {"send_back_to": 1}               # the stored dicts are never edited


def test_a_new_gate_naming_an_order_no_step_showed_is_refused_though_the_add_renumbers_a_step_to_it(shop):
    # Orders 1 and 3 (a step was deleted in Studio). The add numbers the steps 1, 2, 3, and 2 would
    # then be the write step, which the caller never named.
    playbook = shop.playbook([_step(1, PLAN, order=1), _step(2, WRITE, order=3)])

    reply = _call(shop, "add_playbook_step", playbook_id=playbook.id, prompt_template=REVIEW,
                  review_gate={"send_back_to": 2})

    assert reply == {"success": False, "error": (
        "review_gate: send_back_to 2 names no step that runs before the new step, by the orders "
        "platform_get_playbook shows. No step was added.")}
    assert [(s["prompt_template"], s["order"]) for s in playbook.steps] == [(PLAN, 1), (WRITE, 3)]


def test_a_new_gate_naming_a_shown_order_follows_that_step_through_the_renumbering(shop):
    playbook = shop.playbook([_step(1, PLAN, order=1), _step(2, WRITE, order=3)])

    reply = _call(shop, "add_playbook_step", playbook_id=playbook.id, prompt_template=REVIEW,
                  review_gate={"send_back_to": 3})

    assert reply["success"] is True
    assert [(s["prompt_template"], s["order"]) for s in playbook.steps] == [(PLAN, 1), (WRITE, 2), (REVIEW, 3)]
    assert playbook.steps[2]["review_gate"] == {"send_back_to": 2}       # the write step, now order 2


# ── delete ──────────────────────────────────────────────────────────────────

def test_the_step_a_gate_sends_back_to_is_not_deleted(shop):
    playbook = _reviewed(shop)

    reply = _call(shop, "delete_playbook_step", playbook_id=playbook.id, step_index=0)

    assert reply["success"] is False
    assert reply["error"] == ("The review gate on step 2 sends work back to this step, so it was not removed. "
                              "Change that gate's send_back_to, or remove the gate (review_gate: null), first.")
    assert [s["prompt_template"] for s in playbook.steps] == [WRITE, REVIEW]


def test_a_step_deleted_before_the_gate_moves_the_gate_with_its_step(shop):
    playbook = shop.playbook([_step(1, PLAN), _step(2, WRITE),
                              _step(3, REVIEW, review_gate={"send_back_to": 2, "max_loops": 4})])

    reply = _call(shop, "delete_playbook_step", playbook_id=playbook.id, step_index=0)

    assert reply["success"] is True
    assert [s["prompt_template"] for s in playbook.steps] == [WRITE, REVIEW]
    assert playbook.steps[1]["review_gate"] == {"send_back_to": 1, "max_loops": 4}


# ── update ──────────────────────────────────────────────────────────────────

def test_update_sets_a_gate(shop):
    playbook = shop.playbook([_step(1, WRITE), _step(2, REVIEW)])

    reply = _call(shop, "update_playbook_step", playbook_id=playbook.id, step_index=1,
                  review_gate={"send_back_to": 1})

    assert reply["success"] is True and reply["changes"] == ["review_gate set"]
    assert playbook.steps[1]["review_gate"] == {"send_back_to": 1}


def test_update_with_null_removes_the_gate(shop):
    playbook = _reviewed(shop)

    reply = _call(shop, "update_playbook_step", playbook_id=playbook.id, step_index=1, review_gate=None)

    assert reply["success"] is True and reply["changes"] == ["review_gate removed"]
    assert "review_gate" not in playbook.steps[1]


@pytest.mark.parametrize("params, said", [
    ({"review_gate": {"send_back_to": 1, "max_loops": 9}}, "max_loops must be a whole number from 1 to 5"),
    ({"error_handling": "skip"}, "a review step cannot be skipped: its error_handling must be stop"),
    ({"review_gate": {"send_back_to": 7}}, "send_back_to 7 names no step of this Playbook"),
])
def test_an_update_that_breaks_a_gate_is_refused_and_nothing_changes(shop, params, said):
    playbook = _reviewed(shop)

    reply = _call(shop, "update_playbook_step", playbook_id=playbook.id, step_index=1, **params)

    assert reply["success"] is False
    assert reply["error"] == f"Step 2's review_gate: {said}. Nothing changed."
    assert playbook.steps[1]["review_gate"] == {"send_back_to": 1}
    assert playbook.steps[1]["error_handling"] == "stop"


# ── read ────────────────────────────────────────────────────────────────────

def test_get_playbook_shows_each_steps_order_and_gate(shop):
    playbook = _reviewed(shop)

    steps = _call(shop, "get_playbook", playbook_id=playbook.id)["playbook"]["steps"]

    assert [(s["index"], s["order"]) for s in steps] == [(0, 1), (1, 2)]
    assert "review_gate" not in steps[0]
    assert steps[1]["review_gate"] == {"send_back_to": 1}


def test_both_step_tools_offer_review_gate():
    from modules.tools.discovery.action_registry import get_action_registry

    added = get_action_registry().get("platform_add_playbook_step").parameters["properties"]["review_gate"]
    updated = get_action_registry().get("platform_update_playbook_step").parameters["properties"]["review_gate"]

    assert added["type"] == "object" and updated["type"] == ["object", "null"]
    assert set(added["properties"]) == set(updated["properties"]) == {"send_back_to", "max_loops"}
    assert "null" in updated["description"]


# ── a Playbook saved from Studio or the API: its steps carry an order ─────────

def _ordered(*orders):
    return [{**_step(n + 1, f"Step at {order}."), "order": order} for n, order in enumerate(orders)]


def test_a_review_step_added_to_a_playbook_with_orders_runs_where_it_was_put(shop):
    playbook = shop.playbook(_ordered(1, 2))

    reply = _call(shop, "add_playbook_step", playbook_id=playbook.id, prompt_template=REVIEW, order=1,
                  review_gate={"send_back_to": 1})

    assert reply["success"] is True
    steps = playbook.steps
    assert [s["order"] for s in steps] == [1, 2, 3] and [s["step_number"] for s in steps] == [1, 2, 3]
    assert steps[1]["prompt_template"] == REVIEW and steps[1]["review_gate"] == {"send_back_to": 1}
    assert sorted(steps, key=lambda s: s.get("order", 0)) == steps          # the run's own sort keeps it there


def test_a_new_gate_names_its_step_by_the_order_the_caller_saw(shop):
    playbook = shop.playbook(_ordered(10, 20))

    reply = _call(shop, "add_playbook_step", playbook_id=playbook.id, prompt_template=REVIEW, order=1,
                  review_gate={"send_back_to": 10, "max_loops": 3})

    assert reply["success"] is True
    assert [s["order"] for s in playbook.steps] == [1, 2, 3]
    assert playbook.steps[1]["review_gate"] == {"send_back_to": 1, "max_loops": 3}


def test_a_playbook_auto_built_still_has_no_orders_after_an_add(shop):
    playbook = shop.playbook([_step(1, WRITE)])

    _call(shop, "add_playbook_step", playbook_id=playbook.id, prompt_template=REVIEW,
          review_gate={"send_back_to": 1})

    assert all("order" not in s for s in playbook.steps)


def test_a_delete_in_a_playbook_with_orders_renumbers_them_and_the_gates_follow(shop):
    steps = _ordered(1, 2, 3)
    steps[2] = {**steps[2], "review_gate": {"send_back_to": 2}}
    playbook = shop.playbook(steps)

    reply = _call(shop, "delete_playbook_step", playbook_id=playbook.id, step_index=0)

    assert reply["success"] is True
    assert [s["order"] for s in playbook.steps] == [1, 2]
    assert playbook.steps[1]["review_gate"] == {"send_back_to": 1}
