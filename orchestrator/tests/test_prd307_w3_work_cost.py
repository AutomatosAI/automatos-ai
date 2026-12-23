"""PRD-307 Wave 3: how the spend on each kind of work is summed up, without a database.

- no finished work, or finished work that only a plan paid for, gives no average: None, never $0;
- with nothing paid there is no wasted share;
- a status the code does not know is open work, never finished and never failed;
- the Playbooks are the costliest ones first, at most ``PLAYBOOKS_SHOWN``, and the answer says how many there are.
"""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from services.llm_usage import work_cost as wc


def _spend(kind=wc.TASK, outcome=wc.FINISHED, usd=1.0, *, pieces=1, api=None, recipe_id=None, name=None, plan_tokens=0):
    return wc.Spend(kind=kind, outcome=outcome, recipe_id=recipe_id, playbook_name=name, pieces=pieces,
                    api_pieces=pieces if api is None else api, cost_usd=usd, tokens=100, plan_tokens=plan_tokens)


def test_nothing_spent_gives_no_average_and_no_wasted_share():
    empty = wc.summed_up([])

    assert empty.total_cost_usd == 0 and empty.failed_cost_usd == 0
    assert (empty.wasted_spend_pct, empty.tasks.cost_per_finished_usd) == (None, None)
    assert [line.outcome for line in empty.outcomes] == list(wc.OUTCOMES)
    assert (empty.playbooks, empty.playbooks_total) == ([], 0)


def test_work_that_only_failed_has_no_cost_per_finished_task():
    summary = wc.summed_up([_spend(outcome=wc.FAILED, usd=2.0)])

    assert summary.tasks.ended_cost_usd == 2.0 and summary.tasks.cost_per_finished_usd is None
    assert summary.wasted_spend_pct == 100.0


def test_work_a_plan_paid_for_is_counted_apart():
    summary = wc.summed_up([_spend(usd=0.0, pieces=4, api=0, plan_tokens=100), _spend(usd=3.0, pieces=2)])

    assert (summary.tasks.finished, summary.tasks.finished_on_plan) == (6, 4)
    assert summary.tasks.cost_per_finished_usd == 1.5
    only_a_plan = wc.summed_up([_spend(usd=0.0, pieces=4, api=0)])
    assert only_a_plan.tasks.cost_per_finished_usd is None and only_a_plan.wasted_spend_pct is None


@pytest.mark.parametrize("kind, status, outcome", [
    (wc.TASK, "done", wc.FINISHED), (wc.TASK, "closed", wc.STOPPED), (wc.TASK, "review", wc.OPEN),
    (wc.MISSION, "completed", wc.FINISHED), (wc.MISSION, "awaiting_human", wc.OPEN),
    (wc.PLAYBOOK, "failed", wc.FAILED), (wc.PLAYBOOK, "cancelled", wc.STOPPED), (wc.PLAYBOOK, "a new word", wc.OPEN),
    (wc.OTHER, None, wc.OTHER),
])
def test_a_status_is_read_as_its_outcome(kind, status, outcome):
    row = NS(kind=kind, status=status, recipe_id=None, playbook_name=None, pieces=1, api_pieces=1, cost_usd=1.0,
             tokens=1, plan_tokens=0)

    assert wc._spend(row).outcome == outcome


def test_a_playbooks_failed_runs_say_which_ones_a_plan_paid_for():
    [line] = wc.summed_up([_spend(wc.PLAYBOOK, wc.FAILED, 0.0, pieces=2, api=0, recipe_id=4, name="Stock"),
                           _spend(wc.PLAYBOOK, wc.FAILED, 0.5, recipe_id=4, name="Stock")]).playbooks

    assert (line.runs, line.failed_runs, line.failed_plan_runs, line.failed_cost_usd) == (3, 3, 2, 0.5)


def test_the_costliest_playbooks_come_first_and_the_rest_are_counted():
    many = wc.PLAYBOOKS_SHOWN + 5
    summary = wc.summed_up([_spend(wc.PLAYBOOK, usd=float(number), recipe_id=number) for number in range(1, many + 1)])

    assert (len(summary.playbooks), summary.playbooks_total) == (wc.PLAYBOOKS_SHOWN, many)
    assert [line.recipe_id for line in summary.playbooks[:2]] == [many, many - 1]
    assert summary.playbooks[0].name == f"Playbook {many}"      # deleted or unnamed: its number, never blank
