"""A Playbook step's stored answer is read where the run stores it.

A run keeps one compact result per step in ``RecipeExecution.step_results``
(``api.recipe_executor._build_compact_step_result``): the step's answer is kept
as ``output_preview``, and there is no ``output`` key. The quality, learning and
memory services read ``output``, so for every completed step they found no
answer: completeness never rose above 0.7, step utilisation was always 0, every
completed step was recorded as "completed but produced no output", and a step's
remembered fact never said what the step produced. Auto's run summary in
``get_playbook_execution`` read the same missing key.

They now read the answer through one reader
(``core.playbook_review_gate.stored_answer``): ``output_preview``, else
``output`` (a result stored as the run built it, such as a skipped step's).
The stored results below come from the run's own compact builder.
"""
from __future__ import annotations

import asyncio
import inspect
import uuid
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest

from api import recipe_executor as rex

ANSWER = "Drafted the offer letter for the new barista."
EMPTY = ""


def _stored(order, output, status="completed", **extra):
    """A step result as the run stores it."""
    return rex._build_compact_step_result({"order": order, "agent_id": 7, "agent_name": "WRITER",
                                           "status": status, "output": output, "retries": 0, **extra})


class _Rows:
    def __init__(self, row):
        self._row = row

    def filter(self, *args, **kwargs):
        return self

    def first(self):
        return self._row


# ── the reader ──────────────────────────────────────────────────────────────

def test_the_stored_answer_is_read_from_a_compact_or_a_raw_result():
    from core.playbook_review_gate import stored_answer

    assert "output" not in _stored(1, ANSWER)                             # what the run stores has no "output"
    assert stored_answer(_stored(1, ANSWER)) == ANSWER
    assert stored_answer(_stored(1, "x" * 250)) == "x" * 200 + "..."      # the preview, as stored
    assert stored_answer({"status": "skipped", "output": "Step 2 has no prompt"}) == "Step 2 has no prompt"
    assert stored_answer({"output_preview": ANSWER, "output": "the whole answer"}) == ANSWER
    assert stored_answer({"output_preview": None, "output": "the whole answer"}) == "the whole answer"
    assert stored_answer({"output": ["a", 1]}) == "['a', 1]"                # always text
    assert stored_answer(_stored(1, EMPTY)) == EMPTY
    assert stored_answer({}) == EMPTY and stored_answer(None) == EMPTY


# ── quality ─────────────────────────────────────────────────────────────────

def _quality():
    from core.services.playbook_quality_service import PlaybookQualityService

    return PlaybookQualityService(db=MagicMock())


def test_completeness_is_whole_when_every_completed_step_stored_an_answer():
    run = NS(step_results=[_stored(1, ANSWER), _stored(2, "Sent it.")], status="completed")

    assert _quality()._assess_completeness(run, NS(steps=[{}, {}])) == pytest.approx(1.0)   # 0.7 before


def test_completeness_drops_for_a_completed_step_that_stored_no_answer():
    run = NS(step_results=[_stored(1, ANSWER), _stored(2, EMPTY)], status="completed")

    assert _quality()._assess_completeness(run, NS(steps=[{}, {}])) == pytest.approx(0.85)  # 0.5 + 0.3 * 1/2 + 0.2


def test_step_utilisation_counts_a_step_that_stored_an_answer():
    playbook = NS(steps=[{}, {}])
    every = NS(step_results=[_stored(1, ANSWER), _stored(2, "Sent it.")], execution_metadata={})
    one = NS(step_results=[_stored(1, ANSWER), _stored(2, EMPTY)], execution_metadata={})

    # retries 0.3 + utilisation 0.3 * used/2 + step count 0.2 + no token data 0.7 * 0.2
    assert _quality()._assess_cost(every, playbook) == pytest.approx(0.94)                   # 0.64 before
    assert _quality()._assess_cost(one, playbook) == pytest.approx(0.79)


# ── learning ────────────────────────────────────────────────────────────────

def test_only_a_completed_step_with_no_stored_answer_is_an_empty_output_pattern():
    from core.services.playbook_learning_service import PlaybookLearningService

    run = NS(status="completed", error_message=None, current_step=2, current_stage=None, recipe_id=1,
             input_data={}, step_results=[_stored(1, ANSWER), _stored(2, EMPTY)])
    patterns = PlaybookLearningService(db=MagicMock())._extract_patterns(run)

    assert [p["description"] for p in patterns if p["type"] == "empty_output"] == [
        "Step 2 completed but produced no output"]


# ── memory ──────────────────────────────────────────────────────────────────

def test_a_steps_remembered_fact_says_what_it_produced():
    from core.services.playbook_memory_service import plan_execution_records

    stored = _stored(1, ANSWER, status="failed", error="The mail server refused the draft")
    records = plan_execution_records(workspace_id="ws-1", playbook_id="tpl-1", execution_id="exec-1",
                                     status="completed", error_message=None, learnings=None, quality_data=None,
                                     step_results=[stored], step_agent_ids=[7])

    assert [r["scope"] for r in records] == ["playbook", "step"]
    assert f"The step produced: {ANSWER}" in records[1]["fact"]


# ── Auto's run summary ──────────────────────────────────────────────────────

def test_autos_run_summary_reads_each_steps_stored_answer():
    from modules.tools.discovery.handlers_playbooks import get_playbook_execution

    run = NS(execution_id="exec-1", recipe_id=1, status="completed", started_at=None, completed_at=None,
             error_message=None, current_step=2, step_results=[_stored(1, ANSWER), _stored(2, "x" * 250)])
    summarise = inspect.unwrap(get_playbook_execution)        # the handler under its card and results wrappers
    got = asyncio.run(summarise(NS(query=lambda model: _Rows(run)), uuid.uuid4(), {"execution_id": "exec-1"}))

    assert [s["output_preview"] for s in got["execution"]["step_results"]] == [ANSWER, "x" * 200]
