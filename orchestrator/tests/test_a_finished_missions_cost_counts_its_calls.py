"""The "mission complete" notice and the cost log say what a mission cost.

They always said $0.00: the calls are booked under ``mission:<run id>`` and were looked up under the bare id.
"""
from __future__ import annotations

import logging
from types import SimpleNamespace as NS
from uuid import UUID

import pytest

from services.mission_cost_summary import log_mission_cost_summary
from tests.test_f153_a_budget_pause_says_why import _book
from tests.test_f153_a_budget_pause_says_why import mission as _f153_mission

mission = _f153_mission  # a running mission on the real schema


def test_every_call_booked_to_the_mission_is_counted(mission, caplog):
    _book(mission, 1.25, 40_000)
    _book(mission, 0.50, 10_000, lane="verifier")
    mission.db.flush()

    with caplog.at_level(logging.INFO, logger="llm.cost_audit"):
        assert log_mission_cost_summary(mission.db, mission.run) == pytest.approx(1.75)
    assert "total_cost_usd=1.7500 total_tokens=50000" in caplog.text


def test_another_workspaces_calls_are_never_counted(mission, seed_workspace):
    elsewhere = NS(db=mission.db, ws=UUID(seed_workspace()), run=mission.run)
    _book(elsewhere, 9.0, 1_000)
    mission.db.flush()
    assert log_mission_cost_summary(mission.db, mission.run) == 0.0


def test_a_summary_that_cannot_be_read_is_logged_and_undoes_nothing(caplog):
    class _Broken:
        def query(self, *_columns):
            raise RuntimeError("no database")

    assert log_mission_cost_summary(_Broken(), NS(id="run", workspace_id="ws")) == 0.0
    assert "could not be summed up" in caplog.text
