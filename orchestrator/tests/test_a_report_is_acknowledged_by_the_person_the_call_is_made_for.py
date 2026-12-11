"""A report is acknowledged by the person the call is made for, never a user id the call names.

``platform_acknowledge_report`` stamped ``agent_reports.acknowledged_by`` with the
``user_id`` the call supplied. It now records the person the executor sets on the call
(``_driving_user_id``, from the server-built caller context); a supplied ``user_id`` is
ignored, and with no such person the column is left as it is. The action no longer declares a
``user_id``, so a call that names one is refused before it runs, and its description names the person
the call is made for.

Pure: the session is a stand-in that keeps the values the UPDATE is bound with.
"""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS

import pytest

REPORT_ID = str(uuid.uuid4())
DRIVER, NAMED = 7, 99


class _Session:
    """Answers the UPDATE with the report's id and keeps what it was bound with."""

    def __init__(self) -> None:
        self.bound: list = []

    def execute(self, statement, values):
        self.bound.append(values)
        return NS(fetchone=lambda: (REPORT_ID,))

    def commit(self) -> None:
        return None

    def rollback(self) -> None:
        return None


@pytest.fixture
def acknowledge(monkeypatch):
    """Acknowledge the report with ``params``; the values the UPDATE was bound with."""
    import services.report_knowledge as knowledge
    from modules.tools.discovery.handlers_reports import acknowledge_report

    async def filed(db, workspace_id, report_id):
        return None

    monkeypatch.setattr(knowledge, "file_owner_approved", filed)

    def run(**params):
        db = _Session()
        answer = asyncio.run(acknowledge_report(db, uuid.uuid4(), {"report_id": REPORT_ID, **params}))
        assert answer == {"success": True, "data": {"report_id": REPORT_ID}}
        return db.bound[0]
    return run


def test_the_person_the_call_is_made_for_acknowledges_it_not_the_user_id_named(acknowledge):
    assert acknowledge(user_id=NAMED, _driving_user_id=DRIVER)["user_id"] == DRIVER


def test_with_no_person_a_named_user_id_is_not_recorded(acknowledge):
    assert acknowledge(user_id=NAMED)["user_id"] is None


def test_the_executor_sets_the_person_on_the_call():
    from modules.tools.discovery.platform_executor import _DRIVER_AWARE_ACTIONS

    assert "platform_acknowledge_report" in _DRIVER_AWARE_ACTIONS


def test_the_action_takes_no_user_id_and_says_whose_acknowledgement_it_records():
    from modules.tools.discovery.action_registry import get_action_registry
    from modules.tools.execution.unified_executor import undeclared_params

    action = get_action_registry().get("platform_acknowledge_report")

    assert "user_id" not in action.parameters["properties"]
    assert undeclared_params(action, {"report_id": REPORT_ID, "user_id": NAMED}) == ["user_id"]
    assert "named user" not in action.description and "the person the call is made for" in action.description
