"""POST /api/wizard/plan/{profile_id}: a failed launch reads one plain sentence, never the exception's text.

As ``platform_plan_intake_build`` says it (``intake_profile_key_writes.launch_failure``): a plan the planner refused
reads the planner's own reason (422); any other failure reads ``LAUNCH_FAILED`` (500), on the progress feed and in
the answer, and the detail goes to the server's log.
"""
from __future__ import annotations

import asyncio
import sys
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

RAW = "connection to db-host:5432 refused for user acme_admin"


class _PlanValidationError(Exception):
    pass


def _wired(monkeypatch, raised):
    """The wizard module with a coordinator that raises ``raised`` and a progress feed that records."""
    from api import wizard as wiz_mod

    coordinator = SimpleNamespace(create_mission=AsyncMock(side_effect=raised))
    fake_coord_mod = types.ModuleType("services.coordinator_service")
    fake_coord_mod.get_coordinator_service = lambda: coordinator
    monkeypatch.setitem(sys.modules, "services.coordinator_service", fake_coord_mod)
    fake_planner_mod = types.ModuleType("modules.coordination.planner")
    fake_planner_mod.PlanValidationError = _PlanValidationError
    monkeypatch.setitem(sys.modules, "modules.coordination.planner", fake_planner_mod)

    profile = SimpleNamespace(id=uuid4(), domain="acme.io", archetype="saas_app", company_name="Acme",
                              sectors=["retail"], brands=[], standards=[], voice_notes=None, goals=["grow"],
                              draft_plan=None, status="profiled")
    monkeypatch.setattr(wiz_mod, "_get_profile_or_404", lambda db, pid, ws: profile)
    emits = AsyncMock()
    monkeypatch.setattr(wiz_mod, "progress_emit", emits)
    return wiz_mod, profile, emits


def _plan(wiz_mod, profile):
    from fastapi import HTTPException

    ctx = SimpleNamespace(workspace_id=uuid4(), user=SimpleNamespace(id="user-1"))
    with pytest.raises(HTTPException) as failed:
        asyncio.run(wiz_mod.generate_plan(profile_id=str(profile.id), ctx=ctx, db=MagicMock()))
    return failed.value


def test_a_failed_launch_reads_one_plain_sentence_on_the_feed_and_in_the_answer(monkeypatch):
    from modules.intake.progress import STAGE_FAILED
    from modules.tools.discovery.intake_profile_key_writes import LAUNCH_FAILED

    wiz_mod, profile, emits = _wired(monkeypatch, RuntimeError(RAW))
    failed = _plan(wiz_mod, profile)
    assert (failed.status_code, failed.detail) == (500, LAUNCH_FAILED)
    assert emits.await_args.args == (str(profile.id), STAGE_FAILED, LAUNCH_FAILED)
    assert all(RAW not in str(call) for call in emits.await_args_list)


def test_a_plan_the_planner_refused_reads_its_reason_with_422(monkeypatch):
    wiz_mod, profile, emits = _wired(monkeypatch, _PlanValidationError("Step 2 names no agent"))
    failed = _plan(wiz_mod, profile)
    assert (failed.status_code, failed.detail) == (422, "Mission planning failed: Step 2 names no agent")
