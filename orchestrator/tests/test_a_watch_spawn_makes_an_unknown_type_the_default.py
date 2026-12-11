"""A Watch's spawn step is never refused for its agent type.

platform_create_agent refuses an agent_type outside the declared set. A Watch's
spawn spec that names such a type makes the agent as the default type ('chatbot')
instead, and the spawn goes on; a declared type is kept. Real rows on Postgres,
with the same mission, Watch and blueprint the PRD-204 spawn tests build.
"""
from __future__ import annotations

import pytest

from core.models.core import Agent
from tests.test_prd204_watch_actions import (  # noqa: F401 (engine, workspace, capture_notifications: fixtures)
    FULL_AUTO_SETTINGS,
    _make_watch,
    _run_action,
    _seed_blueprint,
    _seed_failed_mission,
    _set_policy,
    capture_notifications,
    engine,
    workspace,
)


def _spawn(new_session, ws, agent_type):
    s = new_session()
    run, _, _, _ = _seed_failed_mission(s, ws, with_dependent=False)
    watch = _make_watch(s, ws, run)
    _seed_blueprint(s, ws, rules={})
    _set_policy(s, ws, FULL_AUTO_SETTINGS)
    outcome = _run_action(s, watch, "spawn_agent", spawn_spec={"agent_type": agent_type})
    s.commit()
    types = [a.agent_type for a in s.query(Agent).filter(Agent.workspace_id == ws).all()]
    s.close()
    return outcome, types


def test_a_spawn_naming_an_unknown_type_makes_the_default_type(
    workspace, new_session, capture_notifications  # noqa: F811
):
    outcome, types = _spawn(new_session, workspace, "specialist")

    assert outcome.executed is True, outcome.error
    assert types == ["chatbot"]


@pytest.mark.parametrize("agent_type", ["researcher", None], ids=["declared", "null"])
def test_a_spawn_naming_a_declared_type_or_none_keeps_it_or_the_default(
    workspace, new_session, capture_notifications, agent_type  # noqa: F811
):
    outcome, types = _spawn(new_session, workspace, agent_type)

    assert outcome.executed is True, outcome.error
    assert types == [agent_type or "chatbot"]
