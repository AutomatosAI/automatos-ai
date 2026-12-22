"""PRD-299 wave 4 (playbooks): platform_get_playbook_stats reads how the workspace's Playbooks are doing.

Through POST /api/v1/mcp, with a real key holding playbooks:read:

- without playbook_id: the workspace's Playbook and run counts, the run status breakdown, the most used Playbooks
  and each Playbook's runs, success % and duration; the dashboard route gives the same numbers, and another
  workspace's runs are never counted;
- with playbook_id: that Playbook's line, its quality score and its stored analyses, where a failure's stored text
  reads one fixed sentence (R1) and each entry gives its listed names only (R5);
- another workspace's Playbook, or an id in another form, answers as one that is not there;
- a key without playbooks:read is refused.

Off a key's turn the stored analyses are given as they were stored.
"""
from __future__ import annotations

from types import SimpleNamespace
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.handlers_playbook_stats import PLAYBOOK_NOT_FOUND, get_playbook_stats
from modules.tools.discovery.playbook_learning_key_view import FAILED
from tests.helpers_prd299 import mint_server_key, route_client
from tests.helpers_prd299_w2_playbooks import no_redis
from tests.helpers_prd299_w4_playbooks import PRIVATE, as_json, done, drop_desk, off_a_keys_turn, refused, seed_desk

STATS = "platform_get_playbook_stats"
READ = ("mcp:connect", "playbooks:read")
LEARNING = {
    "analyses": [{"execution_id": "exec-1"}, {"execution_id": "exec-2"}],
    "last_analyzed_at": "2026-12-10T09:00:00",
    "latest_patterns": [
        {"type": "failure", "description": f"Execution failed: stopped at {PRIVATE}", "severity": "high", "step": 2},
        {"type": "step_failure", "description": f"Step 2 failed: {PRIVATE}", "severity": "high", "step_index": 1,
         "agent_id": 7},
        {"type": "slow_step", "description": "Step 1 took 40.0s (>30s threshold)", "severity": "medium",
         "step_index": 0, "duration_ms": 40000, "notes": PRIVATE},
    ],
    "latest_suggestions": [
        {"type": "prompt_rewrite", "description": "Consider rewriting the prompt for step 2 to handle the error case",
         "step_index": 1, "reason": f"Step 2 failed: {PRIVATE}", "priority": "high"},
        {"type": "prompt_rewrite", "description": "Simplify the prompt for step 1 to reduce execution time",
         "step_index": 0, "reason": "Step 1 took 40.0s (>30s threshold)", "priority": "medium"},
    ],
    "latest_performance": {"total_duration_ms": 46000, "success_rate": 0.5, "error_count": 1, "raw": PRIVATE,
                           "step_durations": [{"step_index": 0, "duration_ms": 40000, "status": "completed",
                                               "error": PRIVATE}]},
}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def desk(new_session, monkeypatch):
    import json

    no_redis(monkeypatch)
    desk = seed_desk(new_session)
    s = new_session()
    s.execute(text("UPDATE workflow_recipes SET learning_data = CAST(:l AS jsonb) WHERE id = :id"),
              {"l": json.dumps(LEARNING), "id": desk["weekly"]})
    s.commit()
    s.close()
    desk.update(key=mint_server_key(new_session, desk["ws"], READ)["key"], client=route_client(monkeypatch),
                new_session=new_session)
    yield desk
    drop_desk(new_session, [desk["ws"], desk["other"]])


def _stats(desk, **params):
    return done(desk["client"], desk["key"], STATS, params)


def test_a_key_reads_the_workspaces_numbers(desk):
    answer = _stats(desk)
    assert answer["overview"]["playbooks"] == 4 and answer["overview"]["runs"] == 3
    assert answer["status_breakdown"] == {"completed": 1, "failed": 1, "running": 1, "pending": 0}
    assert answer["top_playbooks"][0]["name"] == "Weekly menu" and answer["period"] == "30d"
    (line,) = answer["playbooks"]
    assert (line["playbook_id"], line["runs"], line["success_pct"]) == (desk["weekly"], 3, 33.3)
    assert line["avg_duration_seconds"] == 90.0 and "Elsewhere" not in as_json(answer)


def test_the_dashboard_route_gives_the_same_numbers(desk):
    from api.workflow_recipes import get_recipe_stats_dashboard

    s = desk["new_session"]()
    try:
        rest = get_recipe_stats_dashboard(ctx=SimpleNamespace(workspace_id=UUID(desk["ws"])), db=s)
    finally:
        s.close()
    answer = _stats(desk)
    assert rest["overview"]["total_recipes"] == answer["overview"]["playbooks"]
    assert rest["overview"]["total_executions"] == answer["overview"]["runs"]
    assert rest["status_breakdown"] == answer["status_breakdown"] and rest["top_recipes"] == answer["top_playbooks"]


def test_one_playbooks_stored_analyses_read_as_a_key_reads_them(desk):
    answer = _stats(desk, playbook_id=desk["weekly"], period="7d")
    assert answer["playbook"]["runs"] == 3 and answer["analysis_count"] == 2
    failure, step_failure, slow = answer["patterns"]
    assert failure["description"] == step_failure["description"] == FAILED
    assert step_failure["agent_id"] == 7 and slow["description"] == "Step 1 took 40.0s (>30s threshold)"
    assert "notes" not in slow
    rewrite, simplify = answer["suggestions"]
    assert rewrite["reason"] == FAILED and simplify["reason"] == "Step 1 took 40.0s (>30s threshold)"
    assert answer["performance_metrics"]["step_durations"] == [{"step_index": 0, "duration_ms": 40000,
                                                                "status": "completed"}]
    assert PRIVATE not in as_json(answer)


def test_off_a_keys_turn_the_stored_analyses_are_given_as_stored(desk):
    answer = off_a_keys_turn(desk["new_session"], desk["ws"], get_playbook_stats, {"playbook_id": desk["weekly"]})
    assert answer["patterns"] == LEARNING["latest_patterns"]
    assert answer["suggestions"] == LEARNING["latest_suggestions"]


@pytest.mark.parametrize("which", ["elsewhere", "float", "signed", "true"])
def test_a_playbook_the_key_does_not_read_answers_as_not_there(desk, which):
    said = {"elsewhere": desk["elsewhere"], "float": float(desk["weekly"]), "signed": f"+{desk['weekly']}",
            "true": True}[which]
    assert refused(desk["client"], desk["key"], STATS, {"playbook_id": said}) == PLAYBOOK_NOT_FOUND


def test_a_key_without_playbooks_read_is_refused(desk):
    key = mint_server_key(desk["new_session"], desk["ws"], ("mcp:connect", "tasks:read"))["key"]
    assert refused(desk["client"], key, STATS, {}) == SERVER_KEY_REFUSAL
