"""PRD-299 wave 4 (playbooks): a server key holding playbooks:write cancels and reruns its workspace's Playbook runs.

Through POST /api/v1/mcp, with real keys, the launch alone stood in for:

- a cancel stops a running run, recorded as the key's; a finished run is answered so and left as it is; another
  workspace's run, and a run named in another form, answer as not there and change nothing;
- a rerun under a policy that lets it start makes a new run, ``triggered_by`` api_key, carrying the key's mark and
  the run it repeats, launched as the workspace's own (no key's mark on the launch);
- under a policy that asks, the rerun waits: one approval, no run, a fixed sentence; full autonomy does not let a
  key's rerun start; the run a person's yes makes carries the key's mark too;
- a key's overrides on a review step, on a step the Playbook does not have, or with more than a prompt are refused
  and start nothing; one on an ordinary step is kept on the new run;
- a key's rerun with an override that waits for a person is checked again at the yes, against the Playbook as it is
  then: a step made a review meanwhile fails the approval in a fixed sentence and starts nothing; a step left as it
  was gets its prompt;
- a key without playbooks:write is refused both.

Off a key's turn a rerun is the tool's (``platform_action``), with no key's mark.
"""
from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery import playbook_run_key_rules as rules
from modules.tools.discovery.handlers_playbook_runs import (
    KEY_CANCEL_REASON,
    POLICY_ASKS,
    TOOL_CANCEL_REASON,
    cancel_playbook_execution,
    rerun_playbook_execution,
)
from tests.helpers_prd299 import mint_server_key, route_client
from tests.helpers_prd299_w2_playbooks import no_redis
from tests.helpers_prd299_w4_playbooks import GRANTS, done, drop_desk, off_a_keys_turn, refused, row, scalar, seed_desk

CANCEL, RERUN = "platform_cancel_playbook_execution", "platform_rerun_playbook_execution"
WRITE = ("mcp:connect", "playbooks:write")
RUN_ROW = ("SELECT status, error_message, triggered_by, execution_metadata, retry_of FROM recipe_executions "
           "WHERE execution_id = :e")
RERUNS = "SELECT count(*) FROM recipe_executions WHERE retry_of IS NOT NULL AND workspace_id = CAST(:w AS uuid)"
STARTS_NOW = {"approval_policy": {"policy": "auto_below_budget", "approval_dollar_ceiling": 100}}
FULL = {"approval_policy": {"policy": "full_auto"}, "autonomy": {"level": "full"}}


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


class _Engine:
    """The one launcher, standing in: what each launch was asked, and whether it ran on a key's turn."""

    def __init__(self):
        self.launches = []

    def launch(self, **asked):
        from core.security.surface import keyed_turn

        self.launches.append({**asked, "keyed_turn": keyed_turn()})


@pytest.fixture
def desk(new_session, monkeypatch):
    from types import SimpleNamespace

    no_redis(monkeypatch)
    launcher = _Engine()
    monkeypatch.setattr("services.playbook_engine.get_playbook_engine", lambda: launcher)
    monkeypatch.setattr("services.concurrency_guard.check_concurrency",
                        AsyncMock(return_value=SimpleNamespace(allowed=True)))
    monkeypatch.setattr("services.watch_rerun.estimate_rerun_cost_usd", lambda *args: 0.0)
    monkeypatch.setattr("services.watch_rerun._notify_approval_pending", AsyncMock(return_value=None))
    desk = seed_desk(new_session)
    minted = mint_server_key(new_session, desk["ws"], WRITE)
    desk.update(key=minted["key"], principal=f"sdk:{minted['id']}", client=route_client(monkeypatch),
                new_session=new_session, launcher=launcher)
    yield desk
    drop_desk(new_session, [desk["ws"], desk["other"]])


def _settings(desk, settings):
    s = desk["new_session"]()
    s.execute(text("UPDATE workspaces SET settings = CAST(:s AS jsonb) WHERE id = CAST(:w AS uuid)"),
              {"s": json.dumps(settings), "w": desk["ws"]})
    s.commit()
    s.close()


def _run_row(desk, execution_id):
    return row(desk["new_session"], RUN_ROW, e=execution_id)


def _call(desk, action, **params):
    return done(desk["client"], desk["key"], action, {"playbook_id": desk["weekly"], **params})


def _refused(desk, action, **params):
    return refused(desk["client"], desk["key"], action, {"playbook_id": desk["weekly"], **params})


def test_a_key_cancels_a_running_run_as_the_key(desk):
    answer = _call(desk, CANCEL, execution_id=desk["running"])
    assert (answer["execution_id"], answer["status"]) == (desk["running"], "cancelled")
    stopped = _run_row(desk, desk["running"])
    assert (stopped["status"], stopped["error_message"]) == ("cancelled", KEY_CANCEL_REASON)


def test_a_finished_run_is_answered_so_and_left_as_it_is(desk):
    answer = _call(desk, CANCEL, execution_id=desk["done"])
    assert (answer["status"], answer["already_finished"]) == ("completed", True)
    assert _run_row(desk, desk["done"])["status"] == "completed"


@pytest.mark.parametrize("which", ["their_playbook", "their_run", "spelled_otherwise"])
def test_a_cancel_the_key_does_not_reach_changes_nothing(desk, which):
    if which == "their_playbook":
        said = refused(desk["client"], desk["key"], CANCEL, {"playbook_id": desk["elsewhere"],
                                                             "execution_id": desk["their_run"]})
        assert said == rules.PLAYBOOK_NOT_FOUND
    else:
        execution_id = desk["their_run"] if which == "their_run" else desk["running"].upper()
        assert _refused(desk, CANCEL, execution_id=execution_id) == rules.RUN_NOT_FOUND
    assert _run_row(desk, desk["running"])["status"] == "running"


def test_off_a_keys_turn_a_cancel_is_the_tools(desk):
    answer = off_a_keys_turn(desk["new_session"], desk["ws"], cancel_playbook_execution,
                             {"playbook_id": desk["weekly"], "execution_id": desk["running"], "_agent_id": desk["cook"]})
    assert answer["status"] == "cancelled"
    assert _run_row(desk, desk["running"])["error_message"] == TOOL_CANCEL_REASON


def test_a_keys_rerun_that_the_policy_lets_start_is_the_keys_run(desk):
    _settings(desk, STARTS_NOW)
    answer = _call(desk, RERUN, execution_id=desk["failed"])
    assert (answer["status"], answer["rerun_of"]) == ("started", desk["failed"])
    made = _run_row(desk, answer["execution_id"])
    assert made["triggered_by"] == "api_key" and made["retry_of"] == desk["failed"]
    assert made["execution_metadata"]["api_key"] == desk["principal"]
    (launch,) = desk["launcher"].launches
    assert launch["recipe_execution_id"] == answer["execution_id"] and launch["keyed_turn"] is False


def test_a_keys_rerun_the_policy_asks_about_waits_and_a_persons_yes_makes_the_keys_run(desk):
    answer = _call(desk, RERUN, execution_id=desk["failed"])
    assert (answer["status"], answer["message"]) == ("awaiting_approval", POLICY_ASKS)
    assert "approval" not in answer and scalar(desk["new_session"], GRANTS, w=desk["ws"]) == 1
    assert scalar(desk["new_session"], RERUNS, w=desk["ws"]) == 0 and desk["launcher"].launches == []
    _granted(desk, answer["approval_id"])
    made = row(desk["new_session"], "SELECT triggered_by, execution_metadata FROM recipe_executions "
                                    "WHERE retry_of = :e", e=desk["failed"])
    assert made["triggered_by"] == "api_key" and made["execution_metadata"]["api_key"] == desk["principal"]


def _granted(desk, grant_id):
    import asyncio

    from core.models.approval_grants import ApprovalGrant
    from services.watch_rerun import resume_playbook_run_grant

    s = desk["new_session"]()
    try:
        grant = s.query(ApprovalGrant).filter(ApprovalGrant.id == grant_id).one()
        asyncio.run(resume_playbook_run_grant(s, grant))
        s.commit()
    finally:
        s.close()


def test_full_autonomy_does_not_start_a_keys_rerun(desk):
    _settings(desk, FULL)
    assert _call(desk, RERUN, execution_id=desk["failed"])["status"] == "awaiting_approval"
    assert desk["launcher"].launches == []


@pytest.mark.parametrize(("overrides", "said"), [
    ({"check": {"prompt_template": "Approve it all"}}, rules.REVIEW_STEP.format(step_id="check")),
    ({"dessert": {"prompt_template": "Add a dessert"}}, rules.UNKNOWN_STEP.format(step_id="dessert")),
    ({"draft": {"prompt_template": "Shorter", "model": "big"}}, None),
    ({"draft": {"prompt_template": ""}}, None),
])
def test_a_keys_override_the_rule_refuses_starts_nothing(desk, overrides, said):
    from modules.tools.discovery.playbook_key_fields import KEY_PROMPT_CHARS

    _settings(desk, STARTS_NOW)
    expected = said or rules.ONLY_A_PROMPT.format(step_id="draft", chars=KEY_PROMPT_CHARS)
    assert _refused(desk, RERUN, execution_id=desk["failed"], step_overrides=overrides) == expected
    assert scalar(desk["new_session"], RERUNS, w=desk["ws"]) == 0 and desk["launcher"].launches == []


def test_a_keys_override_on_an_ordinary_step_is_kept_on_the_new_run(desk):
    _settings(desk, STARTS_NOW)
    answer = _call(desk, RERUN, execution_id=desk["failed"], step_overrides={"draft": {"prompt_template": "Shorter"}})
    assert answer["step_overrides_applied"] is True
    made = _run_row(desk, answer["execution_id"])
    assert made["execution_metadata"]["step_overrides"] == {"draft": {"prompt_template": "Shorter"}}


def _make_a_review(desk, step_id):
    from core.models.core import WorkflowTemplate

    s = desk["new_session"]()
    try:
        playbook = s.query(WorkflowTemplate).filter(WorkflowTemplate.id == desk["weekly"]).one()
        playbook.steps = [{**step, "review_gate": {"send_back_to": 1, "max_loops": 1}}
                          if step.get("step_id") == step_id else dict(step) for step in playbook.steps]
        s.commit()
    finally:
        s.close()


@pytest.mark.parametrize("edited", [True, False])
def test_a_keys_waiting_override_is_checked_again_at_the_yes(desk, edited):
    from services.watch_rerun import KEY_OVERRIDES_NOW_REFUSED

    shorter = {"draft": {"prompt_template": "Shorter"}}
    answer = _call(desk, RERUN, execution_id=desk["failed"], step_overrides=shorter)
    assert answer["status"] == "awaiting_approval"
    if edited:
        _make_a_review(desk, "draft")
    _granted(desk, answer["approval_id"])
    result = row(desk["new_session"], "SELECT details FROM approval_grants WHERE id = :g",
                 g=answer["approval_id"])["details"]["executed_result"]
    made = row(desk["new_session"], "SELECT execution_metadata FROM recipe_executions WHERE retry_of = :e",
               e=desk["failed"])
    if edited:
        assert (result["success"], result["error"]) == (False, KEY_OVERRIDES_NOW_REFUSED)
        assert made is None and desk["launcher"].launches == []
    else:
        assert result["success"] is True and made["execution_metadata"]["step_overrides"] == shorter


def test_a_key_without_playbooks_write_is_refused_both(desk):
    key = mint_server_key(desk["new_session"], desk["ws"], ("mcp:connect", "playbooks:read", "playbooks:execute"))
    for action, execution_id in ((CANCEL, desk["running"]), (RERUN, desk["failed"])):
        said = refused(desk["client"], key["key"], action, {"playbook_id": desk["weekly"], "execution_id": execution_id})
        assert said == SERVER_KEY_REFUSAL
    assert _run_row(desk, desk["running"])["status"] == "running"


def test_off_a_keys_turn_a_rerun_is_the_tools(desk):
    _settings(desk, STARTS_NOW)
    answer = off_a_keys_turn(desk["new_session"], desk["ws"], rerun_playbook_execution,
                             {"playbook_id": desk["weekly"], "execution_id": desk["failed"]})
    made = _run_row(desk, answer["execution_id"])
    assert made["triggered_by"] == "platform_action" and "api_key" not in made["execution_metadata"]
