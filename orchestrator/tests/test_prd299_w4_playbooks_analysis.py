"""PRD-299 wave 4 (playbooks): platform_analyze_playbook_execution analyses one finished run and stores the result.

Through POST /api/v1/mcp, with a real key holding playbooks:write and playbooks:read:

- a failed run's analysis is stored on the Playbook (its learning data gains an analysis, its quality score is set),
  and the key reads every failure's stored text as one fixed sentence: no step error, no run error (R1);
- ``analyses`` runs one of the two alone; anything else is refused in a sentence;
- a run that has not finished, and a run a widget turn started, are refused and nothing is stored;
- another workspace's run, and a run named in another form, answer as a run that is not there;
- a key without playbooks:write is refused;
- a key holding playbooks:write without playbooks:read stores the analysis and reads back only the ids, the run's
  status and one fixed sentence: no patterns, durations, retries or agent ids.

Off a key's turn the analysis is given whole.
"""
from __future__ import annotations

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.handlers_playbook_runs import (
    ANALYSES_UNKNOWN,
    ANALYSIS_STORED,
    analyze_playbook_execution,
)
from modules.tools.discovery.playbook_learning_key_view import FAILED
from modules.tools.discovery.playbook_run_key_rules import NOT_FINISHED, RUN_NOT_FOUND, WIDGET_RUN
from tests.helpers_prd299 import mint_server_key, route_client
from tests.helpers_prd299_w2_playbooks import no_redis
from tests.helpers_prd299_w4_playbooks import (
    PRIVATE,
    as_json,
    done,
    drop_desk,
    off_a_keys_turn,
    refused,
    row,
    run,
    seed_desk,
)

ANALYSE = "platform_analyze_playbook_execution"
WRITE = ("mcp:connect", "playbooks:write")
READ_WRITE = (*WRITE, "playbooks:read")
STORED = "SELECT learning_data, quality_score FROM workflow_recipes WHERE id = :id"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


@pytest.fixture
def desk(new_session, monkeypatch):
    no_redis(monkeypatch)
    desk = seed_desk(new_session)
    s = new_session()
    desk["widget_run"] = run(s, desk["ws"], desk["weekly"], "completed",
                             execution_metadata={"origin_surface": "widget", "origin_scopes": ["chat"]})
    s.execute(text("UPDATE workflow_recipes SET quality_score = NULL WHERE id = :id"), {"id": desk["weekly"]})
    s.commit()
    s.close()
    desk.update(key=mint_server_key(new_session, desk["ws"], READ_WRITE)["key"], client=route_client(monkeypatch),
                new_session=new_session)
    yield desk
    drop_desk(new_session, [desk["ws"], desk["other"]])


def _stored(desk):
    return row(desk["new_session"], STORED, id=desk["weekly"])


def _analyse(desk, **params):
    return done(desk["client"], desk["key"], ANALYSE, {"playbook_id": desk["weekly"], **params})


def test_a_failed_runs_analysis_is_stored_and_the_key_reads_no_failure_text(desk):
    answer = _analyse(desk, execution_id=desk["failed"])
    learning, quality = answer["learning"], answer["quality"]
    kinds = {pattern["type"]: pattern for pattern in learning["patterns"]}
    assert kinds["failure"]["description"] == kinds["step_failure"]["description"] == FAILED
    assert kinds["slow_step"]["description"] == "Step 1 took 40.0s (>30s threshold)"
    assert [s["reason"] for s in learning["suggestions"] if s["type"] == "model_upgrade"] == [FAILED]
    assert "Step 2 required 2 retries before completing" in {s["reason"] for s in learning["suggestions"]}
    failed_step = next(b for b in quality["bottlenecks"] if b["type"] == "failed_step")
    assert failed_step["description"] == FAILED and "error" not in failed_step
    assert set(quality["breakdown"]) == {"completeness", "accuracy", "efficiency", "reliability", "cost"}
    assert PRIVATE not in as_json(answer)
    stored = _stored(desk)
    assert len(stored["learning_data"]["analyses"]) == 1 and stored["quality_score"] == quality["quality_score"]


def test_one_analysis_alone_and_a_wrong_list_is_refused(desk):
    answer = _analyse(desk, execution_id=desk["done"], analyses=["quality"])
    assert "quality" in answer and "learning" not in answer and _stored(desk)["learning_data"] is None
    for said in (["learning", "learning"], ["everything"], [], "quality"):
        assert refused(desk["client"], desk["key"], ANALYSE, {"playbook_id": desk["weekly"],
                                                              "execution_id": desk["done"],
                                                              "analyses": said}) == ANALYSES_UNKNOWN


def test_a_run_that_has_not_finished_or_a_widget_started_is_not_analysed(desk):
    still = refused(desk["client"], desk["key"], ANALYSE, {"playbook_id": desk["weekly"],
                                                           "execution_id": desk["running"]})
    assert still == NOT_FINISHED.format(status="running")
    widget = refused(desk["client"], desk["key"], ANALYSE, {"playbook_id": desk["weekly"],
                                                            "execution_id": desk["widget_run"]})
    assert widget == WIDGET_RUN
    assert _stored(desk) == {"learning_data": None, "quality_score": None}


@pytest.mark.parametrize("which", ["theirs", "upper", "padded", "float"])
def test_a_run_the_key_does_not_reach_answers_as_not_there(desk, which):
    said = {"theirs": desk["their_run"], "upper": desk["failed"].upper(), "padded": f" {desk['failed']}",
            "float": 1.0}[which]
    assert refused(desk["client"], desk["key"], ANALYSE, {"playbook_id": desk["weekly"],
                                                          "execution_id": said}) == RUN_NOT_FOUND
    assert _stored(desk)["learning_data"] is None


def test_a_key_without_playbooks_write_is_refused(desk):
    key = mint_server_key(desk["new_session"], desk["ws"], ("mcp:connect", "playbooks:read"))["key"]
    assert refused(desk["client"], key, ANALYSE, {"playbook_id": desk["weekly"],
                                                  "execution_id": desk["failed"]}) == SERVER_KEY_REFUSAL


def test_a_key_without_playbooks_read_stores_the_analysis_and_reads_only_ids_and_status(desk):
    key = mint_server_key(desk["new_session"], desk["ws"], WRITE)["key"]
    answer = done(desk["client"], key, ANALYSE, {"playbook_id": desk["weekly"], "execution_id": desk["failed"]})
    assert (answer["playbook_id"], answer["execution_id"]) == (desk["weekly"], desk["failed"])
    assert (answer["status"], answer["message"]) == ("failed", ANALYSIS_STORED)
    assert set(answer) <= {"success", "playbook_id", "execution_id", "status", "message"}
    assert PRIVATE not in as_json(answer)
    stored = _stored(desk)
    assert len(stored["learning_data"]["analyses"]) == 1 and stored["quality_score"] is not None


def test_off_a_keys_turn_the_analysis_is_given_whole(desk):
    answer = off_a_keys_turn(desk["new_session"], desk["ws"], analyze_playbook_execution,
                             {"playbook_id": desk["weekly"], "execution_id": desk["failed"]})
    assert answer["success"] is True and PRIVATE in as_json(answer["learning"]["patterns"])
