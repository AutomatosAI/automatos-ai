"""The governance tools check ids and rule sets before they touch the database.

- get_blueprint, update_blueprint, validate_agent and check_budget refuse an id of the wrong form in
  a plain sentence and run no query; a read or a write that fails rolls the session back and
  answers a fixed sentence.
- create_blueprint and update_blueprint store rules only as an object of known keys, each holding
  a value of the kind the blueprint check reads; anything else is refused by name, before any write.
No database: a session stand-in records what the handler asked of it.
"""
from __future__ import annotations

import asyncio
from uuid import uuid4

from modules.tools.discovery.handlers_governance import (
    CREATE_FAILED,
    GET_FAILED,
    LIST_FAILED,
    UPDATE_FAILED,
    check_budget_handler,
    create_blueprint,
    get_blueprint,
    list_blueprints,
    update_blueprint,
    validate_agent_handler,
)

_WS = uuid4()


class _Session:
    """Counts queries, records adds and rollbacks; ``fail`` makes every query raise."""

    def __init__(self, fail=False):
        self.fail = fail
        self.queries = 0
        self.added = []
        self.committed = False
        self.rolled_back = False

    def query(self, *args, **kwargs):
        self.queries += 1
        if self.fail:
            raise RuntimeError("relation agent_blueprints: server closed the connection")
        raise AssertionError("this test expects no query")

    def add(self, obj):
        self.added.append(obj)

    def commit(self):
        self.committed = True

    def refresh(self, obj):
        pass

    def rollback(self):
        self.rolled_back = True


def _run(coro):
    return asyncio.run(coro)


def test_get_blueprint_refuses_an_id_that_is_not_a_uuid_without_a_query():
    db = _Session()
    out = _run(get_blueprint(db, _WS, {"blueprint_id": "not-a-uuid"}))
    assert out == {"success": False, "error": "blueprint_id must be a UUID."}
    assert db.queries == 0


def test_a_failed_blueprint_read_rolls_back_and_answers_a_fixed_sentence():
    db = _Session(fail=True)
    out = _run(get_blueprint(db, _WS, {"blueprint_id": str(uuid4())}))
    assert out == {"success": False, "error": GET_FAILED}
    assert db.rolled_back is True


def test_a_failed_blueprint_list_rolls_back_and_answers_a_fixed_sentence():
    db = _Session(fail=True)
    out = _run(list_blueprints(db, _WS, {}))
    assert out == {"success": False, "error": LIST_FAILED}
    assert db.rolled_back is True


def test_validate_agent_refuses_an_agent_id_that_is_not_a_whole_number():
    db = _Session()
    out = _run(validate_agent_handler(db, _WS, {"agent_id": "seven"}))
    assert out == {"success": False, "error": "agent_id must be a whole number."}
    assert db.queries == 0


def test_validate_agent_refuses_a_blueprint_id_that_is_not_a_uuid():
    db = _Session()
    out = _run(validate_agent_handler(db, _WS, {"agent_id": 7, "blueprint_id": "bp-1"}))
    assert out == {"success": False, "error": "blueprint_id must be a UUID."}
    assert db.queries == 0


def test_check_budget_refuses_a_run_id_that_is_not_a_uuid():
    db = _Session()
    out = _run(check_budget_handler(db, _WS, {"run_id": "run-1"}))
    assert out == {"success": False, "error": "run_id must be a UUID."}
    assert db.queries == 0


def test_create_blueprint_refuses_rules_that_are_not_an_object():
    db = _Session()
    out = _run(create_blueprint(db, _WS, {"name": "standard", "rules": ["min_tools"]}))
    assert out == {"success": False, "error": "rules must be an object."}
    assert db.added == [] and db.committed is False


def test_create_blueprint_refuses_a_rule_it_does_not_know_by_name():
    db = _Session()
    out = _run(create_blueprint(db, _WS, {"name": "standard", "rules": {"min_tools": 1, "max_agents": 3}}))
    assert out == {"success": False, "error": "rules has keys a blueprint does not know: max_agents."}
    assert db.added == []


def test_create_blueprint_refuses_a_rule_value_of_the_wrong_kind():
    db = _Session()
    out = _run(create_blueprint(db, _WS, {"name": "standard", "rules": {"allowed_models": "vendor/model-a"}}))
    assert out == {"success": False, "error": "rules.allowed_models must be a list of text."}
    assert db.added == []


def test_create_blueprint_stores_a_rule_set_of_known_keys_and_kinds():
    rules = {"min_tools": 2, "require_system_prompt": True, "max_budget_per_run": 1.5,
             "required_tags": ["writer"], "allowed_models": None, "enforce_mode": "strict"}
    db = _Session()
    out = _run(create_blueprint(db, _WS, {"name": "standard", "rules": rules}))
    assert out["success"] is True
    assert db.added[0].rules == rules
    assert db.committed is True


def test_update_blueprint_refuses_bad_rules_before_it_reads_the_blueprint():
    db = _Session()
    out = _run(update_blueprint(db, _WS, {"blueprint_id": str(uuid4()), "rules": {"enforce_mode": "loud"}}))
    assert out == {"success": False, "error": "rules.enforce_mode must be one of: advisory, strict."}
    assert db.queries == 0


class _CommitFails(_Session):
    """A session whose commit fails, as a write that loses its connection does."""

    def commit(self):
        raise RuntimeError("server closed the connection unexpectedly")


def test_update_blueprint_refuses_an_id_that_is_not_a_uuid_without_a_query():
    db = _Session()
    out = _run(update_blueprint(db, _WS, {"blueprint_id": "not-a-uuid", "name": "renamed"}))
    assert out == {"success": False, "error": "blueprint_id must be a UUID."}
    assert db.queries == 0


def test_a_failed_blueprint_create_rolls_back_and_answers_a_fixed_sentence():
    db = _CommitFails()
    out = _run(create_blueprint(db, _WS, {"name": "standard", "rules": {"min_tools": 1}}))
    assert out == {"success": False, "error": CREATE_FAILED}
    assert db.rolled_back is True


def test_a_failed_blueprint_update_rolls_back_and_answers_a_fixed_sentence():
    db = _Session(fail=True)
    out = _run(update_blueprint(db, _WS, {"blueprint_id": str(uuid4()), "name": "renamed"}))
    assert out == {"success": False, "error": UPDATE_FAILED}
    assert db.rolled_back is True
