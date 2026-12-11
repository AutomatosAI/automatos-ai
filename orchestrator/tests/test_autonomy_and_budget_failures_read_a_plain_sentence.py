"""``platform_get_autonomy_level``, ``platform_set_autonomy_level`` and ``platform_check_budget`` answer a failure
with one fixed sentence; the error itself goes to the log.

Each answered ``str(exc)`` as its error, so a database or driver message (a host, a column, a constraint) reached
the caller, on any turn. Now:

- the autonomy read answers ``AUTONOMY_UNREAD`` and the change ``AUTONOMY_NOT_SET`` (an invalid level still reads
  the service's own sentence);
- the change's read of the prior level (for its audit line) runs in a savepoint and a failure is logged; it was
  passed over with no log, and a failed SQL read there left the change itself to fail;
- the budget check answers ``MISSION_NOT_FOUND`` for a ``run_id`` that is not a Mission's id, and ``BUDGET_UNREAD``
  for any other failure, as a server key's turn already read them (``governance_key_view``).
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid

import pytest

DETAIL = "could not connect to server at 10.0.0.9: password authentication failed"


def _refused(*args, **kwargs):
    raise RuntimeError(DETAIL)


class _DB:
    savepoint_open = False

    def commit(self):
        pass

    def rollback(self):
        pass

    @contextlib.contextmanager
    def begin_nested(self):
        self.savepoint_open = True
        try:
            yield self
        finally:
            self.savepoint_open = False


def test_the_autonomy_read_answers_a_plain_sentence(monkeypatch):
    import core.services.auto_autonomy as aa
    from modules.tools.discovery.handlers_autonomy import AUTONOMY_UNREAD, get_autonomy_level

    monkeypatch.setattr(aa, "get_autonomy_level", _refused)

    out = asyncio.run(get_autonomy_level(_DB(), uuid.uuid4(), {}))

    assert out == {"success": False, "error": AUTONOMY_UNREAD}            # before: the driver's message


def test_the_autonomy_change_answers_a_plain_sentence_and_an_invalid_level_its_own(monkeypatch):
    import core.services.auto_autonomy as aa
    from modules.tools.discovery.handlers_autonomy import AUTONOMY_NOT_SET, set_autonomy_level

    monkeypatch.setattr(aa, "get_autonomy_level", lambda db, ws: "standard")
    monkeypatch.setattr(aa, "set_autonomy_level", _refused)
    failed = asyncio.run(set_autonomy_level(_DB(), uuid.uuid4(), {"level": "full"}))

    def _invalid(db, ws, level):
        raise ValueError("invalid autonomy level 'ludicrous'; expected one of ['full', 'standard']")

    monkeypatch.setattr(aa, "set_autonomy_level", _invalid)
    invalid = asyncio.run(set_autonomy_level(_DB(), uuid.uuid4(), {"level": "ludicrous"}))

    assert failed == {"success": False, "error": AUTONOMY_NOT_SET}         # before: the driver's message
    assert invalid["error"].startswith("invalid autonomy level 'ludicrous'")


def test_a_failed_read_of_the_prior_level_is_logged_and_the_change_still_lands(monkeypatch, caplog):
    import core.services.auto_autonomy as aa
    from modules.tools.discovery.handlers_autonomy import PRIOR_LEVEL_UNKNOWN, set_autonomy_level

    db, read_in_a_savepoint = _DB(), []

    def _read_fails(session, ws):
        read_in_a_savepoint.append(session.savepoint_open)
        raise RuntimeError(DETAIL)

    monkeypatch.setattr(aa, "get_autonomy_level", _read_fails)
    monkeypatch.setattr(aa, "set_autonomy_level", lambda session, ws, level: {"level": level})

    with caplog.at_level(logging.ERROR, logger="modules.tools.discovery.handlers_autonomy"):
        out = asyncio.run(set_autonomy_level(db, uuid.uuid4(), {"level": "full"}))

    assert out["success"] is True and out["data"]["previous_level"] == PRIOR_LEVEL_UNKNOWN
    assert read_in_a_savepoint == [True]                                # before: read outside a savepoint
    assert any(record.exc_info for record in caplog.records)            # before: passed over with no log


@pytest.mark.parametrize("run_id, said", [("not-a-mission", "not_found"), (str(uuid.uuid4()), "unread")])
def test_the_budget_check_answers_a_plain_sentence(monkeypatch, run_id, said):
    from modules.tools.discovery.governance_key_view import BUDGET_UNREAD, MISSION_NOT_FOUND
    from modules.tools.discovery.handlers_governance import check_budget_handler

    monkeypatch.setattr("services.blueprint_validator.check_mission_budget", _refused)

    out = asyncio.run(check_budget_handler(_DB(), uuid.uuid4(), {"run_id": run_id}))

    expected = {"not_found": MISSION_NOT_FOUND, "unread": BUDGET_UNREAD}[said]
    assert out == {"success": False, "error": expected}                  # before: the exception's text
    assert "10.0.0.9" not in str(out)
