"""``platform_get_autonomy_level``, ``platform_set_autonomy_level`` and ``platform_check_budget`` answer a failure
with one fixed sentence; the error itself goes to the log.

Each answered ``str(exc)`` as its error, so a database or driver message (a host, a column, a constraint) reached
the caller, on any turn. Now:

- the autonomy read answers ``AUTONOMY_UNREAD`` and the change ``AUTONOMY_NOT_SET`` (an invalid level still reads
  the service's own sentence);
- the budget check answers ``MISSION_NOT_FOUND`` for a ``run_id`` that is not a Mission's id, and ``BUDGET_UNREAD``
  for any other failure, as a server key's turn already read them (``governance_key_view``).
"""
from __future__ import annotations

import asyncio
import uuid

import pytest

DETAIL = "could not connect to server at 10.0.0.9: password authentication failed"


def _refused(*args, **kwargs):
    raise RuntimeError(DETAIL)


class _DB:
    def commit(self):
        pass

    def rollback(self):
        pass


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


@pytest.mark.parametrize("run_id, said", [("not-a-mission", "not_found"), (str(uuid.uuid4()), "unread")])
def test_the_budget_check_answers_a_plain_sentence(monkeypatch, run_id, said):
    from modules.tools.discovery.governance_key_view import BUDGET_UNREAD, MISSION_NOT_FOUND
    from modules.tools.discovery.handlers_governance import check_budget_handler

    monkeypatch.setattr("services.blueprint_validator.check_mission_budget", _refused)

    out = asyncio.run(check_budget_handler(_DB(), uuid.uuid4(), {"run_id": run_id}))

    expected = {"not_found": MISSION_NOT_FOUND, "unread": BUDGET_UNREAD}[said]
    assert out == {"success": False, "error": expected}                  # before: the exception's text
    assert "10.0.0.9" not in str(out)
