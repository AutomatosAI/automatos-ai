"""PRD-294 §4.6: a re-test that could not finish is not started again on every check.

A re-test that ends ``failed`` leaves the latest finished run on the old route, so the route still reads as
moved. ``broke_lately`` is what stops the next check (a save, a restamp, a boot) from starting it again on the
same route before ``RETRY_BROKEN_AFTER`` has passed. Real database: the read is one query on the runs table.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from core.services import prompt_route_check as check
from tests.helpers_prd294_harness_prompts import ROUTE, a_run, version
from tests.helpers_prd294_prompts import db_session  # noqa: F401 - a fixture used by name
from tests.test_prd294_us305_harness_prompt_apply import _quiet, home  # noqa: F401 - fixtures used by name

LIVE = 1
SAME = check.route_key(ROUTE["route_service"], ROUTE["route_provider"], ROUTE["route_model"])
OTHER = check.route_key(ROUTE["route_service"], ROUTE["route_provider"], "model-b")
A_PERSON = "a person"
LONG_AGO = check.RETRY_BROKEN_AFTER + timedelta(minutes=1)


def _ended(db, setup, *, draft: int = LIVE, state: str = "failed", started_by=None,
           ago: timedelta = timedelta(minutes=5)):
    """A run of version ``draft`` against the live version that ended ``state``, started ``ago``."""
    who = setup.admin.pk if started_by == A_PERSON else None
    return a_run(db, setup.prompt, draft, LIVE, state=state, started_by=who,
                 started_at=datetime.utcnow() - ago)


def _waits(db, setup, route=SAME) -> bool:
    return check.broke_lately(db, setup.prompt.id, version(db, setup.prompt, LIVE).id, route)


def test_a_re_test_that_broke_on_this_route_makes_the_check_wait(db_session, home):  # noqa: F811
    _ended(db_session, home)

    assert _waits(db_session, home) is True


def test_with_no_run_at_all_the_check_does_not_wait(db_session, home):  # noqa: F811
    assert _waits(db_session, home) is False


@pytest.mark.parametrize("how, route", [
    ({"state": "done"}, SAME),             # it finished: the latest finished run is on this route now
    ({}, OTHER),                            # it broke on another model
    ({"started_by": A_PERSON}, SAME),      # a person's own run that broke
    ({"draft": 2}, SAME),                   # a test of a draft against the live version, not a re-test
    ({"ago": LONG_AGO}, SAME),              # it broke longer ago than the wait
], ids=["finished", "another-model", "a-persons-run", "a-drafts-test", "long-ago"])
def test_nothing_else_makes_the_check_wait(db_session, home, how, route):  # noqa: F811
    _ended(db_session, home, **how)

    assert _waits(db_session, home, route) is False
