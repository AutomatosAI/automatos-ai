"""PRD-300 D7: a server key or an agent is not told whether a run was partial, nor how long a trial took.

* A trial's answer to a key or an agent says ``ok`` with no sentence where a person's says ``partial`` and why, and
  carries no ``took_ms``; a failed trial still says it failed, with its sentence.
* A feed's entry (a read, a draft, a compose) says ``ok`` for a partial run too.
* The trial tool's answer for a key or an agent names no time.
"""
from __future__ import annotations

import uuid

from modules.tools.discovery import dashboard_maker_tools as makers_tools
from modules.tools.discovery import handlers_dashboards as handlers
from services.dashboards.feed_run import FeedOutcome
from services.dashboards.figureless import feed_said
from services.dashboards.maker_answers import told_by_a_maker
from services.dashboards.makers import MAKER_KEY, Maker, maker_caller
from services.dashboards.partial_said import CAPPED, CUT_OFF
from services.dashboards.trial import answer_of
from services.module_host.module_pages import PageCaller

WS = uuid.uuid4()
KEY = maker_caller(WS, Maker(MAKER_KEY, "sdk:41", "Reports key"))
PERSON = PageCaller(workspace_id=WS, user_id=3, role="admin")
DEFINITION = {"source": {"kind": "tool", "app": "shop", "action": "SHOP_LIST", "params": {"limit": 25}},
              "shape": {"kind": "count", "rows": "/orders"}}
CUT = FeedOutcome("partial", {"value": 25}, CUT_OFF, 812, outline={"orders": {"list": 25}})


def test_a_partial_trial_is_ok_with_no_sentence_and_no_time_for_a_key():
    told = answer_of(KEY, CUT)
    assert (told["status"], told["error"]) == ("ok", None) and "took_ms" not in told

    person = answer_of(PERSON, CUT)
    assert (person["status"], person["error"], person["took_ms"]) == ("partial", CUT_OFF, 812)


def test_a_failed_trial_still_says_so_to_a_key():
    told = answer_of(KEY, FeedOutcome("failed", None, "The app refused the call.", 40))
    assert (told["status"], told["error"]) == ("failed", "The app refused the call.") and "took_ms" not in told


def test_a_feeds_entry_says_ok_for_a_partial_run():
    state = {"status": "partial", "error": CAPPED.format(limit=1000), "data": {"value": 1000}, "fetched_at": "now",
             "took_ms": 90}
    said = feed_said(state, DEFINITION)
    assert (said["status"], said["error"]) == ("ok", None) and "took_ms" not in said
    assert told_by_a_maker({"status": "failed", "error": "x"}) == {"status": "failed", "error": "x"}


def test_the_trial_tools_answer_names_no_time_for_a_key():
    answer = answer_of(KEY, CUT)
    told = makers_tools.tried(handlers.outlined(answer, DEFINITION["shape"], "tool", makers_tools.OUTLINES),
                              answer, DEFINITION)
    assert "took_ms" not in told and told["status"] == "ok" and told["error"] is None
    assert handlers.outlined(answer_of(PERSON, CUT), DEFINITION["shape"])["took_ms"] == 812
