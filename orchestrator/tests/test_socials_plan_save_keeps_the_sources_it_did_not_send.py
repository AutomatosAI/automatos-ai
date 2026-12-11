"""PUT /api/socials/plans/{plan_id} with part of ``sources`` keeps the plan's other source settings.

The plan store replaced ``sources`` whole, and the save then filled each field the body left out with its default:
a body sending only the notes turned GitHub off, the website back on and emptied the never-say list. The store lays
the plan's stored ``sources`` under what a save sends now, as it does for ``research`` and ``make``, on every path
that saves a plan (this route and ``platform_update_social_plan``, a server key's turn included).

The S0.3b SQLite harness (``tests/test_prd251_api.py``) with the plans' table, as test_prd251bw2_plans runs it.
"""
from __future__ import annotations

import sys
import uuid
from pathlib import Path

_ORCH = Path(__file__).resolve().parents[1]
if str(_ORCH) not in sys.path:
    sys.path.insert(0, str(_ORCH))

import tests.test_prd251_api as api_harness  # noqa: E402
from core.models.socials import SocialCampaign  # noqa: E402
from modules.socials import plans  # noqa: E402
from tests.test_prd251bw2_plans import _create as _create_plan  # noqa: E402
from tests.test_prd251bw2_plans import bank  # noqa: E402,F401  (the fixture)

api = api_harness.api  # the fixture ``bank`` is built on
STORED = {"github": True, "website": False, "notes": "Roast dates.", "never_say": ["cheap"]}


def test_a_save_that_sends_part_of_sources_keeps_the_rest(bank):  # noqa: F811
    plan = _create_plan(bank)
    bank.session.get(SocialCampaign, uuid.UUID(plan["id"])).sources = plans.validate_sources(STORED)
    bank.session.commit()

    saved = bank.client.put(f"/api/socials/plans/{plan['id']}", json={"sources": {"notes": "Say the roast date."}})
    assert saved.status_code == 200, saved.text
    assert saved.json()["sources"] == {  # before: github False, website True, never_say [] (the defaults)
        "knowledge": True, "deliverables": True, "website": False, "github": True,
        "notes": "Say the roast date.", "never_say": ["cheap"],
    }

    switched = bank.client.put(f"/api/socials/plans/{plan['id']}", json={"sources": {"github": False, "never_say": []}})
    assert switched.status_code == 200, switched.text
    assert (switched.json()["sources"]["github"], switched.json()["sources"]["never_say"],
            switched.json()["sources"]["notes"]) == (False, [], "Say the roast date.")  # what a save sends still wins
