"""The campaign write routes leave a plan alone, and a post's plan slot goes with its plan.

A plan is a ``social_campaigns`` row of kind ``plan``. The campaign routes loaded any row of the workspace, so
``PATCH /api/socials/campaigns/{plan_id}`` renamed an ended plan (the plan routes refuse it), the post routes put a
post into a plan with no slot or took one out leaving its ``slot_key`` behind. Now the three writes answer 404 for a
plan's id, and moving a post into a campaign, or out of one, clears its slot. The reads and the series approval
still take a plan's id (the Queue reads a plan's week through them). A post in a plan that has ended is not
moved into a campaign (409): an ended plan cannot change. A live plan's post still moves.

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
from api import socials_campaigns as api_campaigns  # noqa: E402
from core.models.socials import SocialPost  # noqa: E402
from tests.test_prd251_api import WS_A, _create  # noqa: E402
from tests.test_prd251bw2_plans import _create as _create_plan  # noqa: E402
from tests.test_prd251bw2_plans import bank  # noqa: E402,F401  (the fixture)

api = api_harness.api
CAMPAIGNS = "/api/socials/campaigns"
SLOT = "r1|2026-10-12|09:00"
NOT_FOUND = {"detail": "Campaign not found"}


def _plan_post(harness, plan_id):
    post = SocialPost(id=uuid.uuid4(), workspace_id=WS_A, created_by="u", title="Made", content_hash="0" * 64,
                      campaign_id=uuid.UUID(plan_id), slot_key=SLOT, status="needs_approval")
    harness.session.add(post)
    harness.session.commit()
    return post.id


def _stored(harness, post_id):
    harness.session.expire_all()
    post = harness.session.get(SocialPost, post_id)
    return str(post.campaign_id) if post.campaign_id else None, post.slot_key


def test_a_plans_id_is_not_found_to_the_campaign_writes(bank):  # noqa: F811
    plan = _create_plan(bank)
    assert bank.client.post(f"/api/socials/plans/{plan['id']}/end").status_code == 200
    loose = _create(bank)
    in_plan = _plan_post(bank, plan["id"])

    renamed = bank.client.patch(f"{CAMPAIGNS}/{plan['id']}", json={"name": "Renamed", "approval_mode": "series"})
    assert (renamed.status_code, renamed.json()) == (404, NOT_FOUND)    # before: 200, the ended plan renamed
    shown = bank.client.get(f"/api/socials/plans/{plan['id']}").json()
    assert (shown["name"], shown["approval_mode"]) == (plan["name"], "per_post")

    added = bank.client.post(f"{CAMPAIGNS}/{plan['id']}/posts/{loose['id']}")
    assert (added.status_code, added.json()) == (404, NOT_FOUND)        # before: 200, in the plan with no slot
    assert _stored(bank, uuid.UUID(loose["id"])) == (None, None)

    taken = bank.client.delete(f"{CAMPAIGNS}/{plan['id']}/posts/{in_plan}")
    assert (taken.status_code, taken.json()) == (404, NOT_FOUND)        # before: 200, out of the plan, its slot kept
    assert _stored(bank, in_plan) == (plan["id"], SLOT)

    assert bank.client.get(f"{CAMPAIGNS}/{plan['id']}").status_code == 200  # the reads still take a plan's id


def test_a_post_moved_into_a_campaign_or_out_of_one_leaves_its_slot_behind(bank):  # noqa: F811
    plan = _create_plan(bank)
    campaign = bank.client.post(CAMPAIGNS, json={"name": "Web Summit countdown"}).json()
    post_id = _plan_post(bank, plan["id"])

    moved = bank.client.post(f"{CAMPAIGNS}/{campaign['id']}/posts/{post_id}")
    assert moved.status_code == 200, moved.text
    assert (moved.json()["campaign_id"], moved.json()["slot_key"]) == (campaign["id"], None)  # before: the plan's slot

    bank.session.get(SocialPost, post_id).slot_key = SLOT  # a post moved before this fix, its old slot still on it
    bank.session.commit()
    taken = bank.client.delete(f"{CAMPAIGNS}/{campaign['id']}/posts/{post_id}")
    assert taken.status_code == 200, taken.text
    assert (taken.json()["campaign_id"], taken.json()["slot_key"]) == (None, None)  # before: slot_key kept
    assert _stored(bank, post_id) == (None, None)


def test_a_post_in_a_plan_that_has_ended_is_not_moved_into_a_campaign(bank):  # noqa: F811
    plan = _create_plan(bank)
    campaign = bank.client.post(CAMPAIGNS, json={"name": "Web Summit countdown"}).json()
    post_id = _plan_post(bank, plan["id"])
    assert bank.client.post(f"/api/socials/plans/{plan['id']}/end").status_code == 200

    moved = bank.client.post(f"{CAMPAIGNS}/{campaign['id']}/posts/{post_id}")
    assert (moved.status_code, moved.json()) == (409, {"detail": api_campaigns.IN_AN_ENDED_PLAN})  # before: 200
    assert _stored(bank, post_id) == (plan["id"], SLOT)
