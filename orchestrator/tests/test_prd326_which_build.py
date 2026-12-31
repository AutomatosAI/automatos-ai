"""PRD-326 (US-202): which of several builds is offered, and that one taken back, or asked about too late, goes nowhere.

The rows, gates and helpers are those of ``test_prd326_build_to_approve``."""

# ruff: noqa: F811 -- the fixtures are imported, and a test names the ones it takes
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from core.models.approval_grants import ApprovalGrant
from core.models.change_proposals import ChangeProposal
from core.models.pdlc_environments import PdlcEnvironmentPromotion
from services.changes.records import change_in
from services.pdlc.blueprint_lifecycle import _could_not_activate
from tests.test_prd326_build_to_approve import (  # noqa: F401 -- some are fixtures
    DIGEST,
    NEWER_DIGEST,
    _approve_what_is_shown,
    _card,
    _deliverables_table_guard,
    _grant,
    _offer,
    _one_person_may_do_it_all,
    _promote,
    _proposed,
    _release,
    _signing_key,
    app,
    built,
    staged,
)

pytest_plugins = ("tests.helpers_prd320",)


def test_a_rolled_back_image_does_not_come_back_through_its_older_release_nor_through_a_renewal(world, app, staged):
    older = _release(world, app, staged.run_id, minutes_ago=30)
    card = _card(world, staged.id)
    assert card["build"]["release_id"] == str(older) and _approve_what_is_shown(world, card).status_code == 200
    renewed = _approve_what_is_shown(world, card)
    assert renewed.status_code == 200 and renewed.json()["renewed"] is True
    _release(world, app, staged.run_id, minutes_ago=5, status="rolled_back")
    assert _approve_what_is_shown(world, card).status_code == 422


def test_a_second_release_that_nobody_signed_does_not_take_back_the_first(world, app, staged):
    older = _release(world, app, staged.run_id, minutes_ago=30)
    _release(world, app, staged.run_id, minutes_ago=5, change_proposal_id=_proposed(world, "declined"))
    build = _card(world, staged.id)["build"]
    assert build["release_id"] == str(older) and build["newer_build_note"].startswith("A newer build was not released.")


def test_a_newer_build_that_waits_to_be_signed_is_named(world, app, staged):
    _release(world, app, staged.run_id, minutes_ago=30)
    _release(world, app, staged.run_id, minutes_ago=5, image_digest=NEWER_DIGEST, status="awaiting_approval")
    build = _card(world, staged.id)["build"]
    assert build["image_digest"] == DIGEST and build["newer_build_note"].startswith("A newer build is waiting to be signed.")


@pytest.mark.parametrize("granted_by", ["admin2", None])
def test_a_build_with_an_approval_comes_before_a_newer_one_without(world, app, built, granted_by):
    grant_id = _grant(world, app, granted_by=granted_by)
    _release(world, app, built, minutes_ago=1, image_digest=NEWER_DIGEST)
    offer = _offer(world, app, "prod")
    assert offer["build"]["image_digest"] == DIGEST and offer["approval"]["approval_grant_id"] == grant_id
    note = offer["build"]["newer_build_note"]
    assert note.startswith("There is a newer build, but an approval was asked or given for this one. This one is older.")
    assert ("used or runs out, on " if granted_by else "turn that request down in the Command Center") in note
    assert _offer(world, app, "stg")["build"]["image_digest"] == NEWER_DIGEST  # no approval is needed there
    with world.sessions() as db:
        db.get(ApprovalGrant, grant_id).expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
        db.commit()
    offer = _offer(world, app, "prod")
    assert offer["build"]["image_digest"] == NEWER_DIGEST and offer["build"]["newer_build_note"] is None


def test_a_build_with_an_approval_is_found_behind_any_number_of_newer_ones(world, app, built):
    grant_id = _grant(world, app)
    for minutes in range(1, 13):
        _release(world, app, built, minutes_ago=0, image_digest=f"sha256:{minutes:064x}")
    offer = _offer(world, app, "prod")
    assert offer["build"]["image_digest"] == DIGEST and offer["approval"]["approval_grant_id"] == grant_id
    assert offer["build"]["newer_build_note"].startswith("There is a newer build, but an approval was asked or given for this one.")


def test_many_releases_of_another_image_with_an_approval_do_not_hide_it(world, app, built):
    grant_id = _grant(world, app)
    with world.sessions() as db:  # used, and not yet run out: it still names its image
        db.get(ApprovalGrant, _grant(world, app, image_digest=NEWER_DIGEST, commit_sha="e" * 40)).status = "granted"
        db.commit()
    for _ in range(22):
        _release(world, app, built, minutes_ago=0, image_digest=NEWER_DIGEST)
    offer = _offer(world, app, "prod")
    assert (offer["build"]["image_digest"], offer["approval"]["approval_grant_id"]) == (DIGEST, grant_id)


def test_looking_at_an_old_release_that_was_never_heard_of_again_does_not_take_back_a_newer_one(world, app, staged):
    lost = _proposed(world, "signed", collected=True, runs_out=-5)
    _release(world, app, staged.run_id, minutes_ago=30, change_proposal_id=lost)
    assert _card(world, staged.id)["build"]["reason_code"] == "build_withdrawn"
    _release(world, app, staged.run_id, minutes_ago=5)
    assert _card(world, staged.id)["build"]["available"] is True
    with world.sessions() as db:
        assert change_in(db, world.id, lost, now=datetime.now(timezone.utc)).state == "expired"  # opening its ticket writes down how it ended, now
        db.commit()
    assert _card(world, staged.id)["build"]["available"] is True


def test_asking_for_an_approval_that_is_not_needed_any_more_promotes_nothing(world, app, built):
    """The setting was turned off after the page was opened: the button that said "Ask for approval" must not deploy."""
    build = _offer(world, app, "stg")["build"]
    assert _offer(world, app, "stg")["approval"]["needed"] is False
    for more in ({}, {"approval_grant_id": _grant(world, app, env_name="stg")}):
        asked = _promote(world, app, "stg", build, request_approval=True, **more)
        assert asked.status_code == 409 and "nobody was asked and nothing was promoted" in asked.json()["detail"]
    with world.sessions() as db:
        assert db.query(PdlcEnvironmentPromotion).filter_by(workspace_id=world.id).count() == 0


def test_a_rollback_that_gets_stuck_still_takes_the_image_back(world, app, staged):
    """Two releases of one image: the older is rolled back after the newer one was made. That the rollback then fails changes nothing."""
    older = _proposed(world, "rolling_back")
    _release(world, app, staged.run_id, minutes_ago=30, change_proposal_id=older)
    _release(world, app, staged.run_id, minutes_ago=20)
    assert _card(world, staged.id)["build"]["reason_code"] == "build_withdrawn"
    with world.sessions() as db:
        db.get(ChangeProposal, older).state = "rollback_blocked"
        db.commit()
    assert _card(world, staged.id)["build"]["reason_code"] == "build_withdrawn"
    _release(world, app, staged.run_id, minutes_ago=-1)  # released again since
    assert _card(world, staged.id)["build"]["available"] is True


@pytest.mark.parametrize("problem, said", [
    (ValueError("It has no address."), "Failed to activate staging companion workflow: It has no address."),
    (RuntimeError("SELECT secret FROM table"), "Failed to activate staging companion workflow. The server's log says why."),
    (KeyError("internal"), "Failed to activate staging companion workflow. The server's log says why."),
])
def test_only_what_is_written_for_the_person_reaches_the_person(problem, said):
    refusal = _could_not_activate("staging", problem)
    assert (str(refusal), refusal.status_code) == (said, 409)
