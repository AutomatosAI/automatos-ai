# ruff: noqa: F811 -- a fixture that is imported and then asked for by name
"""PRD-326: whether a signed build may still be used, where the database has not caught up with the clock or with a later rollback.

Nothing sweeps a change that ran out: it is written down on the next write. These tests read before that write."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from core.models.change_proposals import ChangeProposal
from core.models.pdlc_environments import PdlcEnvironmentPromotion
from tests.test_prd326_build_to_approve import (  # noqa: F401 -- the fixtures below are used by name
    DIGEST,
    HEAD,
    NEWER_DIGEST,
    _approve_what_is_shown,
    _card,
    _deliverables_table_guard,
    _envs_client,
    _grant,
    _offer,
    _one_person_may_do_it_all,
    _promote,
    _proposed,
    _release,
    _set_bridge,
    _signing_key,
    app,
    built,
    staged,
)

pytest_plugins = ("tests.helpers_prd320",)


@pytest.mark.parametrize("state, how", [
    ("drafted", {"runs_out": -5}), ("drafted", {"card": "denied"}), ("signed", {"runs_out": -5, "card": "granted"}),
    ("signed", {"card": "revoked"}),
])
def test_a_release_nobody_made_in_time_goes_nowhere_though_nothing_wrote_that_down(world, app, staged, state, how):
    asked = _proposed(world, state, **how)
    _release(world, app, staged.run_id, change_proposal_id=asked)
    typed = {"image_digest": DIGEST, "commit_sha": HEAD, "source_run_id": str(staged.run_id), "release_id": None}
    for env_name in ("dev", "stg", "prod"):
        assert _offer(world, app, env_name)["build"]["reason_code"] == "release_not_made"
    assert _promote(world, app, "dev", typed).status_code == 422
    with world.sessions() as db:
        assert db.get(ChangeProposal, asked).state == state  # looking wrote nothing


@pytest.mark.parametrize("how", [{"runs_out": -5, "card": "granted"}, {"card": "revoked"}])
def test_a_release_that_was_collected_and_never_heard_of_again_goes_nowhere(world, app, staged, how):
    """It may have been applied or not. An earlier release of the same image does not let it through either."""
    _release(world, app, staged.run_id, minutes_ago=60)
    _release(world, app, staged.run_id, minutes_ago=5, change_proposal_id=_proposed(world, "signed", collected=True, **how))
    for env_name in ("dev", "prod"):
        assert _offer(world, app, env_name)["build"]["reason_code"] == "build_withdrawn"


@pytest.mark.parametrize("how, usable", [({"runs_out": -5}, True), ({}, False)])
def test_a_rollback_that_was_asked_for_blocks_only_while_it_can_still_happen(world, app, staged, how, usable):
    _release(world, app, staged.run_id, change_proposal_id=_proposed(world, "verified"), rollback_proposal_id=_proposed(world, "drafted", **how))
    assert _offer(world, app, "prod")["build"]["available"] is usable


def test_a_rollback_of_an_older_release_takes_the_image_back_until_it_is_released_again(world, app, staged):
    """What counts is when the rollback was asked for, not when the release that it takes back was made."""
    older = {"minutes_ago": 60, "status": "rolled_back", "change_proposal_id": _proposed(world, "verified")}
    _release(world, app, staged.run_id, **older, rollback_proposal_id=_proposed(world, "verified"))
    _release(world, app, staged.run_id, minutes_ago=10)
    card = _card(world, staged.id)
    assert card["build"]["reason_code"] == "build_withdrawn"
    typed = {"image_digest": DIGEST, "commit_sha": HEAD, "source_run_id": str(staged.run_id), "release_id": None}
    assert _promote(world, app, "prod", typed, approval_grant_id=_grant(world, app)).status_code == 422
    assert _approve_what_is_shown(world, {**card, "build": typed}).status_code == 422
    _release(world, app, staged.run_id, minutes_ago=-1)
    assert _offer(world, app, "prod")["build"]["available"] is True


def test_a_pull_request_is_not_offered_where_none_can_be_opened(world, app, built, monkeypatch):
    for env_name in ("dev", "prod"):
        _set_bridge(world, app, env_name, "gitops_pr", gitops_repository="acme/gitops")
    assert _offer(world, app, "dev")["build"]["available"] is True
    monkeypatch.setattr("services.pdlc.build_to_approve.github_app_credential", lambda _db, _workspace_id: None)
    for env_name in ("dev", "prod"):
        build = _offer(world, app, env_name)["build"]
        assert build["reason_code"] == "github_not_connected" and "Tools & Integrations" in build["reason"]


def test_the_card_never_shows_another_builds_pull_request_nor_a_viewer_the_approval(world, app, staged):
    _release(world, app, staged.run_id)
    assert _approve_what_is_shown(world, _card(world, staged.id)).status_code == 200
    link = "https://github.com/acme/gitops/pull/9"
    with world.sessions() as db:
        promotion = db.query(PdlcEnvironmentPromotion).filter_by(workspace_id=world.id).one()
        promotion.gitops_pr_url = link
        db.commit()
    assert _card(world, staged.id)["pull_request"] == link
    listed = {who: _envs_client(world, who).get(f"/api/v1/pdlc/apps/{app.id}/promotions").json()["promotions"][0]
              for who in ("admin2", "viewer")}
    assert listed["admin2"]["approval_grant_id"] and listed["viewer"]["approval_grant_id"] is None
    with world.sessions() as db:
        later = datetime.now(timezone.utc) + timedelta(minutes=1)
        db.query(PdlcEnvironmentPromotion).filter_by(workspace_id=world.id).update({"image_digest": NEWER_DIGEST, "created_at": later})
        db.commit()
    assert _card(world, staged.id)["pull_request"] is None
