"""Whose check it is when two apps share a repository, what GitHub says about a pull request now, and what must not be sent back."""
from __future__ import annotations

from datetime import timedelta

import pytest

from config import config
from tests.helpers_pdlc_words import COMMIT, NEWER, GitHub, Place, bell, db_session, tests_said as suite

FIXTURES = (bell, db_session)  # Used here by name.
FAILED = ("tests.test_login::test_sign_in",)
HOME, CHANGES = "/api/v1/pdlc/home", "/api/v1/pdlc/changes"
READ, LIST = "GITHUB_GET_A_PULL_REQUEST", "GITHUB_LIST_PULL_REQUESTS"


@pytest.fixture(autouse=True)
def _local(bell, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")


@pytest.fixture
def place(db_session):
    return Place(db_session)


@pytest.fixture
def github(monkeypatch):
    return GitHub(monkeypatch)


def _words(place, run, who="bob", latest=True):
    answer = place.client(who).get(f"{CHANGES}/{run.id}", params={"check_latest": latest})
    assert answer.status_code == 200, answer.text
    return answer.json()["in_words"]


def _pull(state="open", merged=False, sha=COMMIT):
    return {"state": state, "merged": merged, "head": {"sha": sha} if sha else {}, "base": {"ref": "main"}}


def _listed(number=42, sha=COMMIT):
    return {"items": [{"number": number, "title": "One", "user": {"login": "alice-gh"}, "updated_at": "2026-12-20T10:00:00Z", "head": {"sha": sha}}]}


# --- two apps in one repository --------------------------------------------------------------------------------------------------------

@pytest.fixture
def twin(place):
    return place.add_app("Admin Portal", place.app.repository, folder="admin")


def test_the_check_of_one_app_says_nothing_about_the_other(place, twin, github):
    failed = place.check(suite("failed", failed=FAILED))
    good = place.check(app=twin, waits=True)
    place.db.commit()
    assert {one["run_id"] for one in place.client("admin").get(HOME).json()["waiting"]} == {str(failed.id), str(good.id)}
    assert (_words(place, failed)["verdict"], "checked again" in _words(place, failed)["why"]) == ("not_yet", False)
    github.says[LIST] = _listed()

    def listed(app):
        return place.client("bob").get(f"/api/v1/pdlc/apps/{app.id}/open-changes").json()["items"][0]["last_check"]

    assert (listed(place.app)["run_id"], listed(place.app)["verdict"]) == (str(failed.id), "not_yet")
    assert (listed(twin)["run_id"], listed(twin)["verdict"]) == (str(good.id), "safe")


def test_sending_back_the_change_of_one_app_leaves_the_other(place, twin, github):
    ours, theirs = place.check(suite("failed", failed=FAILED)), place.check(suite("failed", failed=FAILED), app=twin)
    place.db.commit()
    assert place.client("bob").post(f"{CHANGES}/{ours.id}/send-back", json={"note": None}).status_code == 200
    assert _words(place, theirs)["send_back"]["may"] is True
    assert _words(place, ours)["headline"] == "Sent back to Alice"


@pytest.mark.parametrize("by", ["name", "id"])
def test_a_check_that_names_its_app_in_another_way_is_still_that_apps(place, twin, by):
    old = place.check(suite("failed", failed=FAILED))
    old.facts = {**old.facts, "app": getattr(place.app, by) if by == "name" else str(place.app.id).upper()}
    place.db.flush()
    place.check(waits=True)
    assert "checked again" in _words(place, old, latest=False)["why"]


def test_a_check_that_could_be_of_either_app_is_nobodys_and_never_safe(place, twin):
    unclear = place.check(waits=True)
    unclear.facts = {**unclear.facts, "app": place.app.repository}
    place.db.flush()
    older = [place.check(suite("failed", failed=FAILED), app=app, ago=timedelta(hours=5)) for app in (place.app, twin)]
    words = _words(place, unclear, latest=False)
    assert (words["app"], words["verdict"], words["send_back"]["may"]) == (None, "could_not_check", False)
    assert "We don't know which app" in words["why"] and "We don't know which app" in words["check_again"]["why_not"]
    assert all("checked again" not in _words(place, one, latest=False)["why"] for one in older)


# --- merged, closed, or no answer --------------------------------------------------------------------------------------------------------

def _nothing_to_press(words):
    assert [words[name]["may"] for name in ("approve", "send_back", "check_again")] == [False, False, False]
    assert all(words[name]["why_not"] for name in ("approve", "send_back", "check_again"))
    assert words["next"] == [] and words["action"] == "See what happened"


def test_a_change_that_was_merged_by_hand_is_not_waiting_for_a_yes(place, github):
    run = place.check(waits=True)
    github.says[READ] = _pull("closed", merged=True)
    words = _words(place, run)
    assert (words["verdict"], words["headline"], words["why"]) == (
        "finished", "Merged", "It was merged on GitHub, without an approval here. We have not released it.")
    _nothing_to_press(words)


def test_what_was_wrong_stays_said_when_it_was_merged_anyway(place, github):
    run = place.check(suite("failed", failed=FAILED))
    github.says[READ] = _pull("closed", merged=True, sha=NEWER)
    words = _words(place, run)
    assert words["headline"] == "Merged" and "It was changed after we checked it." in words["why"]
    github.says[READ] = _pull("closed", merged=True)
    words = _words(place, run)
    assert "1 of its 48 tests failed" in words["why"] and words["verdict"] == "stopped"  # Not shown as good news.


def test_a_change_that_was_closed_has_nothing_to_approve(place, github):
    run = place.check(waits=True)
    github.says[READ] = _pull("closed")
    words = _words(place, run)
    assert (words["verdict"], words["headline"]) == ("stopped", "Closed on GitHub")
    _nothing_to_press(words)


def test_an_approved_change_says_what_is_left_only_as_far_as_it_is_known(place, github):
    run = place.check()
    run.record = {**run.record, "steps": {**run.record["steps"], "approve-standard-separate": {"state": "done"}, "github-check": {"state": "done"}}}
    place.db.flush()
    assert "Someone still has to merge it there." in _words(place, run)["why"]
    github.says[READ] = _pull("closed", merged=True)
    assert _words(place, run)["why"] == "It was approved. It was merged on GitHub. We have not released it."
    unasked = _words(place, run, latest=False)
    assert "still has to" not in unasked["why"] and unasked["why"].endswith("Merging it happens there, not here.")
    github.says[READ] = "HTTP 500"
    assert "still has to" not in _words(place, run)["why"]


def test_without_an_answer_from_github_nothing_is_safe_and_nothing_can_be_approved(place, github):
    run = place.check(waits=True)
    for silence in ("HTTP 500", _pull(sha=None)):
        github.says[READ] = silence
        words = _words(place, run)
        assert (words["verdict"], words["headline"], words["approve"]["may"]) == ("could_not_check", "We can't tell if this is safe", False)
        assert "could not ask GitHub" in words["why"] and "Try again" in words["approve"]["why_not"]
        assert words["send_back"]["may"] is False
    github.says[READ] = _pull()
    assert (_words(place, run)["verdict"], _words(place, run)["approve"]["may"]) == ("safe", True)


def test_open_changes_without_a_newest_commit_are_not_called_safe(place, github):
    place.check(waits=True)
    place.db.commit()
    github.says[LIST] = _listed(sha=None)
    [one] = place.client("bob").get(f"/api/v1/pdlc/apps/{place.app.id}/open-changes").json()["items"]
    assert one["last_check"]["verdict"] == "could_not_check"


def test_the_front_page_says_safe_only_about_the_time_of_the_check(place):
    place.check(waits=True)
    [one] = place.client("bob").get(HOME).json()["waiting"]
    assert one["headline"] == "Ready to approve" and one["why"].startswith("When we checked it, none of its 48 tests failed.")


# --- after it was sent back, and what is not sent back ---------------------------------------------------------------------------------------

def test_a_change_that_was_sent_back_can_not_be_approved_by_someone_else(place, github):
    run = place.check(waits=True, integrity={"verdict": "ESCALATE"})
    place.db.commit()
    assert _words(place, run, "bob")["approve"]["may"] is True
    assert place.client("alice").post(f"{CHANGES}/{run.id}/send-back", json={"note": None}).status_code == 200  # She may not answer the card.
    words = _words(place, run, "bob")
    assert (words["approve"]["may"], words["action"]) == (False, "See what happened")
    assert words["approve"]["why_not"] == "It was sent back. Check it again when there is a new version."
    assert place.client("bob").get(HOME).json()["waiting"] == []


@pytest.mark.parametrize(("tests", "who"), [
    (suite("could not check", log="App has no check_command configured."), "settings"), (suite("could not check", log="App check timed out."), "settings"),
    (suite("could not check", log="Setup command failed (exit 1)."), "settings"), (suite("no tests found"), "settings"),
    (suite("passed (uncounted)"), "settings"), (suite("could not check", log="boom"), "Check it again"),
])
def test_what_is_ours_to_put_right_is_not_sent_to_whoever_made_it(place, github, tests, who):
    run = place.check(tests)
    place.db.commit()
    back = _words(place, run)["send_back"]
    assert back["may"] is False and back["preview"] == "" and who in back["why_not"]
    assert place.client("bob").post(f"{CHANGES}/{run.id}/send-back", json={"note": None}).status_code == 409
    assert github.comments == []


def test_the_comment_says_only_what_is_wrong_with_the_change(place, github):
    """A failed test is for whoever made it. A review that we could not confirm is not."""
    run = place.check(suite("failed", failed=FAILED), integrity=None)
    place.db.commit()
    assert "could not find out" in _words(place, run)["why"]
    assert place.client("bob").post(f"{CHANGES}/{run.id}/send-back", json={"note": None}).status_code == 200
    assert "could not find out" not in github.comments[0] and "1 of its 48 tests failed" in github.comments[0]
