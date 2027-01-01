"""PDLC's front page and a change in words, on Postgres: who sees what, and that nothing is called safe that is not known to be."""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest

from config import config
from core.models.pdlc_releases import PdlcRelease
from core.models.sandbox_sessions import SandboxSession
from core.workspaces.audit import AuditLog, AuditService
from services.pdlc import review_attestation
from services.pdlc.app_check import _check_task_id
from tests.helpers_pdlc_words import COMMIT, GitHub, NEWER, Place, Queries, bell, done, db_session, tests_said as suite

FIXTURES = (bell, db_session)  # Used here by name.
HOME, CHANGES = "/api/v1/pdlc/home", "/api/v1/pdlc/changes"
FAILED = ("tests.test_login::test_sign_in_with_saved_password", "tests.test_login::test_sign_in_after_reset")


@pytest.fixture(autouse=True)
def _local(bell, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")


@pytest.fixture
def place(db_session):
    return Place(db_session)


def _home(place, who="admin", other=None):
    answer = place.client(who, other).get(HOME)
    assert answer.status_code == 200, answer.text
    return answer.json()


def _words(place, run, who="admin", latest=False):
    answer = place.client(who).get(f"{CHANGES}/{run.id}", params={"check_latest": latest})
    assert answer.status_code == 200, answer.text
    return answer.json()["in_words"]


def _review(place, *, commit=COMMIT, blocking=0, found=0, pull=42, spoil=False):
    """A signed review of this pull request, as the reviewer leaves it in the audit log. ``spoil``: it says other than its own digest."""
    body = {"schema_version": "x", "forge": "github", "repo": "acme/portal", "pull": pull, "commit": commit, "branch": "main", "run_id": str(uuid.uuid4()),
            "verdict": {"blocking": blocking > 0, "blocking_count": blocking, "findings_count": found}}
    digest = review_attestation.sha256_text(review_attestation.canonical_json({**body, "pull": 0} if spoil else body))
    AuditService(place.db).add(
        place.workspace.id, None, review_attestation.ATTESTATION_ACTION, resource_type=review_attestation.ATTESTATION_RESOURCE_TYPE,
        resource_id=f"github:acme/portal#{pull}@{commit[:12]}", actor_type="system",
        details={**body, "attestation_sha256": digest})
    place.db.flush()


# --- the front page -------------------------------------------------------------------------------------------------------------

def test_an_empty_workspace_has_an_empty_front_page(db_session):
    place = Place(db_session)
    db_session.delete(place.app)
    db_session.flush()
    assert _home(place) == {"waiting": [], "waiting_total": 0, "checking": [], "apps": [], "finished": []}


def test_what_waits_the_most_urgent_first(place):
    safe = place.check(waits=True, pull=1, title="New address form")
    failed = place.check(suite("failed", failed=FAILED), pull=2, ago=timedelta(hours=3))
    cannot = place.check(suite("no tests found"), pull=3)
    page = _home(place)
    assert [one["run_id"] for one in page["waiting"]] == [str(failed.id), str(cannot.id), str(safe.id)]
    assert page["waiting_total"] == 3
    assert page["waiting"][0] == {
        "run_id": str(failed.id), "href": f"/pdlc/changes/{failed.id}", "app": {"id": str(place.app.id), "name": "Customer Portal"},
        "what": "Add card payments", "made_by": "Alice", "at": failed.ended_at.isoformat(), "verdict": "not_yet", "headline": "Don't release this yet",
        "why": "2 of its 48 tests failed: sign in with saved password and sign in after reset.", "action": "See what to do", "ticket": None}
    last = page["waiting"][2]
    assert (last["verdict"], last["headline"], last["action"]) == ("safe", "Ready to approve", "Review and approve")
    assert last["why"] == "When we checked it, none of its 48 tests failed. Nobody has looked for security problems. It needs your approval."


def test_a_change_waits_only_for_those_who_can_do_something(place):
    place.check(waits=True, pull=1)
    place.check(suite("failed", failed=FAILED), pull=2)
    assert _home(place, "bob")["waiting_total"] == 1  # Bob may approve, and the failed one is not his.
    alice = _home(place, "alice")["waiting"]  # Alice made both. She may not approve her own.
    assert [one["verdict"] for one in alice] == ["not_yet"]
    assert _home(place, "viewer")["waiting"] == []
    place.app.owner_user_id = place.people["viewer"].id
    assert [one["verdict"] for one in _home(place, "viewer")["waiting"]] == ["not_yet"]


def test_a_newer_check_of_the_same_pull_request_takes_the_place_of_the_older(place):
    old = place.check(suite("failed", failed=FAILED), ago=timedelta(hours=5))
    new = place.check(commit=NEWER, waits=True)
    page = _home(place)
    assert [one["run_id"] for one in page["waiting"]] == [str(new.id)]
    assert "checked again later" in _words(place, old)["why"]
    assert _words(place, old)["verdict"] == "not_yet"
    assert _words(place, old)["newest"]["href"] == f"/pdlc/changes/{new.id}" and _words(place, new)["newest"] is None


def test_a_safe_check_that_was_checked_again_is_not_safe_any_more(place):
    old = place.check(waits=True, ago=timedelta(hours=5))
    place.check(suite("failed", failed=FAILED))
    words = _words(place, old)
    assert words["verdict"] == "not_yet" and words["approve"]["may"] is False


def test_another_workspace_sees_nothing(place, db_session):
    run = place.check(suite("failed", failed=FAILED), waits=False)
    other = Place(db_session, "Other")
    theirs = _home(other)
    assert (theirs["waiting"], theirs["finished"], [one["name"] for one in theirs["apps"]]) == ([], [], ["Customer Portal"])
    assert theirs["apps"][0]["id"] == str(other.app.id)
    assert other.client("admin").get(f"{CHANGES}/{run.id}").status_code == 404
    assert other.client("admin").get(f"/api/v1/pdlc/apps/{place.app.id}/open-changes").status_code == 404
    assert place.client("admin", other).get(HOME).status_code == 403  # Not a member there.


def test_the_same_pull_request_number_of_another_app_is_another_change(place):
    other = place.add_app("Tracker", "acme/tracker")
    place.check(suite("failed", failed=FAILED), ago=timedelta(hours=5))
    place.check(app=other)
    assert _home(place)["waiting_total"] == 1


def test_runs_with_an_old_or_a_broken_record_do_not_break_the_page(place):
    place.run("prove", {}, {}, {})
    place.run("prove", {"app": str(uuid.uuid4()), "repo": "acme/gone", "pull": 5, "commit": COMMIT}, {"authors": None}, {"check": "not a step"}, state="running")
    place.run("prove", {"repo": "acme/portal", "pull": "x"}, {"authors": "alice"}, {"check": done({"outcome": "passed", "tests_run": None})})
    place.run("release", {"source-run": "none"}, {"source": "pdlc_release_build"}, {}, state="failed")
    place.run("ticket", {"ticket": 7, "base": "main"}, {"source": "pdlc_ticket_to_merge"}, {}, state="paused")
    page = _home(place)
    assert all(one["verdict"] != "safe" for one in (*page["waiting"], *page["checking"]))
    assert (page["waiting_total"], len(page["checking"])) == (3, 2)  # Three ended, and two go on.
    assert [one["headline"] for one in page["checking"]].count("Paused") == 1


def test_an_app_that_is_gone_leaves_its_changes_readable(place):
    run = place.check(suite("failed", failed=FAILED))
    place.db.delete(place.app)
    place.db.flush()
    words = _words(place, run)
    assert words["app"] is None
    assert words["check_again"] == {"may": False, "why_not": "This app is not connected any more."}


def test_reading_changes_nothing_and_asks_as_much_for_many_runs_as_for_one(place):
    def fill(numbers):
        for pull in numbers:
            app = place.add_app(f"App {pull}", f"acme/app-{pull}")
            place.check(waits=True, pull=pull, app=app)
            place.check(suite("failed", failed=FAILED), pull=pull + 1000, app=app)

    def counted():
        place.db.commit()
        place.db.expire_all()
        with Queries(place.db) as seen:
            _home(place)
        assert seen.writes == []
        assert not place.db.dirty and not place.db.new
        return seen.count

    fill(range(1, 3))
    few = counted()
    fill(range(10, 30))
    many = counted()
    # Expired rows of the test's own session are read back one by one, which a request's fresh session does not do.
    place.db.expunge_all()
    assert many <= few + 2, (few, many)


def test_no_more_than_the_page_shows_but_the_whole_number(place):
    for pull in range(1, 14):
        place.check(suite("failed", failed=FAILED), pull=pull)
    page = _home(place)
    assert (len(page["waiting"]), page["waiting_total"]) == (10, 13)


# --- the apps -------------------------------------------------------------------------------------------------------------------------

def _session(place, app, **fields):
    row = SandboxSession(
        workspace_id=place.workspace.id, task_id=_check_task_id(app.id, uuid.uuid4(), COMMIT), driver="docker", status="active", image_ref="x",
        owner_kind="app_baseline", active_exec_job_id="job", expires_at=datetime.now(timezone.utc) + timedelta(minutes=9), **fields)
    place.db.add(row)
    place.db.flush()
    return row


def test_how_each_app_stands(place):
    place.app.main_baseline = {"outcome": "passed", "tests_run": 48, "checked_at": "2026-12-19T10:00:00+00:00"}
    first = place.add_app("Labels", "acme/labels")
    _session(place, first)
    place.add_app("Orders", "acme/orders", main_baseline={"outcome": "failed", "failing_tests": ["a"], "tests_run": 5})
    place.add_app("Queue", "acme/queue")
    apps = _home(place)["apps"]
    assert [(one["name"], one["state"]) for one in apps] == [("Customer Portal", "working"), ("Labels", "checking"), ("Orders", "failing"), ("Queue", "not_checked")]
    assert apps[0] == {"id": str(place.app.id), "name": "Customer Portal", "href": f"/pdlc/apps/{place.app.id}", "state": "working", "commit": None,
                       "text": "Working. Its tests passed the last time we checked.", "at": "2026-12-19T10:00:00+00:00", "at_text": "Last checked",
                       "failing": [], "fix": None, "fix_in_settings": None, "check_again": {"may": True, "why_not": None}}
    assert (apps[3]["at"], apps[3]["at_text"]) == (None, None)


def test_an_app_says_when_it_was_last_released(place):
    at = datetime(2026, 12, 20, 9, 0, tzinfo=timezone.utc)
    place.db.add(PdlcRelease(workspace_id=place.workspace.id, app_id=place.app.id, commit_sha=COMMIT, image_digest="sha256:" + "a" * 64, status="released", released_at=at))
    place.db.flush()
    app = _home(place)["apps"][0]
    assert (datetime.fromisoformat(app["at"]), app["at_text"]) == (at, "Last released")


# --- finished ----------------------------------------------------------------------------------------------------------------------------

def test_what_was_finished_this_week(place):
    run = place.check(pull=1, title="Faster search")
    run.record = {**run.record, "steps": {**run.record["steps"], "approve-standard-separate": {"state": "done"}, "github-check": {"state": "done"}}}
    card = place.card(run, "approve-standard-separate")
    card.status, card.granted_by, card.granted_at = "granted", f"user:{place.people['bob'].id}", datetime.now(timezone.utc)
    place.check(suite("failed", failed=FAILED), pull=2)
    old = place.check(pull=3, title="Long ago", ago=timedelta(days=9))
    old.record = {**old.record, "steps": {**old.record["steps"], "approve-standard-separate": {"state": "done"}}}
    place.db.flush()
    assert _home(place)["finished"] == [{"text": "“Faster search” in Customer Portal was approved by Bob.", "at": run.ended_at.isoformat(), "href": f"/pdlc/changes/{run.id}"}]
    words = _words(place, run)
    assert (words["verdict"], words["headline"], words["approve"]["why_not"]) == ("finished", "Approved", "It is approved already.")


def test_a_release_and_its_change_are_one_line(place):
    source = place.check(pull=1, title="Faster search")
    release = place.run("release", {"app": str(place.app.id), "repo": "acme/portal", "source-run": str(source.id), "digest": "x"},
                        {"source": "pdlc_release_build", "source_run_id": str(source.id)}, {"verify-build": done({"verified": True})})
    place.db.add(PdlcRelease(workspace_id=place.workspace.id, app_id=place.app.id, source_run_id=source.id, release_run_id=release.id, commit_sha=COMMIT,
                             image_digest="sha256:" + "a" * 64, status="released", released_at=datetime.now(timezone.utc)))
    place.db.flush()
    [line] = _home(place)["finished"]
    assert line["text"] == "“Faster search” was released in Customer Portal."
    assert _words(place, release)["what"] == "Release of Faster search"
    assert _words(place, release)["headline"] == "Released"


# --- a change in words ----------------------------------------------------------------------------------------------------------------------

def test_a_passed_check_that_nobody_reviewed_says_so(place):
    words = _words(place, place.check(waits=True))
    assert words["verdict"] == "safe"
    states = {one["key"]: one["state"] for one in words["checked"]}
    assert states == {"tests": "ok", "asked_for": "unknown", "security": "unknown", "risk": "ok"}
    assert words["next"] == ["Someone approves it", "Someone who works on the app's code merges it on GitHub"]
    assert words["approve"] == {
        "may": True, "card_id": words["approve"]["card_id"], "why_not": None, "still_needed": 1, "answer": "yes", "confirm_not_author": False,
        "does": "When you approve, we tell GitHub. Someone still has to merge it there. Automatos does not release it: that is a separate step."}


@pytest.mark.parametrize(("review", "verdict", "text"), [
    ({}, "safe", "No security problems found."),
    ({"found": 2}, "safe", "The review left 2 remarks on this change. None of them has to be put right first."),
    ({"blocking": 1, "found": 1}, "not_yet", None), ({"commit": NEWER}, "could_not_check", None), ({"spoil": True}, "could_not_check", None),
])
def test_no_security_problems_only_after_a_clean_review_of_this_version(place, monkeypatch, review, verdict, text):
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", "k" * 48)
    run = place.check(waits=True)
    _review(place, **review)
    words = _words(place, run)
    said = {one["key"]: one for one in words["checked"]}["security"]
    assert words["verdict"] == verdict
    assert said["state"] == ("ok" if review == {} else said["state"]) and ("No security problems found" in said["text"]) == (review == {})
    if text and review:
        assert said["state"] == "note", said


@pytest.mark.parametrize(("integrity", "verdict"), [({"verdict": "ESCALATE"}, "not_yet"), ({"verdict": "ERROR"}, "could_not_check"), (None, "could_not_check"),
                                                    ({"verdict": "SOMETHING NEW"}, "could_not_check")])
def test_a_change_to_its_own_tests_is_not_safe(place, integrity, verdict):
    assert _words(place, place.check(waits=True, integrity=integrity))["verdict"] == verdict


def test_tests_that_were_not_counted_are_not_called_safe(place):
    words = _words(place, place.check(suite("passed (uncounted)")))
    assert (words["verdict"], words["checked"][0]["state"]) == ("could_not_check", "unknown")
    assert words["next"][0] == "Someone tells us, in the app's settings, where its tests write their results"


def test_a_newer_version_on_github_ends_safe(place, monkeypatch):
    run = place.check(waits=True)
    github = GitHub(monkeypatch)
    assert _words(place, run, latest=True)["verdict"] == "safe"
    github.says["GITHUB_GET_A_PULL_REQUEST"] = {"state": "open", "head": {"sha": NEWER}, "base": {"ref": "main"}}
    words = _words(place, run, latest=True)
    assert (words["verdict"], words["approve"]["may"], words["send_back"]["may"]) == ("not_yet", False, False)
    assert "has not been checked" in words["why"]
    github.says["GITHUB_GET_A_PULL_REQUEST"] = "HTTP 500"
    version = {one["key"]: one for one in _words(place, run, latest=True)["checked"]}["version"]
    assert version["text"] == "We could not ask GitHub whether this is still the newest version."


def test_who_may_not_approve_is_told_why(place):
    run = place.check(waits=True)
    assert _words(place, run, "alice")["approve"]["why_not"] == "You made or started this change, so someone else has to approve it."
    viewer = _words(place, run, "viewer")
    assert viewer["approve"]["may"] is False and viewer["approve"]["why_not"]
    assert viewer["check_again"]["why_not"] == "Your role in this workspace may only read this."
    assert _words(place, run, "bob")["approve"]["may"] is True


def test_the_page_and_the_answer_agree_on_who_may_approve(place):
    """What the words say is what ``answers`` does, also when the same person said yes to the other half."""
    from services.workflow_engine import answers

    run = place.check(waits=True, sensitive=True)
    second = place.card(run, "approve-standard-separate")
    place.db.commit()
    assert _words(place, run, "bob")["approve"]["still_needed"] == 2
    answers.answer(place.db, place.workspace.id, second.id, place.people["bob"].id, "yes", run_id=run.id)
    words = _words(place, run, "bob")["approve"]
    assert (words["may"], words["still_needed"], words["why_not"]) == (False, 1, "You said yes already. It needs one more person.")
    with pytest.raises(answers.NotYours):
        answers.answer(place.db, place.workspace.id, words["card_id"], place.people["bob"].id, "yes", run_id=run.id)
    assert _words(place, run, "admin")["approve"]["may"] is True


def test_an_author_without_a_link_is_asked_about(place):
    run = place.check(authors=("ghost-gh",))
    run.state, run.ended_at = "running", None
    run.record = {**run.record, "steps": {**run.record["steps"], "approve-standard-separate": {"state": "waiting"}}}
    place.card(run, "approve-standard-separate", askers=(), unlinked_authors=["ghost-gh"])
    words = _words(place, run, "bob")
    assert words["made_by"] == "ghost-gh" and words["approve"]["confirm_not_author"] is True


def test_titles_and_test_names_from_outside_are_one_plain_line(place):
    title = "Pay\u202e\n\n# <script>alert(1)</script> " + "x" * 400
    run = place.check(suite("failed", failed=("t::test_[a](http://evil.example)<img>`",)), title=title)
    words = _words(place, run)
    assert "\n" not in words["what"] and "\u202e" not in words["what"] and len(words["what"]) <= 200
    assert "http" not in words["why"] and "<" not in words["why"]


def test_a_ticket_that_is_being_built_says_where_it_is(place):
    facts = {"ticket": 7, "app": str(place.app.id), "repo": "acme/portal", "branch": "automatos/task-7", "base": "main"}
    because = {"source": "pdlc_ticket_to_merge", "ticket_id": 7, "ticket_number": "APP-7"}
    begun = {"read-ticket": done({"title": "Faster search"}), "agree": done({"clear": True, "cannot-do": False})}
    plan = place.run("ticket", facts, because, {**begun, "agree-approval": {"state": "waiting"}}, state="running")
    card = place.card(plan, "agree-approval", sort="work", askers=())
    words = _words(place, plan, "bob")
    assert (words["what"], words["made_by"], words["headline"], words["action"]) == ("Faster search", "Automatos", "Agree what to build first", "Read the plan")
    assert (words["approve"]["card_id"], words["approve"]["answer"], words["approve"]["does"]) == (card.id, "done", "When you say yes, we start building it, from this plan.")
    passed = place.run("ticket", facts, because, {**begun, "agree-approval": {"state": "done"}, "open-pr": done({"pull": 9, "commit": COMMIT}),
                                                  "check-r1": done(suite()), "verify-r1": {"state": "working"}}, state="running")
    assert (_words(place, passed)["verdict"], _words(place, passed)["send_back"]["may"]) == ("checking", False)
    unclear = place.run("ticket", facts, because, {**begun, "agree": done({"clear": False, "cannot-do": False}), "note-unclear": {"state": "done"}})
    assert _words(place, unclear)["headline"] == "The ticket needs more detail"


def test_the_shape_is_the_engines_own(db_session, monkeypatch):
    """A run that the real engine made says the same as one that ``Place.check`` wrote."""
    from tests import test_prd321_w1c_prove_pr_and_changes as engine

    ws, people, _app = engine._seed_workspace(db_session)
    from services.pdlc.approvals import set_approval_policy

    set_approval_policy(db_session, ws.id, "separate", people["admin"].id)
    version = engine.store.create(db_session, ws.id, engine.PROVE_PR_WORKFLOW_YAML, saved_by=people["admin"].id)
    engine.store.let_run(db_session, ws.id, version.definition_id, version.version, people["carol"].id)
    db_session.commit()
    engine._patch_pdlc_checks(monkeypatch, db_session, check_answer=suite(), posted_checks=[], risk_answer={
        "tier": "standard", "is_sensitive": False, "reasons": "Standard code change with no sensitive triggers.", "changed_tests": ""})
    monkeypatch.setattr(engine.pdlc_changes_api, "fetch_pr_metadata", engine._async_return(engine._pr_meta()))
    client = engine._client_for(db_session, ws.id, people["admin"])
    started = client.post(f"{CHANGES}/prove", json={"pr_url": "https://github.com/acme/checkout/pull/42"}).json()
    assert (started["in_words"]["verdict"], started["in_words"]["what"], started["in_words"]["made_by"]) == ("checking", "PR #42", "alice-gh")
    run = engine._drive_claims(db_session, uuid.UUID(started["run_id"]))
    run.record = {**run.record, "test_integrity": {"verdict": "ALLOW"}}  # The stand-in for the risk check does not write it.
    db_session.commit()
    words = engine._client_for(db_session, ws.id, people["bob"]).get(f"{CHANGES}/{run.id}?check_latest=false").json()["in_words"]
    assert (words["verdict"], words["approve"]["may"], words["approve"]["confirm_not_author"]) == ("safe", True, True)
    assert db_session.query(AuditLog).filter(AuditLog.workspace_id == ws.id, AuditLog.action == "pdlc_change:prove_started").count() == 1
