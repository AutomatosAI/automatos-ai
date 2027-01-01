"""Nobody is left without a next step: an app whose first check did not work, a refusal, a ticket that was not built, and a change that
waits for somebody else."""
from __future__ import annotations

import re
import uuid
from datetime import timedelta

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import pdlc_apps
from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.approval_grants import ApprovalGrant
from core.models.change_proposals import ChangeProposal
from core.models.core import BoardTask
from core.models.pdlc_releases import PdlcRelease
from services.pdlc import app_check, detect, plain_words
from services.workflow_engine import answers, store
from services.workflow_engine.checks import github as github_checks
from services.workflow_engine.checks.base import NoAnswer
from tests.helpers_pdlc_words import COMMIT, GitHub, Place, Queries, bell, db_session, done, tests_said as suite
from tests.test_pdlc_home import _session

FIXTURES = (bell, db_session)  # Used here by name.
FAILED = ("tests.test_login::test_sign_in",)
HOME, CHANGES, APPS = "/api/v1/pdlc/home", "/api/v1/pdlc/changes", "/api/v1/pdlc/apps"
PULL = "https://github.com/acme/portal/pull/42"
SECRET = "Bad credentials for ghs_secret at 10.0.0.1"
OURS = re.compile(r"PDLC app|_command|requires|confirm version|slug|\bPR\b|pull request URL|commit|Exception|workspace:|ghs_|10\.0\.0|<owner>|junit")


@pytest.fixture(autouse=True)
def _local(bell, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")


@pytest.fixture
def place(db_session):
    return Place(db_session)


@pytest.fixture
def github(monkeypatch):
    return GitHub(monkeypatch)


def _home(place, who="admin"):
    return place.client(who).get(HOME).json()


def _words(place, run, who="admin"):
    return place.client(who).get(f"{CHANGES}/{run.id}", params={"check_latest": False}).json()["in_words"]


def _apps(place, who="admin"):
    app = FastAPI()
    app.include_router(pdlc_apps.router)
    app.dependency_overrides.update({
        get_db: lambda: place.db, get_request_context_hybrid: place.client(who).app.dependency_overrides[get_request_context_hybrid]})
    return TestClient(app)


def _said(answer, status):
    assert answer.status_code == status, answer.text
    detail = answer.json()["detail"]
    said = detail["message"] if isinstance(detail, dict) else detail
    assert isinstance(said, str) and not OURS.search(said) and said.endswith("."), said
    return said


# --- a first check that did not work --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize(("main", "fix"), [
    ({"outcome": "failed", "failing_tests": list(FAILED), "tests_run": 5}, "has to fix"), ({"outcome": "no tests found"}, "how to run"),
    ({"outcome": "passed (uncounted)"}, "where its tests write their results"), ({"outcome": "could not check"}, "Check it again"),
    ({"outcome": "could not check", "why": "App check timed out"}, "more time"), ({"outcome": "could not check", "why": "Setup command failed"}, "set up"),
])
def test_an_app_that_is_not_working_says_what_to_do_and_can_be_checked_again(place, main, fix):
    place.app.main_baseline = main
    [app] = _home(place)["apps"]
    assert fix in app["fix"] and app["check_again"] == {"may": True, "why_not": None}
    assert app["failing"] == (["Sign in"] if main["outcome"] == "failed" else [])


def test_an_app_that_works_or_was_never_checked_has_nothing_to_fix(place):
    assert (_home(place)["apps"][0]["fix"], _home(place)["apps"][0]["check_again"]["may"]) == (None, True)
    place.app.main_baseline = {"outcome": "passed", "tests_run": 3}
    assert (_home(place)["apps"][0]["fix"], _home(place)["apps"][0]["failing"]) == (None, [])


def test_no_more_than_ten_failing_tests_are_named(place):
    place.app.main_baseline = {"outcome": "failed", "failing_tests": [f"tests.test_a::test_number_{at}" for at in range(14)], "tests_run": 50}
    assert _home(place)["apps"][0]["failing"] == [f"Number {at}" for at in range(10)]


def test_a_check_can_not_start_again_when_it_would_be_refused(place):
    place.app.main_baseline = {"outcome": "failed", "failing_tests": list(FAILED), "tests_run": 5}
    assert _home(place, "viewer")["apps"][0]["check_again"] == {"may": False, "why_not": "Your role in this workspace may only read this."}
    assert _home(place, "bob")["apps"][0]["check_again"]["may"] is True
    _session(place, place.app)
    going = _home(place)["apps"][0]
    assert (going["fix"], going["check_again"]["may"]) == (None, False) and "running" in going["check_again"]["why_not"]


def test_an_app_without_a_command_for_its_tests_says_who_can_give_it(place):
    place.app.check_command = " "
    [app] = _home(place)["apps"]
    assert app["check_again"]["may"] is False and "owner or admin" in app["check_again"]["why_not"] and "how to run its tests" in app["fix"]


def test_what_stopped_a_first_check_is_kept(place):
    answer = {**suite("could not check"), "log": "App check timed out. secret output"}
    assert app_check.record_main_baseline(place.db, place.app, answer)["why"] == "App check timed out"
    assert app_check.record_main_baseline(place.db, place.app, {**answer, "log": "boom"})["why"] is None
    app_check.record_main_baseline(place.db, place.app, answer)
    assert _home(place)["apps"][0]["text"] == "Not checked yet. The tests took too long, so we stopped them."


# --- a refusal says who does what, and where -------------------------------------------------------------------------------------------

def test_a_second_person_is_told_what_to_agree_to_and_where(place, github):
    first = place.client("admin").post(f"{CHANGES}/prove", json={"pr_url": PULL})
    said = _said(first, 409)
    assert first.json()["detail"]["needs_confirmation"] is True
    assert "someone else has to agree to how checks work here" in said and "other than Admin" in said
    assert "Assignments" in said and "Workflows" in said and "“Prove a pull request”" in said and "“Let version 1 run”" in said
    own = _said(place.client("bob").post(f"{CHANGES}/prove", json={"pr_url": PULL}), 409)
    assert "You can do that" in own and "“Let version 1 run”" in own
    detail = first.json()["detail"]
    store.let_run(place.db, place.workspace.id, uuid.UUID(detail["definition_id"]), detail["version"], place.people["bob"].id)
    place.db.commit()
    assert place.client("admin").post(f"{CHANGES}/prove", json={"pr_url": PULL}).status_code == 201


def test_the_same_for_a_ticket(place):
    ticket = _ticket(place)
    said = _said(place.client("admin").post(f"{CHANGES}/from-ticket", json={"app_id": str(place.app.id), "ticket_id": ticket.id}), 409)
    assert "how tickets are built here" in said and "“Take a ticket to a merge”" in said


@pytest.mark.parametrize(("body", "status", "says"), [
    ({"pr_url": "https://gitlab.com/acme/portal/-/merge_requests/5"}, 400, "Open the change on GitHub and copy its address"),
    ({"pr_url": "nonsense"}, 400, "Open the change on GitHub and copy its address"), ({}, 400, "address of the change"),
    ({"repo": "nonsense", "pull": 1}, 400, "acme/portal"), ({"pr_url": "https://github.com/acme/other/pull/1"}, 404, "Connect it on the Apps page"),
    ({"pr_url": PULL, "app_id": str(uuid.uuid4())}, 404, "no such app"), ({"pr_url": PULL, "expected_commit": "short"}, 400, "Start again"),
    ({"pr_url": PULL, "expected_commit": "9" * 40}, 409, "changed on GitHub"),
])
def test_why_a_check_did_not_start(place, github, body, status, says):
    assert says in _said(place.client("admin").post(f"{CHANGES}/prove", json=body), status)


@pytest.mark.parametrize("silent", ["GITHUB_GET_A_PULL_REQUEST", "GITHUB_LIST_COMMITS_ON_A_PULL_REQUEST"])
def test_what_github_said_goes_to_the_log(place, github, caplog, silent):
    github.says[silent] = SECRET
    assert "GitHub" in _said(place.client("admin").post(f"{CHANGES}/prove", json={"pr_url": PULL}), 422)
    assert SECRET in caplog.text
    github.says[silent] = "HTTP 403 Resource not accessible"
    said = _said(place.client("admin").post(f"{CHANGES}/prove", json={"pr_url": PULL}), 422)
    assert "read" in said and "write" not in said


def test_a_change_that_is_not_there_and_a_switched_off_workspace(place, github):
    assert _said(place.client("admin").get(f"{CHANGES}/{uuid.uuid4()}"), 404) == "There is no such change here."
    place.workspace.settings = {"pdlc_enabled": False}
    place.db.flush()
    assert "owner or admin" in _said(place.client("admin").post(f"{CHANGES}/prove", json={"pr_url": PULL}), 403)


def test_why_a_ticket_was_not_taken(place):
    def take(**body):
        return place.client("admin").post(f"{CHANGES}/from-ticket", json={"app_id": str(place.app.id), "ticket_id": 987654321, **body})

    assert _said(take(), 404) == "There is no such ticket here."
    assert _said(take(app_id=str(uuid.uuid4())), 404) == "There is no such app here."
    place.app.check_command = None
    assert "owner or admin" in _said(take(ticket_id=_ticket(place).id), 422)


@pytest.mark.parametrize(("body", "status", "says"), [
    ({"repository": "nonsense"}, 400, "acme/portal"), ({"folder": "../up"}, 400, "inside the repository"), ({"default_branch": "a b"}, 400, "branch"),
    ({"check_command": "pytest $(boom)"}, 400, "the command that runs its tests"), ({"repository": "acme/portal"}, 409, "connected already"),
    ({"owner_user_id": 1}, 400, "someone in this workspace"), ({"detected_config": {"sandbox_mode": "moon"}}, 400, "where its tests run"),
    ({"detected_config": {"deploy_credential_id": 1}}, 400, "sign-in for hosting"), ({"package_mirror_url": "ftp://x"}, 400, "package mirror"),
])
def test_why_an_app_was_not_connected(place, body, status, says):
    assert says in _said(_apps(place).post(APPS, json={"name": "New", "repository": "acme/new", **body}), status)


def test_only_an_owner_or_admin_sets_the_commands(place):
    said = _said(_apps(place, "bob").post(APPS, json={"name": "New", "repository": "acme/new", "check_command": "pytest"}), 403)
    assert "Only an owner or admin" in said


def test_why_nothing_was_found_in_a_repository(place, monkeypatch, caplog):
    def look(**body):
        return _apps(place).post(f"{APPS}/detect", json={"repository": "acme/new", **body})

    assert "branch" in _said(look(branch="a b"), 400)

    async def silent(*_args, **_rest):
        raise detect.DetectionError(f"Could not read acme/new: {SECRET}", "GitHub did not answer. Try again in a moment.")

    monkeypatch.setattr(pdlc_apps, "detect_app_from_github", silent)
    assert "GitHub did not answer" in _said(look(), 422) and SECRET in caplog.text


def test_detection_says_why_github_was_not_read(place, monkeypatch):
    class Reading:
        async def __aenter__(self):
            async def ask(*_args):
                raise NoAnswer("HTTP 404 not found")
            return ask

        async def __aexit__(self, *_problem):
            return False

    monkeypatch.setattr(github_checks, "reading", lambda _workspace: Reading())
    assert _said(_apps(place).post(f"{APPS}/detect", json={"repository": "acme/new"}), 422) == "GitHub can't find it, or does not let us see it."


# --- tickets ------------------------------------------------------------------------------------------------------------------------------

def _ticket(place, status="inbox"):
    row = BoardTask(workspace_id=place.workspace.id, title="Faster search", status=status, workspace_seq=int(uuid.uuid4().int % 1_000_000) + 1000)
    place.db.add(row)
    place.db.flush()
    return row


def _built(place, ticket, agree=None, *, by="alice", steps=None, **fields):
    facts = {"ticket": ticket.workspace_seq, "app": str(place.app.id), "repo": "acme/portal", "branch": "automatos/task-7", "base": "main"}
    because = {"source": "pdlc_ticket_to_merge", "ticket_id": ticket.id, "ticket_number": "APP-7"}
    begun = {"read-ticket": done({"title": "Faster search"}), "agree": done(agree or {"clear": False, "cannot-do": False})}
    return place.run("ticket", facts, because, {**begun, **(steps or {})}, by=by, **fields)


@pytest.mark.parametrize(("agree", "headline"), [
    ({"clear": False, "cannot-do": False}, "The ticket needs more detail"), ({"clear": True, "cannot-do": True}, "We could not build this")])
def test_a_ticket_that_was_not_built_waits_for_whoever_started_it(place, agree, headline):
    ticket = _ticket(place)
    run = _built(place, ticket, agree)
    [one] = _home(place, "alice")["waiting"]
    assert (one["run_id"], one["headline"], one["ticket"]) == (str(run.id), headline, {"href": f"/command-center/board?task_id={ticket.id}", "label": "Open the ticket"})
    assert _home(place, "bob")["waiting"] == []
    assert _words(place, run)["approve"]["why_not"] is None and _words(place, run)["approve"]["may"] is False
    _built(place, ticket, {"clear": True, "cannot-do": False}, state="running", ago=timedelta(minutes=1))
    assert _home(place, "alice")["waiting"] == []  # It was started again.


def test_a_ticket_that_is_done_or_gone_does_not_wait(place):
    ticket = _ticket(place)
    run = _built(place, ticket)
    ticket.status = "cancelled"
    place.db.flush()
    assert _home(place, "alice")["waiting"] == []
    place.db.delete(ticket)
    place.db.flush()
    assert _words(place, run)["ticket"] is None


def test_a_change_that_was_built_and_did_not_pass_still_says_why_not(place):
    run = _built(place, _ticket(place), {"clear": True, "cannot-do": False}, steps={
        "open-pr": done({"pull": 9, "commit": COMMIT}), "check-r1": done(suite("failed", failed=FAILED)), "final-check": done(suite("failed", failed=FAILED))})
    assert _words(place, run)["approve"]["why_not"]


def test_a_release_opens_the_ticket_that_it_is_signed_on(place):
    ticket, source = _ticket(place), place.check()
    release = place.run("release", {"app": str(place.app.id), "repo": "acme/portal", "source-run": str(source.id), "digest": "x"}, {
        "source": "pdlc_release_build", "source_run_id": str(source.id)}, {"verify-build": done({"verified": True})}, state="running")
    place.db.add(PdlcRelease(workspace_id=place.workspace.id, app_id=place.app.id, source_run_id=source.id, release_run_id=release.id, commit_sha=COMMIT,
                             image_digest="sha256:" + "a" * 64, status="pending"))
    place.db.flush()
    assert _words(place, release)["ticket"] is None
    change = ChangeProposal(workspace_id=place.workspace.id, task_id=ticket.id, executor_id="x", asked={}, state="drafted")
    place.db.add(change)
    place.db.flush()
    place.db.query(PdlcRelease).filter(PdlcRelease.release_run_id == release.id).one().change_proposal_id = change.id
    place.db.flush()
    assert _words(place, release)["ticket"]["href"].endswith(f"task_id={ticket.id}")
    assert _words(place, source)["ticket"] is None


# --- lists, sending back, and waiting for somebody else ----------------------------------------------------------------------------------------

def test_earlier_checks_are_in_words_with_as_many_queries_for_many_as_for_one(place):
    def counted():
        place.db.commit()
        with Queries(place.db) as seen:
            items = place.client("bob").get(CHANGES, params={"limit": 100}).json()["items"]
        assert seen.writes == []
        return items, seen.count

    run = place.check(waits=True, pull=1)
    items, few = counted()
    assert items[0]["in_words"] == _words(place, run, "bob") and items[0]["in_words"]["what"] == "Add card payments"
    for pull in range(2, 30):
        place.check(waits=True, pull=pull)
    items, many = counted()
    assert len(items) == 29 and many <= few + 2, (few, many)


def test_who_sent_it_back_and_whether_the_note_was_used(place, github):
    run = place.check(suite("failed", failed=FAILED))
    place.db.commit()

    def send(who, note):
        return place.client(who).post(f"{CHANGES}/{run.id}/send-back", json={"note": note}).json()

    first, second = send("bob", "Look at the login"), send("admin", "Mine")
    assert (first["note_added"], first["in_words"]["send_back"]["sent_by"]) == (True, "Bob")
    assert (second["note_added"], second["in_words"]["send_back"]["sent_by"]) == (False, "Bob")
    assert len(github.comments) == 1 and "Mine" not in github.comments[0]
    assert place.client("bob").get(f"{CHANGES}/{run.id}", params={"check_latest": False}).json()["in_words"]["send_back"]["sent_by"] == "Bob"


def test_a_safe_change_that_waits_for_someone_else_is_shown_to_whoever_made_it(place):
    run = place.check(waits=True)
    alice = _home(place, "alice")
    [one] = alice["checking"]
    assert (alice["waiting"], one["run_id"], one["headline"], one["verdict"]) == ([], str(run.id), "Waiting for someone else to approve", "safe")
    assert one["why"].endswith("It needs someone else's approval.")
    assert [one["run_id"] for one in _home(place, "bob")["waiting"]] == [str(run.id)] and _home(place, "bob")["checking"] == []
    assert _home(place, "viewer")["checking"] == []  # Not theirs.


# --- right after an answer, before the engine's next round ------------------------------------------------------------------------------------

def _answer(place, run, who, said, reason=None):
    card = place.db.query(ApprovalGrant).filter(ApprovalGrant.subject_id.like(f"{run.id}:%"), ApprovalGrant.status == "pending").order_by(ApprovalGrant.id).first()
    answers.answer(place.db, place.workspace.id, card.id, place.people[who].id, said, run_id=run.id, reason=reason)
    place.db.commit()


def test_after_the_last_yes_the_words_are_those_of_an_approved_change(place):
    run = place.check(waits=True, sensitive=True)
    place.card(run, "approve-standard-separate", number=2)
    _answer(place, run, "bob", answers.YES)
    assert _words(place, run)["next"][0] == "One more person approves it" and _words(place, run)["approve"]["may"] is True  # One more is needed.
    _answer(place, run, "admin", answers.YES)
    words = _words(place, run)
    assert (words["headline"], words["next"], words["approve"]["why_not"]) == ("Approved, and nearly done", ["Someone who works on the app's code merges it on GitHub"], "It is approved already.")
    assert words["approve"]["may"] is False and words["send_back"]["may"] is False


def test_after_a_no_the_words_are_those_of_a_refused_change(place):
    run = place.check(waits=True)
    _answer(place, run, "bob", answers.NO, "Too risky")
    words = _words(place, run)
    assert (words["verdict"], words["headline"], words["why"], words["next"]) == ("stopped", "Not approved", "Bob said no: “Too risky”.", [])
    assert (words["approve"]["may"], words["approve"]["why_not"]) == (False, "This check is over. Check it again first.")


@pytest.mark.parametrize("state", ["running", "failed"])
def test_a_plan_that_was_answered(place, state):
    agreed = {"clear": True, "cannot-do": False}
    yes, no = (_built(place, _ticket(place), agreed, steps={"agree-approval": {"state": "waiting"}}, state="running") for _ in range(2))
    for run in (yes, no):
        place.card(run, "agree-approval", sort="work", askers=())
    _answer(place, yes, "bob", answers.DONE)
    words = _words(place, yes)
    assert words["headline"] == "Being built" and "Someone says yes to the plan" not in words["next"]
    _answer(place, no, "bob", answers.NO, "Not this")
    no.state = state  # A plan that is refused fails the run, in the engine's next round.
    place.db.commit()
    assert (_words(place, no)["headline"], _words(place, no)["why"], _words(place, no)["next"]) == ("Stopped", "Bob said no: “Not this”.", [])


# --- one of something ------------------------------------------------------------------------------------------------------------------------

def test_one_of_something_is_said_as_one():
    notes = plain_words.ChangeFacts(kind="prove", state="finished", what="x", review=plain_words.REVIEW_NOTES, review_count=1)
    assert plain_words.review_words(notes) == "The review found 1 thing to look at. It does not have to be fixed first."
