"""PRD-320 US-105: the first checks. A stand-in GitHub answers as the workspace's connection does."""
from __future__ import annotations

import asyncio
import uuid
from datetime import timedelta

import pytest
from sqlalchemy import text

from config import config
from core.models.core import BoardTask
from services import ticket_pr_merge
from services.workflow_engine.checks import CATALOGUE, github
from services.workflow_engine.checks.base import Call, CheckFailed, NoAnswer
from tests.helpers_prd320 import MANAGE

pytest_plugins = ("tests.helpers_prd320",)

HEAD, LATER, SQUASHED = "a" * 40, "b" * 40, "c" * 40
RETARGETED = {"base": {"ref": "release", "repo": {"full_name": "acme/shop"}}}
MERGE_STEPS = """  - {id: read, title: Read it, check: github.pull-request, with: {repo: "${repo}", number: "${pull}"}}
  - {id: approve, title: Approve the change, after: [read], approval: [{from: [role:editor], requester_may_approve: true}]}
  - id: merge
    title: Merge it
    after: [approve]
    check: github.merge
    with: {repo: "${repo}", number: "${pull}", commit: "${read.commit}", into: "${read.into}"}
"""


class GitHub:
    """One pull request on GitHub, reached as the workspace's connection reaches it."""

    def __init__(self):
        self.pull = {"state": "open", "merged": False, "draft": False, "mergeable": True, "mergeable_state": "clean", "title": "Add a till",
                     "head": {"sha": HEAD, "ref": "till", "repo": {"full_name": "acme/shop"}}, "base": {"ref": "main", "repo": {"full_name": "acme/shop"}}}
        self.tests = [("completed", "success")]
        self.merges, self.down, self.loses_the_answer = [], False, False

    async def execute(self, *, action, params, **_):
        if self.down:
            return {"success": False, "error": "502 Bad Gateway"}
        if action == ticket_pr_merge.GET_PULL_REQUEST:
            return self._gives(self.pull)
        if action == ticket_pr_merge.LIST_CHECK_RUNS:
            runs = [{"name": f"check {n}", "status": status, "conclusion": how} for n, (status, how) in enumerate(self.tests)]
            return self._gives({"check_runs": runs, "total_count": len(runs)})
        self.merges.append(params)
        self.pull.update(merged=True, state="closed", merge_commit_sha=SQUASHED)
        if self.loses_the_answer:
            raise RuntimeError("the worker was killed here")
        return self._gives({"merged": True, "sha": SQUASHED})

    @staticmethod
    def _gives(answer):
        return {"success": True, "data": {"data": answer, "successful": True, "error": None}}


@pytest.fixture
def hub(monkeypatch):
    found = GitHub()
    monkeypatch.setattr(ticket_pr_merge, "_executor", lambda db: found)
    monkeypatch.setattr(ticket_pr_merge, "github_connected", lambda db, workspace_id: True)
    monkeypatch.setattr(config, "TICKET_APPROVE_MERGES_PR_REPOS", "acme/shop")
    return found


def call(name, workspace_id=None, step="one", run=None, **inputs):
    made = Call(workspace_id or uuid.uuid4(), run or uuid.uuid4(), step, inputs, None)
    return asyncio.run(CATALOGUE[name].do(made))


def pull(**more):
    return {"repo": "acme/shop", "number": 12, **more}


@pytest.mark.parametrize("tests, says", [
    ([("completed", "success"), ("completed", "skipped")], "passed"), ([("completed", "success"), ("in_progress", None)], "running"),
    ([("completed", "failure")], "failed"), ([], "none"),
])
def test_a_pull_request_is_read_with_its_tests(hub, tests, says):
    hub.tests = tests
    assert call("github.pull-request", **pull()) == {"state": "open", "tests": says, "commit": HEAD, "into": "main", "title": "Add a till"}


@pytest.mark.parametrize("change, state", [
    ({"draft": True}, "draft"), ({"state": "closed"}, "closed"), ({"state": "closed", "merged": True}, "merged"),
])
def test_the_state_of_a_pull_request(hub, change, state):
    hub.pull.update(change)
    assert call("github.pull-request", **pull())["state"] == state


def test_it_is_merged_at_the_commit_it_was_given(hub):
    assert call("github.merge", **pull(commit=HEAD, into="main")) == {"merged_as": SQUASHED}
    assert [(one["sha"], one["merge_method"], one["pull_number"]) for one in hub.merges] == [(HEAD, "squash", 12)]


@pytest.mark.parametrize("change, tests, says", [
    ({"head": {"sha": LATER, "ref": "till", "repo": {"full_name": "acme/shop"}}}, None, "is at bbbbbbbbbbbb now"),
    ({"head": {"sha": HEAD, "ref": "till", "repo": {"full_name": "evil/shop"}}}, None, "comes from another repository"),
    ({"mergeable_state": "blocked"}, None, "a required check or review has not passed"),
    ({"mergeable": False}, None, "conflicts"), ({"draft": True}, None, "draft"), ({"state": "closed"}, None, "closed on GitHub"),
    ({"state": "closed", "merged": True}, None, "merged it already, at another commit"),
    (RETARGETED, None, "goes into release now, not into main"),
    ({"state": "closed", "merged": True, **RETARGETED}, None, "or into another branch"),
    ({}, [("completed", "failure")], "did not pass"), ({}, [("in_progress", None)], "still running"), ({}, [], "no checks have reported"),
])
def test_what_stops_a_merge(hub, change, tests, says):
    hub.pull.update(change)
    hub.tests = hub.tests if tests is None else tests
    with pytest.raises(CheckFailed, match=says):
        call("github.merge", **pull(commit=HEAD, into="main"))
    assert hub.merges == []


@pytest.mark.parametrize("listed, says", [("", "no repository is set up"), ("acme/other", "acme/shop is not one of")])
def test_a_repository_the_install_does_not_list_is_never_merged(hub, monkeypatch, listed, says):
    monkeypatch.setattr(config, "TICKET_APPROVE_MERGES_PR_REPOS", listed)
    with pytest.raises(CheckFailed, match=says):
        call("github.merge", **pull(commit=HEAD, into="main"))
    assert hub.merges == []


def test_an_edition_that_merges_nothing_merges_nothing(hub, monkeypatch):
    from types import SimpleNamespace

    from core import editions

    monkeypatch.setattr(editions, "current", lambda: SimpleNamespace(core_pr_merge=False))
    with pytest.raises(CheckFailed, match="disabled in enterprise edition"):
        call("github.merge", **pull(commit=HEAD, into="main"))
    assert hub.merges == []


@pytest.mark.parametrize("name, more", [("github.pull-request", {}), ("github.merge", {"commit": HEAD, "into": "main"})])
def test_a_github_that_does_not_answer_is_no_answer(hub, name, more):
    hub.down = True
    with pytest.raises(NoAnswer, match="502"):
        call(name, **pull(**more))


def test_a_workspace_without_github_is_told_to_connect_it(hub, monkeypatch):
    monkeypatch.setattr(ticket_pr_merge, "github_connected", lambda db, workspace_id: False)
    with pytest.raises(CheckFailed, match="Connect it on Tools & Integrations"):
        call("github.pull-request", **pull())


@pytest.mark.parametrize("repo", ["acme", "acme/shop/../../evil/shop", "acme/shop?x=1", "https://github.com/acme/shop", "acme/shop#1", ""])
def test_only_a_repository_can_be_named(hub, repo):
    with pytest.raises(CheckFailed, match="is not a repository"):
        call("github.pull-request", repo=repo, number=12)


# --- in a run ---------------------------------------------------------------------------------------------------------------

def test_killed_between_the_merge_and_the_save_it_finds_the_merge(hub, world):
    run = world.start(MERGE_STEPS)
    world.go(run)
    world.answer(run, "approve", "admin")
    claim, = world.look(run).claims
    asyncio.run(CATALOGUE["github.merge"].do(claim.call))  # and the worker is gone before it saved anything
    world.later = timedelta(minutes=5)
    assert world.go(run).state == "finished" and len(hub.merges) == 1
    assert world.step(run, "merge")["answer"] == {"merged_as": SQUASHED}


def test_an_answer_that_is_lost_does_not_merge_twice(hub, world):
    hub.loses_the_answer = True
    run = world.start(MERGE_STEPS)
    world.go(run)
    world.answer(run, "approve", "admin")
    world.go(run)
    world.later = timedelta(minutes=5)
    assert world.go(run).state == "finished" and len(hub.merges) == 1


def test_an_editors_yes_alone_does_not_merge(hub, world):
    run = world.start(MERGE_STEPS)
    world.go(run)
    world.answer(run, "approve", "editor")
    world.go(run)
    assert hub.merges == [] and world.run(run).state == "running"
    world.answer(run, "approve", "admin")  # the extra yes, asked of the lowest role that may merge
    assert world.go(run).state == "finished" and len(hub.merges) == 1
    assert CATALOGUE["github.merge"].permission == MANAGE == ticket_pr_merge.MERGE_PERMISSION


# --- tickets ----------------------------------------------------------------------------------------------------------------

def number_of(world, title, **more):
    with world.sessions() as db:
        ticket = BoardTask(workspace_id=world.id, title=title, **{"status": "inbox", **more})
        db.add(ticket)
        db.commit()
        return f"#{ticket.workspace_seq:04d}"


def test_a_ticket_is_filed_once_for_a_step_however_often_it_is_asked(world):
    run = uuid.uuid4()
    first = call("ticket.file", world.id, run=run, title="Look at the till", about="It sticks")
    assert first == call("ticket.file", world.id, run=run, title="Look at the till", about="It sticks")
    assert first != call("ticket.file", world.id, run=run, step="two", title="Look at the till", about="It sticks")
    read_back = call("ticket.read", world.id, ticket=first["ticket"])
    assert read_back["title"] == "Look at the till"
    assert read_back["status"] == "inbox"
    assert "It sticks" in read_back["description"]
    assert "[BEGIN UNTRUSTED EXTERNAL DATA" in read_back["description"]
    with world.sessions() as db:
        assert db.execute(text("SELECT count(*) FROM board_tasks WHERE workspace_id = :ws"), {"ws": world.id}).scalar() == 2


def test_a_ticket_is_moved_and_moving_it_again_is_no_mistake(world):
    ticket = number_of(world, "Old one")
    for _ in range(2):
        assert call("ticket.move", world.id, ticket=ticket, to="closed") == {"status": "closed"}
    assert call("ticket.read", world.id, ticket=ticket.lstrip("#0"))["status"] == "closed"


def test_the_boards_own_refusals_hold(world):
    ticket = number_of(world, "Never worked on")
    with pytest.raises(CheckFailed, match="."):
        call("ticket.move", world.id, ticket=ticket, to="review")
    assert call("ticket.read", world.id, ticket=ticket)["status"] == "inbox"


def test_a_ticket_of_another_workspace_is_not_there(world):
    ticket = number_of(world, "Ours")
    for name, more in (("ticket.read", {}), ("ticket.move", {"to": "closed"})):
        with pytest.raises(CheckFailed, match="There is no ticket"):
            call(name, uuid.uuid4(), ticket=ticket, **more)


def test_only_a_merge_and_a_signed_change_change_something_outside():
    assert {name for name, check in CATALOGUE.items() if check.spec.changes} == {
        "github.merge",
        "github.commit-check",
        "github.open-draft-pr",
        "github.mark-pr-ready",
        "github.post-review",
        "github.resolve-review-thread",
        "github.review-check",
        "gitlab.post-review",
        "gitlab.resolve-discussion",
        "gitlab.review-check",
        "change.signed",
        "pdlc.commit-site-draft",
        "pdlc.deploy-preview",
        "pdlc.merge-site-pr",
        "pdlc.promote-preview",
        "pdlc.release-change",
    }
    assert github.MERGE.already is github.merged


def test_what_waits_for_me_in_the_chat_is_what_waits_for_the_person_who_asks(world):
    from modules.tools.discovery.board_waiting import whats_waiting

    run = world.start("  - {id: look, title: Look, people: ['person:%s'], does: Look at it}\n" % world.email("viewer"))
    world.go(run)
    with world.sessions() as db:
        assert whats_waiting(db, world.id, person=world.people["viewer"])["total"] == 1
        assert whats_waiting(db, world.id, person=world.people["editor2"])["total"] == whats_waiting(db, world.id)["total"] == 0
