"""Sending a change back, and an app's open changes, on Postgres with a stand-in for GitHub."""
from __future__ import annotations

import uuid

import pytest

from config import config
from core.models.approval_grants import ApprovalGrant
from core.models.workflow_definitions import WorkflowRun
from core.workspaces.audit import AuditLog
from tests.helpers_pdlc_words import COMMIT, GitHub, NEWER, Place, bell, db_session, tests_said as suite

FIXTURES = (bell, db_session)  # Used here by name.
FAILED = ("tests.test_login::test_sign_in_with_saved_password[x]", "tests.test_login::test_after_reset")
OURS, THEIRS = "GITHUB_CREATE_ISSUE_COMMENT", "GITHUB_CREATE_AN_ISSUE_COMMENT"


@pytest.fixture(autouse=True)
def _local(bell, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")


@pytest.fixture
def place(db_session):
    return Place(db_session)


@pytest.fixture
def github(monkeypatch):
    return GitHub(monkeypatch)


def _send(place, run, who="bob", note=None, other=None):
    return place.client(who, other).post(f"/api/v1/pdlc/changes/{run.id}/send-back", json={"note": note})


def _failed(place, **fields):
    run = place.check(suite("failed", failed=FAILED), **fields)
    place.db.commit()
    return run


def _sent_rows(place):
    return place.db.query(AuditLog).filter(AuditLog.workspace_id == place.workspace.id, AuditLog.action == "pdlc_change:sent_back").all()


def test_it_writes_one_comment_that_says_what_failed(place, github):
    run = _failed(place)
    before = place.client("bob").get(f"/api/v1/pdlc/changes/{run.id}?check_latest=false").json()["in_words"]["send_back"]
    assert (before["may"], before["to"], before["sent_at"]) == (True, "Alice", None)
    answer = _send(place, run, note="Please look at the reset.")
    assert answer.status_code == 200, answer.text
    [comment] = github.comments
    assert "- `tests.test_login::test_sign_in_with_saved_password[x]`" in comment and "2 of its 48 tests failed." in comment
    assert r"> Please look at the reset\." in comment
    assert before["preview"] in comment or before["preview"].split("\n")[0] in comment
    back = answer.json()["in_words"]["send_back"]
    assert (back["may"], back["sent_at"] is not None) == (False, True)
    [row] = _sent_rows(place)
    assert (row.user_id, row.resource_id, row.details["comment_url"]) == (
        place.people["bob"].id, str(run.id), "https://github.com/acme/portal/pull/42#issuecomment-9")
    assert "Please look" not in str(row.details)
    assert "sending_back" not in place.db.get(WorkflowRun, run.id).record


def test_twice_is_once(place, github):
    run = _failed(place)
    assert [_send(place, run).status_code, _send(place, run, "admin").status_code] == [200, 200]
    assert (len(github.comments), len(_sent_rows(place))) == (1, 1)
    again = _failed(place)  # A new check of the same version, which was sent back.
    assert _send(place, again).status_code == 200
    assert len(github.comments) == 1


def test_a_second_call_while_the_first_one_writes_waits(place, github):
    run = _failed(place)
    seen = []
    github.meanwhile[THEIRS] = lambda: seen.append(_send(place, run, "admin"))
    assert _send(place, run).status_code == 200
    assert [(one.status_code, one.json()["detail"]) for one in seen] == [(409, "It is being sent back right now. Look again in a moment.")]
    assert len(github.comments) == 1


def test_it_was_sent_by_someone_else_while_github_was_asked(place, github):
    run = _failed(place)
    seen = []
    github.meanwhile["GITHUB_GET_A_PULL_REQUEST"] = lambda: seen.append(_send(place, run, "admin").status_code)
    answer = _send(place, run)
    assert (answer.status_code, seen, len(github.comments), len(_sent_rows(place))) == (200, [200], 1, 1)
    assert answer.json()["in_words"]["send_back"]["sent_at"]


def test_a_new_version_can_be_sent_back_again(place, github):
    _send(place, _failed(place))
    github.says["GITHUB_GET_A_PULL_REQUEST"] = {"state": "open", "head": {"sha": NEWER}, "base": {"ref": "main"}}
    newer = place.check(suite("failed", failed=FAILED, commit=NEWER), commit=NEWER)
    place.db.commit()
    assert _send(place, newer).status_code == 200
    assert len(github.comments) == 2


@pytest.mark.parametrize(("error", "status", "words"), [
    ("Resource not accessible by integration (HTTP 403) token=ghs_secret", 502, "GitHub does not let us do that."),
    ("HTTP 404 Not Found", 502, "GitHub can't find it"), ("boom at 10.0.0.1", 502, "GitHub did not say that it took the comment"),
])
def test_when_github_refuses_nothing_is_noted_and_it_can_be_tried_again(place, github, error, status, words):
    run = _failed(place)
    good, github.says[THEIRS] = github.says[THEIRS], error
    answer = _send(place, run)
    assert answer.status_code == status and answer.json()["detail"].startswith(words)
    assert "secret" not in answer.text and "10.0.0.1" not in answer.text
    assert _sent_rows(place) == []
    github.says[THEIRS] = good
    assert _send(place, run).status_code == 200


def test_without_a_connection_it_says_to_connect(place, monkeypatch):
    from core.composio import gate
    from services import native_github

    monkeypatch.setattr(native_github, "find_workspace_github_app", lambda *_a: None)
    monkeypatch.setattr(gate, "composio_allowed", lambda: False)
    run = _failed(place)
    answer = _send(place, run)
    assert (answer.status_code, answer.json()["detail"]) == (424, "GitHub is not connected. Connect it under Tools, and then try again.")


def test_the_github_app_gets_its_own_name_for_the_call(place, github, monkeypatch):
    from services.workflow_engine.checks import github as github_checks

    monkeypatch.setattr(github_checks, "NativeGitHubExecutor", GitHub)
    github.says[OURS] = github.says.pop(THEIRS)
    assert _send(place, _failed(place)).status_code == 200
    [(action, params)] = [one for one in github.asked if "COMMENT" in one[0]]
    assert (action, params["pull_number"], params["owner"], params["repo"]) == (OURS, 42, "acme", "portal")


def test_the_approval_that_waits_gets_a_no_from_who_may_give_it(place, github):
    run = place.check(waits=True, integrity={"verdict": "ESCALATE"})
    place.db.commit()
    answer = _send(place, run, "bob")
    assert answer.status_code == 200, answer.text
    assert place.db.query(ApprovalGrant).filter(ApprovalGrant.subject_id.like(f"{run.id}:%")).one().status != "pending"
    place.db.expire_all()
    ended = place.client("bob").get(f"/api/v1/pdlc/changes/{run.id}?check_latest=false").json()["in_words"]
    assert ended["verdict"] != "safe" and ended["approve"]["may"] is False


def test_the_maker_may_send_back_and_the_approval_stays_open(place, github):
    run = place.check(waits=True, integrity={"verdict": "ESCALATE"})
    place.db.commit()
    assert _send(place, run, "alice").status_code == 200
    assert place.db.query(ApprovalGrant).filter(ApprovalGrant.subject_id.like(f"{run.id}:%")).one().status == "pending"


def test_what_may_not_be_sent_back(place, github, db_session):
    run = _failed(place)
    assert _send(place, run, "viewer").status_code == 403
    assert _send(place, run, None).status_code in (401, 403)
    other = Place(db_session, "Other")
    assert other.client("admin").post(f"/api/v1/pdlc/changes/{run.id}/send-back", json={"note": None}).status_code == 404
    assert _send(place, type("Run", (), {"id": uuid.uuid4()})).status_code == 404
    good = place.check(waits=True, pull=2)
    place.db.commit()
    assert (_send(place, good).status_code, _send(place, good).json()["detail"]) == (409, "Nothing is wrong with it, so there is nothing to send back.")
    assert _send(place, run, note="x" * 1001).status_code == 422
    assert github.comments == []


def test_a_newer_version_or_a_closed_one_is_not_written_on(place, github):
    run = _failed(place)
    github.says["GITHUB_GET_A_PULL_REQUEST"] = {"state": "open", "head": {"sha": NEWER}, "base": {"ref": "main"}}
    assert _send(place, run).status_code == 409
    github.says["GITHUB_GET_A_PULL_REQUEST"] = {"state": "closed", "merged": True, "head": {"sha": COMMIT}, "base": {"ref": "main"}}
    assert _send(place, run).json()["detail"] == "It is merged already."
    assert github.comments == [] and _sent_rows(place) == []


def test_text_from_outside_cannot_call_anyone_or_make_a_link(place, github):
    run = place.check(suite("failed", failed=("t::`@octocat` [x](https://evil.example)",)), title="@everyone # Big")
    place.db.commit()
    assert _send(place, run, note="@acme/team ![x](https://evil.example/p.png) <img>").status_code == 200
    [comment] = github.comments
    outside = "\n".join(line for line in comment.splitlines() if not line.startswith("- `"))
    assert "@everyone" not in outside and "@acme" not in outside and "](" not in outside and "https://evil" not in outside


# --- an app's open changes ---------------------------------------------------------------------------------------------------------------

def _pull(number, at, title="A change", login="alice-gh", sha=COMMIT):
    return {"number": number, "title": title, "user": {"login": login}, "updated_at": at, "head": {"sha": sha}}


def _open(place, who="bob"):
    return place.client(who).get(f"/api/v1/pdlc/apps/{place.app.id}/open-changes")


def test_open_changes_with_what_our_last_check_said(place, github):
    checked = _failed(place, pull=2)
    stale = place.check(pull=3)
    place.db.commit()
    github.says["GITHUB_LIST_PULL_REQUESTS"] = {"items": [
        _pull(1, "2026-12-01T10:00:00Z", "Old\n\u202e<b>", "someone"), _pull(2, "2026-12-20T10:00:00Z"), _pull(3, "2026-12-19T10:00:00Z", sha=NEWER), {"number": "bad"}]}
    answer = _open(place, "viewer")
    assert answer.status_code == 200, answer.text
    items = answer.json()["items"]
    assert [one["pull"] for one in items] == [2, 3, 1]
    assert {name: items[0][name] for name in ("title", "made_by", "updated_at")} == {
        "title": "A change", "made_by": "Alice", "updated_at": "2026-12-20T10:00:00+00:00"}
    assert (items[0]["last_check"]["run_id"], items[0]["last_check"]["verdict"]) == (str(checked.id), "not_yet")
    assert (items[1]["last_check"]["run_id"], items[1]["last_check"]["verdict"]) == (str(stale.id), "not_yet")  # GitHub has a newer version.
    assert (items[2]["last_check"], items[2]["title"], items[2]["made_by"]) == (None, "Old <b>", "someone")


def test_no_more_than_thirty_open_changes(place, github):
    github.says["GITHUB_LIST_PULL_REQUESTS"] = {"items": [_pull(one, f"2026-12-{one % 28 + 1:02d}T10:00:00Z") for one in range(1, 60)]}
    items = _open(place).json()["items"]
    assert len(items) == 30 and items == sorted(items, key=lambda one: one["updated_at"], reverse=True)


def test_open_changes_when_github_says_no(place, github):
    github.says["GITHUB_LIST_PULL_REQUESTS"] = "Bad credentials 401 token=ghs_secret"
    answer = _open(place)
    assert answer.status_code == 502 and "secret" not in answer.text and "does not let us" in answer.json()["detail"]
