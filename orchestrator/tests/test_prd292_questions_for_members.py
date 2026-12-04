"""PRD-292 (owner's decision, 4 Dec 2026): questions are read by every workspace role and answered by
members too; approvals unchanged.

An agent's question is an approval grant of kind ``question`` (PRD-225). Against Postgres, through the
real ``api/approval_grants.py`` and ``api/activity.py`` routers for a Clerk-shaped caller of each role
(the caller stands in for the hybrid dependency; the gates are real and read the member rows), with
the fixtures and helpers of ``tests/test_prd266_editors_answer.py``:

* a member lists the questions (``kind=question``) and answers one, and dismisses one (deny); a grant
  on a question is still the 422 that names ``/answer``;
* a member never lists approvals (no kind, ``kind=approval``, any other kind) nor grants or denies one
  (403 ``ANSWERER_ONLY``), nor reaches an id the workspace does not hold as a question (403, never 404);
* a viewer lists the questions and never answers, dismisses or grants one (403
  ``QUESTION_ANSWERER_ONLY``); an editor is unchanged; a device bound to a member answers;
* an API key, an SDK key and the saas anonymous principal read and answer no question, through the
  routes and in the predicates;
* push: a question's ``needs_answer`` reaches a member, an approval's does not, a viewer neither;
  the fan-out names the event to ``recipients``;
* Needs you: a member's counts and stats include the open question and not the approval; a viewer's
  are unchanged (neither).
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from core.auth import workspace_admin as admin
from core.auth.dependencies import RequestContext, UserContext
from core.models.approval_grants import KIND_APPROVAL, KIND_QUESTION
from tests import test_prd266_editors_answer as editors
from tests.test_prd266_editors_answer import (
    GRANTS,
    OPTIONS,
    _NoQueries,
    _clerk_ctx,
    _client,
    _device_ctx,
    _grant,
    _person,
    _statuses,
)

# The editors-answer suite's fixtures, served here under their own names: its SAVEPOINT session, a
# seeded workspace, the recorded click side effects and the quiet stats counters.
db_session, ws, ran, quiet_stats = editors.db_session, editors.ws, editors.ran, editors.quiet_stats

QUESTION_EVENT, APPROVAL_EVENT, NEEDS_ANSWER = "question_pending", "approval_pending", "needs_answer"


def _as(db_session, ws, role):
    return _client(db_session, _clerk_ctx(ws, _person(db_session, ws, role)))


def _listed(response) -> set:
    return {grant["id"] for grant in response.json()["grants"]}


# --------------------------------------------------------------------------- a member answers questions


def test_a_member_lists_the_questions_and_answers_one(ws, db_session, ran):
    member = _as(db_session, ws, "member")
    question, approval = _grant(db_session, ws, KIND_QUESTION), _grant(db_session, ws, KIND_APPROVAL)

    listed = member.get(GRANTS, params={"kind": KIND_QUESTION})
    answered = member.post(f"{GRANTS}/{question}/answer", json={"option": OPTIONS[1]})

    assert (listed.status_code, answered.status_code) == (200, 200), (listed.text, answered.text)
    assert question in _listed(listed) and approval not in _listed(listed)
    assert {grant["kind"] for grant in listed.json()["grants"]} == {KIND_QUESTION}
    assert _statuses(db_session, question, approval) == ["granted", "pending"]
    assert ran.resumed == [question]


def test_a_member_dismisses_a_question_and_its_subject_is_not_failed(ws, db_session, ran):
    question = _grant(db_session, ws, KIND_QUESTION)

    dismissed = _as(db_session, ws, "member").post(f"{GRANTS}/{question}/deny")

    assert dismissed.status_code == 200, dismissed.text
    assert _statuses(db_session, question) == ["denied"]
    assert ran.failed == []  # a dismissed question leaves its subject parked (PRD-225)


def test_a_members_grant_on_a_question_is_still_the_answer_routes_422(ws, db_session, ran):
    question = _grant(db_session, ws, KIND_QUESTION)

    response = _as(db_session, ws, "member").post(f"{GRANTS}/{question}/grant")

    assert response.status_code == 422 and f"{GRANTS}/{question}/answer" in response.json()["detail"]
    assert _statuses(db_session, question) == ["pending"]


def test_a_device_bound_to_a_member_answers_a_question(ws, db_session, ran):
    question = _grant(db_session, ws, KIND_QUESTION)
    phone = _client(db_session, _device_ctx(ws, _person(db_session, ws, "member")))

    response = phone.post(f"{GRANTS}/{question}/answer", json={"answer_text": "Ranelagh, at nine"})

    assert response.status_code == 200, response.text
    assert _statuses(db_session, question) == ["granted"]


# --------------------------------------------------------------------------- approvals stay unchanged


@pytest.mark.parametrize("params", [{}, {"kind": KIND_APPROVAL}, {"kind": "tool"}],
                         ids=["no kind", "kind=approval", "kind=tool"])
def test_a_member_never_lists_approvals(ws, db_session, ran, params):
    _grant(db_session, ws, KIND_APPROVAL)

    response = _as(db_session, ws, "member").get(GRANTS, params=params)

    assert (response.status_code, response.json()["detail"]) == (403, admin.ANSWERER_ONLY)


def test_a_member_never_grants_or_denies_an_approval(ws, db_session, ran):
    member = _as(db_session, ws, "member")
    approval = _grant(db_session, ws, KIND_APPROVAL)

    refused = [member.post(f"{GRANTS}/{approval}/grant"), member.post(f"{GRANTS}/{approval}/deny"),
               member.post(f"{GRANTS}/{approval}/answer", json={"answer_text": "yes"})]

    assert [(r.status_code, r.json()["detail"]) for r in refused] == [(403, admin.ANSWERER_ONLY)] * 3
    assert _statuses(db_session, approval) == ["pending"]
    assert (ran.resumed, ran.failed) == ([], [])


def test_a_member_never_learns_which_ids_exist_beyond_the_questions(ws, db_session, seed_workspace, ran):
    elsewhere = uuid.UUID(seed_workspace())
    theirs = _grant(db_session, elsewhere, KIND_QUESTION)
    member = _as(db_session, ws, "member")

    for grant_id in (theirs, 2_000_000_000):
        response = member.post(f"{GRANTS}/{grant_id}/deny")
        assert (response.status_code, response.json()["detail"]) == (403, admin.ANSWERER_ONLY)
    assert _statuses(db_session, theirs) == ["pending"]


# --------------------------------------------------------------------------- a viewer reads only


def test_a_viewer_lists_the_questions_and_never_answers_dismisses_or_grants_one(ws, db_session, ran):
    viewer = _as(db_session, ws, "viewer")
    question, approval = _grant(db_session, ws, KIND_QUESTION), _grant(db_session, ws, KIND_APPROVAL)

    listed = viewer.get(GRANTS, params={"kind": KIND_QUESTION})
    refused = [viewer.post(f"{GRANTS}/{question}/answer", json={"option": OPTIONS[0]}),
               viewer.post(f"{GRANTS}/{question}/deny"), viewer.post(f"{GRANTS}/{question}/grant")]

    assert listed.status_code == 200, listed.text
    assert question in _listed(listed) and approval not in _listed(listed)
    assert [(r.status_code, r.json()["detail"]) for r in refused] == [(403, admin.QUESTION_ANSWERER_ONLY)] * 3
    assert viewer.get(GRANTS).status_code == 403
    assert _statuses(db_session, question, approval) == ["pending", "pending"]
    assert (ran.resumed, ran.failed) == ([], [])


def test_an_editor_is_unchanged(ws, db_session, ran):
    editor = _as(db_session, ws, "editor")
    question, approval = _grant(db_session, ws, KIND_QUESTION), _grant(db_session, ws, KIND_APPROVAL)

    assert {question, approval} <= _listed(editor.get(GRANTS))
    assert _listed(editor.get(GRANTS, params={"kind": KIND_QUESTION})) >= {question}
    assert editor.post(f"{GRANTS}/{approval}/deny").status_code == 200
    assert editor.post(f"{GRANTS}/{question}/answer", json={"option": OPTIONS[0]}).status_code == 200
    assert _statuses(db_session, question, approval) == ["granted", "denied"]


@pytest.mark.parametrize("role", ["member", "viewer"])
def test_a_member_or_viewer_reads_a_questions_own_words_not_its_records(ws, db_session, role):
    from services.question_reads import QUESTION_READER_FIELDS

    question = _grant(db_session, ws, KIND_QUESTION)
    reader = _as(db_session, ws, role).get(GRANTS, params={"kind": KIND_QUESTION}).json()["grants"]
    editor = _as(db_session, ws, "editor").get(GRANTS, params={"kind": KIND_QUESTION}).json()["grants"]

    card = next(grant for grant in reader if grant["id"] == question)
    assert set(card) <= set(QUESTION_READER_FIELDS)
    assert {"question_md", "options", "status"} <= set(card)
    assert not {"channel_refs", "details", "reason", "tool_name", "estimated_cost_usd"} & set(card)
    assert {"channel_refs", "details"} <= set(next(grant for grant in editor if grant["id"] == question))


# --------------------------------------------------------------------------- no workspace role


def _no_role(ws_id) -> list:
    return [
        RequestContext(workspace_id=ws_id, user=UserContext(id="api_key", system_role="admin"), auth_type="api_key"),
        RequestContext(workspace_id=ws_id, user=UserContext(id="sdk:7", system_role="service"), auth_type="sdk_key"),
        RequestContext(workspace_id=ws_id, user=UserContext(), auth_type="anonymous"),
    ]


@pytest.mark.parametrize("index", [0, 1, 2], ids=["api_key", "sdk_key", "saas_anonymous"])
def test_keys_and_the_saas_anonymous_read_and_answer_no_question(ws, db_session, ran, index):
    ctx = _no_role(ws)[index]
    client = _client(db_session, ctx)
    question = _grant(db_session, ws, KIND_QUESTION)

    listed = client.get(GRANTS, params={"kind": KIND_QUESTION})
    answered = client.post(f"{GRANTS}/{question}/answer", json={"option": OPTIONS[0]})

    assert (listed.status_code, listed.json()["detail"]) == (403, admin.QUESTION_READER_ONLY)
    assert (answered.status_code, answered.json()["detail"]) == (403, admin.QUESTION_ANSWERER_ONLY)
    assert _statuses(db_session, question) == ["pending"]
    assert admin.may_read_workspace_questions(_NoQueries(), ctx) is False
    assert admin.may_answer_workspace_questions(_NoQueries(), ctx) is False
    with pytest.raises(HTTPException) as refused:
        admin.require_workspace_question_reader(ctx=ctx, db=_NoQueries())
    assert (refused.value.status_code, refused.value.detail) == (403, admin.QUESTION_READER_ONLY)


def test_the_role_lists_widen_the_answerer_list_by_a_member_and_then_a_viewer():
    assert admin.WORKSPACE_ANSWERER_ROLES == ("owner", "admin", "editor")
    assert admin.WORKSPACE_QUESTION_ANSWERER_ROLES == ("owner", "admin", "editor", "member")
    assert admin.WORKSPACE_QUESTION_READER_ROLES == ("owner", "admin", "editor", "member", "viewer")


# --------------------------------------------------------------------------- push


def test_a_questions_push_reaches_a_member_and_an_approvals_does_not(ws, db_session):
    from services.push import recipients

    member, viewer, editor = (_person(db_session, ws, role) for role in ("member", "viewer", "editor"))
    question = set(recipients.recipients(db_session, ws, NEEDS_ANSWER, event_type=QUESTION_EVENT))
    approval = set(recipients.recipients(db_session, ws, NEEDS_ANSWER, event_type=APPROVAL_EVENT))
    unnamed = set(recipients.recipients(db_session, ws, NEEDS_ANSWER))

    assert member.pk in question and member.pk not in approval and member.pk not in unnamed
    assert editor.pk in question and editor.pk in approval
    assert viewer.pk not in question and viewer.pk not in approval
    assert recipients.recipients(db_session, ws, NEEDS_ANSWER, member.pk, event_type=QUESTION_EVENT) == [member.pk]


def test_the_question_rule_stands_in_only_for_its_own_push_type():
    from services.push import recipients

    roles = ("owner", "admin", "editor", "member", "viewer")
    assert [role for role in roles if recipients.EVENT_RULES[QUESTION_EVENT](role)] == list(roles[:4])
    assert [role for role in roles if recipients.ROLE_RULES[NEEDS_ANSWER](role)] == list(roles[:3])
    assert recipients._rule_for("review", QUESTION_EVENT) is recipients.ROLE_RULES["review"]


def test_the_fan_out_names_the_event_to_recipients(monkeypatch):
    from services.push import fanout

    asked = []
    monkeypatch.setattr(fanout, "recipients", lambda *args, **kwargs: asked.append(kwargs) or [])
    monkeypatch.setattr(fanout, "eligible_devices", lambda *args, **kwargs: [])
    event = fanout.PushEvent(workspace_id="ws", event_type=QUESTION_EVENT)

    fanout._push(SimpleNamespace(), event, sender=None)

    assert asked == [{"event_type": QUESTION_EVENT}]


# --------------------------------------------------------------------------- Needs you


def test_needs_you_counts_a_members_questions_and_not_their_approvals(ws, db_session, quiet_stats):
    from api import activity

    _grant(db_session, ws, KIND_QUESTION)
    _grant(db_session, ws, KIND_APPROVAL)
    seen = {}
    for role in ("member", "viewer", "editor"):
        client = _client(db_session, _clerk_ctx(ws, _person(db_session, ws, role)), activity)
        needs_you, stats = client.get("/api/activity/needs-you"), client.get("/api/activity/stats?period=1d")
        assert (needs_you.status_code, stats.status_code) == (200, 200), (needs_you.text, stats.text)
        counts, rows = needs_you.json()["counts"], needs_you.json()["rows"]
        seen[role] = (counts["question"], counts["approval"], len(rows["question"]), stats.json()["needs_attention"])

    assert seen == {"member": (1, 0, 1, 1), "viewer": (0, 0, 0, 0), "editor": (1, 1, 1, 2)}
