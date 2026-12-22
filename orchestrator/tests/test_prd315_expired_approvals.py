"""PRD-315 2.1: the approvals list says which pending approvals wait for nobody, by Needs you's own rule.

An approval nobody answered in time stays pending in its row, and so does one whose ticket was cancelled. Needs you
left both out of its number, while Governance drew them as pending with a Grant button. The list now marks them
(``stopped_waiting``), so what it leaves unmarked is what the number counts. Against Postgres.
"""
from __future__ import annotations

from datetime import timedelta
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from tests.test_f246_needs_you_counts_what_waits import NOW, night  # noqa: F401  (a workspace with every kind)
from tests.test_prd252_needs_you import engine  # noqa: F401  (the module's Postgres)

LIST_LIMIT = 200


@pytest.fixture
def listed(night, new_session, monkeypatch):  # noqa: F811
    """The list as a person who decides approvals reads it: ``listed(status=..., kind=...)``."""
    from api.approval_grants import list_grants

    monkeypatch.setattr("core.auth.workspace_admin.may_answer_workspace_approvals", lambda db, ctx: True)

    def read(**asked):
        ctx = NS(workspace_id=UUID(night.ws), user_id=1)
        return list_grants(ctx=ctx, db=new_session(), **{"status": "pending", "kind": "approval", **asked})["grants"]

    return read


def test_an_approval_that_waits_for_nobody_says_why(night, listed):  # noqa: F811
    why = {grant["id"]: grant.get("stopped_waiting") for grant in listed()}
    assert why == {night.grants.live: None, night.grants.lapsed: "expired", night.grants.on_cancelled: "ticket_ended"}


def test_what_still_waits_is_what_needs_you_counts(night, listed, new_session):  # noqa: F811
    from services.needs_you import needs_you

    waiting = {str(grant["id"]) for grant in listed() if "stopped_waiting" not in grant}
    counted = {row["id"] for row in needs_you(new_session(), UUID(night.ws))["rows"]["approval"]
               if row["source"] == "grant"}
    assert waiting == counted == {str(night.grants.live)}


def test_a_question_and_an_answered_approval_are_never_marked(night, listed, new_session):  # noqa: F811
    assert all("stopped_waiting" not in question for question in listed(kind="question"))  # one is past its time
    s = new_session()
    s.execute(text("UPDATE approval_grants SET status = 'denied' WHERE id = :id"), {"id": night.grants.lapsed})
    s.commit()
    denied = next(grant for grant in listed(status=None, kind=None) if grant["id"] == night.grants.lapsed)
    assert denied["status"] == "denied" and "stopped_waiting" not in denied


def test_expired_approvals_never_push_a_waiting_one_off_the_list(night, listed, new_session):  # noqa: F811
    s = new_session()
    s.execute(text("UPDATE approval_grants SET requested_at = :then WHERE id = :id"),
              {"then": NOW - timedelta(days=30), "id": night.grants.live})
    s.execute(text(
        "INSERT INTO approval_grants (workspace_id, subject_type, subject_id, status, kind, reason, details, "
        "requested_at, expires_at) SELECT CAST(:w AS uuid), 'tool_call', 'call:' || n, 'pending', 'approval', "
        "'Send the letter', CAST('{}' AS jsonb), :at, :exp FROM generate_series(1, :many) AS n"),
        {"w": night.ws, "at": NOW - timedelta(days=2), "exp": NOW - timedelta(days=1), "many": LIST_LIMIT})
    s.commit()

    grants = listed()
    assert len(grants) == LIST_LIMIT
    assert "stopped_waiting" not in next(grant for grant in grants if grant["id"] == night.grants.live)
    assert grants[0]["id"] in {night.grants.live, night.grants.on_cancelled}  # those still in time come first
