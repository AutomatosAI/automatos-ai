"""PRD-294 Wave 1 (US-113, §4.4): reasons, the record, roll back to any version, Reset to default.

* Saving makes a draft, never a live version (an ``activate`` query is not read).
* Make live and Roll back need a reason: one line of at most 200 characters.
* Make live writes one ``system_prompt_changes`` row (versions, action, reason, the person's ``users.id``)
  and one ``audit_logs`` row (slug, versions, reason; never the text), committed together. When the audit
  row cannot be written neither is, and the version live before is still live.
* The database refuses a second live version of a prompt.
* Roll back reaches any earlier version (two back here); Reset to default saves the contract's text as a
  new live version.
* A draft can be deleted; an archived or live version cannot.

Routes on Postgres (``tests/helpers_prd294_prompts.py``); who may call them is
``test_prd294_us113_who_may_change.py``.
"""
from __future__ import annotations

import json

import pytest
from sqlalchemy.exc import IntegrityError

from core.models.system_prompts import SystemPromptVersion
from core.services.prompt_contracts import get_contract
from services import admin_audit
from tests.helpers_prd294_prompts import (  # noqa: F401 - fixtures used by name
    BASE, REASON, SLUG, api, audit_rows, changes, db_session, filled, settle, stored_prompt, version_id, versions,
)


def _make_live(api, prompt_id, number, reason=REASON):  # noqa: F811
    return api.client.post(f"{BASE}/{prompt_id}/versions/{version_id(api.db, prompt_id, number)}/activate",
                           json={"reason": reason})


def _two_versions(api):  # noqa: F811
    prompt = stored_prompt(api.db, versions=[(filled(), "active"), (filled(extra=" Be brief."), "draft")])
    settle(api.db)
    return prompt


def test_saving_makes_a_draft_even_when_asked_to_activate(api):  # noqa: F811
    prompt = stored_prompt(api.db)
    settle(api.db)
    resp = api.client.post(f"{BASE}/{prompt.id}/versions?activate=true", json={"content": filled(extra=" New.")})
    assert resp.status_code == 201 and resp.json()["status"] == "draft"
    assert resp.json()["created_by"] == str(api.admin.pk)
    assert versions(api.db, prompt.id) == [(1, "active"), (2, "draft")]


@pytest.mark.parametrize("body", [{}, {"reason": ""}, {"reason": "   "}, {"reason": "x" * 201},
                                  {"reason": "two\nlines"}])
def test_make_live_and_roll_back_need_a_one_line_reason(api, body):  # noqa: F811
    prompt = stored_prompt(api.db, versions=[(filled(), "archived"), (filled(), "active"), (filled(), "draft")])
    settle(api.db)
    draft, earlier = version_id(api.db, prompt.id, 3), version_id(api.db, prompt.id, 1)
    assert api.client.post(f"{BASE}/{prompt.id}/versions/{draft}/activate", json=body).status_code == 422
    assert api.client.post(f"{BASE}/{prompt.id}/rollback", json={**body, "version_id": earlier}).status_code == 422
    assert api.client.post(f"{BASE}/{prompt.id}/reset", json=body).status_code == 422
    assert versions(api.db, prompt.id) == [(1, "archived"), (2, "active"), (3, "draft")]
    assert changes(api.db, prompt.id) == [] and audit_rows(api.db, prompt.id) == []


def test_a_reason_of_200_characters_is_taken(api):  # noqa: F811
    prompt = _two_versions(api)
    assert _make_live(api, prompt.id, 2, reason="x" * 200).status_code == 200


def test_make_live_writes_the_change_row_and_the_audit_row_with_no_text(api):  # noqa: F811
    prompt = _two_versions(api)
    resp = _make_live(api, prompt.id, 2)
    assert resp.status_code == 200, resp.text
    assert (resp.json()["version_number"], resp.json()["status"]) == (2, "active")
    assert versions(api.db, prompt.id) == [(1, "archived"), (2, "active")]
    [change] = changes(api.db, prompt.id)
    assert (change.from_version, change.to_version, change.action, change.reason, change.made_by) == (
        1, 2, "make_live", REASON, api.admin.pk)
    [row] = audit_rows(api.db, prompt.id)
    assert (row.action, row.user_id, row.workspace_id) == ("prompts:make_live", api.admin.pk, api.ws)
    assert row.details == {"slug": SLUG, "from_version": 1, "to_version": 2, "reason": REASON,
                           "without_test": True, "test_run_id": None}  # no test run on that draft (D18)
    assert change.without_test is True
    written = json.dumps({column: str(getattr(row, column)) for column in row.__table__.columns.keys()})
    assert "Be brief." not in written and "You work as" not in written


def test_when_the_audit_row_cannot_be_written_nothing_changes(api, monkeypatch):  # noqa: F811
    prompt = _two_versions(api)
    monkeypatch.setattr(admin_audit, "audit_workspace", lambda workspace_id: None)  # no workspace to record in
    resp = _make_live(api, prompt.id, 2)
    assert resp.status_code == 503 and resp.json()["detail"].startswith("Nothing was changed")
    assert versions(api.db, prompt.id) == [(1, "active"), (2, "draft")]
    assert changes(api.db, prompt.id) == [] and audit_rows(api.db, prompt.id) == []


def test_the_database_refuses_a_second_live_version(db_session):  # noqa: F811
    prompt = stored_prompt(db_session)
    db_session.add(SystemPromptVersion(prompt_id=prompt.id, version_number=2, content=filled(), status="active"))
    with pytest.raises(IntegrityError):
        db_session.flush()
    db_session.rollback()


def test_roll_back_reaches_a_version_two_back_and_records_it(api):  # noqa: F811
    prompt = stored_prompt(api.db, versions=[(filled(extra=" One."), "archived"), (filled(extra=" Two."), "archived"),
                                             (filled(extra=" Three."), "active")])
    settle(api.db)
    resp = api.client.post(f"{BASE}/{prompt.id}/rollback",
                           json={"version_id": version_id(api.db, prompt.id, 1), "reason": REASON})
    assert resp.status_code == 200, resp.text
    assert resp.json()["content"] == filled(extra=" One.")
    assert versions(api.db, prompt.id) == [(1, "active"), (2, "archived"), (3, "archived")]
    [change] = changes(api.db, prompt.id)
    assert (change.from_version, change.to_version, change.action) == (3, 1, "roll_back")
    [row] = audit_rows(api.db, prompt.id)
    assert row.action == "prompts:roll_back" and row.details["to_version"] == 1


def test_roll_back_refuses_a_draft_and_the_live_version(api):  # noqa: F811
    prompt = _two_versions(api)
    for number in (1, 2):
        resp = api.client.post(f"{BASE}/{prompt.id}/rollback",
                               json={"version_id": version_id(api.db, prompt.id, number), "reason": REASON})
        assert resp.status_code == 409
    assert versions(api.db, prompt.id) == [(1, "active"), (2, "draft")]


def test_reset_to_default_saves_the_codes_text_as_a_new_live_version(api):  # noqa: F811
    prompt = stored_prompt(api.db, versions=[(filled(extra=" Mine."), "active")])
    settle(api.db)
    resp = api.client.post(f"{BASE}/{prompt.id}/reset", json={"reason": REASON})
    assert resp.status_code == 200, resp.text
    assert (resp.json()["version_number"], resp.json()["content"]) == (2, get_contract(SLUG).default)
    assert versions(api.db, prompt.id) == [(1, "archived"), (2, "active")]
    [change] = changes(api.db, prompt.id)
    assert (change.from_version, change.to_version, change.action, change.made_by) == (1, 2, "reset", api.admin.pk)
    assert [row.action for row in audit_rows(api.db, prompt.id)] == ["prompts:reset"]


def test_a_draft_can_be_deleted_and_an_archived_or_live_version_cannot(api):  # noqa: F811
    prompt = stored_prompt(api.db, versions=[(filled(), "archived"), (filled(), "active"), (filled(), "draft")])
    settle(api.db)
    for number in (1, 2):
        resp = api.client.delete(f"{BASE}/{prompt.id}/versions/{version_id(api.db, prompt.id, number)}")
        assert resp.status_code == 409
    assert api.client.delete(f"{BASE}/{prompt.id}/versions/{version_id(api.db, prompt.id, 3)}").status_code == 204
    assert versions(api.db, prompt.id) == [(1, "archived"), (2, "active")]


def test_the_changes_route_answers_the_record_newest_first(api):  # noqa: F811
    prompt = _two_versions(api)
    assert _make_live(api, prompt.id, 2).status_code == 200
    rollback = {"version_id": version_id(api.db, prompt.id, 1), "reason": "Back to the first"}
    assert api.client.post(f"{BASE}/{prompt.id}/rollback", json=rollback).status_code == 200
    listed = api.client.get(f"{BASE}/{prompt.id}/changes").json()
    assert [(c["action"], c["from_version"], c["to_version"], c["reason"]) for c in listed] == [
        ("roll_back", 2, 1, "Back to the first"), ("make_live", 1, 2, REASON)]
    assert {c["made_by"] for c in listed} == {api.admin.pk}
