"""PRD-300 §5.9 (23 Dec 2026): an edit through ``PUT /api/workflow-templates/{id}`` holds the Playbook's row.

The edit keeps the ``changelog`` entries the server wrote for a key (``key_work_marks.keep_server_entries``), read
from the row it found. It now holds that row ``FOR UPDATE`` until it commits, as the recipes route does, so a write
the server makes meanwhile waits for it and is not lost; and the row's ``lock_version`` moves on with each edit, so
an edit made from an older read (``expected_version``, or ``If-Match``) is refused with 409 and changes nothing.

Real Postgres, through F277's workspace fixture.
"""
from __future__ import annotations

import pytest
from fastapi import HTTPException

import services.optimistic_lock as optimistic_lock
from tests import test_f277_a_playbook_is_found_by_the_number_the_list_shows as f277

cafe = f277.cafe  # F277's workspace with its playbooks, a fixture


def _edit(cafe, playbook, data):
    from api.workflow_templates import update_workflow_template

    return update_workflow_template(playbook.template_id, template_data=data, ctx=cafe.ctx, db=cafe.db)


def test_the_edit_holds_the_row_it_reads(cafe, monkeypatch):
    playbook = f277._playbook(cafe)
    held = []
    first_for_update = optimistic_lock.first_for_update
    monkeypatch.setattr(optimistic_lock, "first_for_update", lambda query: held.append(query) or first_for_update(query))

    _edit(cafe, playbook, {"description": "Welcome a new wholesale cafe."})

    assert len(held) == 1
    cafe.db.refresh(playbook)
    assert playbook.description == "Welcome a new wholesale cafe."


def test_each_edit_moves_the_lock_version_on_and_an_older_one_is_refused(cafe):
    playbook = f277._playbook(cafe)
    read_at = int(playbook.lock_version or 1)

    _edit(cafe, playbook, {"description": "First", "expected_version": read_at})
    with pytest.raises(HTTPException) as refused:
        _edit(cafe, playbook, {"description": "Second", "expected_version": read_at})

    assert refused.value.status_code == 409
    cafe.db.refresh(playbook)
    assert (playbook.description, playbook.lock_version) == ("First", read_at + 1)
