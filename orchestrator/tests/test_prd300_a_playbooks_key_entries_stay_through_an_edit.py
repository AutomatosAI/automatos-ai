"""PRD-300 §5.9 (23 Dec 2026): a Playbook's ``changelog`` keeps the entries the server wrote for a key.

When a server key changes a Playbook, the server notes the key in its ``changelog`` (``key_work_marks``); the people
answerable for a version an agent saves on that Playbook are read from those notes. An edit through
``PUT /api/workflow-recipes/{id}`` or ``PUT /api/workflow-templates/{id}`` that sends a ``changelog``:

* keeps every entry the server wrote, whatever list it sends, or none;
* cannot add an entry of that kind of its own;
* keeps its own other entries as it sent them.

Real Postgres, through F277's workspace fixture.
"""
from __future__ import annotations

import pytest

from services.key_work_marks import keys_behind_playbook, with_server_entries
from tests import test_f277_a_playbook_is_found_by_the_number_the_list_shows as f277

cafe = f277.cafe  # F277's workspace with its playbooks, a fixture

KEYS_ENTRY = {"by": "sdk:00000000-0000-4000-8000-000000000301", "change": "steps", "at": "2026-12-23T09:00:00+00:00"}
FORGED = {"by": "sdk:00000000-0000-4000-8000-000000000999", "change": "steps", "at": "2026-12-23T10:00:00+00:00"}
PERSONS_NOTE = {"version": "1.1", "notes": "New welcome email"}


def _by_recipes_route(cafe, playbook, changelog):
    from api.workflow_recipes import update_workflow_recipe

    update_workflow_recipe(playbook.template_id, ctx=cafe.ctx, recipe_data={"changelog": changelog}, db=cafe.db)


def _by_templates_route(cafe, playbook, changelog):
    from api.workflow_templates import update_workflow_template

    update_workflow_template(playbook.template_id, template_data={"changelog": changelog}, ctx=cafe.ctx, db=cafe.db)


ROUTES = {"workflow-recipes": _by_recipes_route, "workflow-templates": _by_templates_route}


def _changed_by_a_key(cafe):
    playbook = f277._playbook(cafe)
    playbook.changelog = [KEYS_ENTRY]
    cafe.db.flush()
    return playbook


@pytest.mark.parametrize("route", sorted(ROUTES))
@pytest.mark.parametrize("sent", [[], None, "cleared"])
def test_an_edit_that_drops_a_keys_entry_keeps_it(cafe, route, sent):
    playbook = _changed_by_a_key(cafe)

    ROUTES[route](cafe, playbook, sent)

    cafe.db.refresh(playbook)
    assert playbook.changelog == [KEYS_ENTRY]
    assert keys_behind_playbook(playbook) == {KEYS_ENTRY["by"]}


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_an_edit_cannot_add_a_keys_entry_and_keeps_its_own_notes(cafe, route):
    playbook = _changed_by_a_key(cafe)

    ROUTES[route](cafe, playbook, [PERSONS_NOTE, FORGED, {**KEYS_ENTRY, "change": "name"}])

    cafe.db.refresh(playbook)
    assert playbook.changelog == [PERSONS_NOTE, KEYS_ENTRY]


def test_a_changelog_with_nothing_to_keep_is_kept_as_it_came():
    assert with_server_entries(None, [PERSONS_NOTE]) == [PERSONS_NOTE]
    assert with_server_entries([PERSONS_NOTE], None) is None
    assert with_server_entries([KEYS_ENTRY], [FORGED]) == [KEYS_ENTRY]
