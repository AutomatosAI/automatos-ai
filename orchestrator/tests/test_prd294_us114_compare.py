"""PRD-294 Wave 1 (US-114, §4.4): two versions of a prompt compared, line by line.

* ``line_diff`` answers every line once, in reading order: ``same``, ``removed`` (the base only) or
  ``added`` (the other only); a changed line is its old line removed and its new line added.
* ``GET /api/admin/prompts/{id}/compare`` answers both versions' texts and the diff: by default the live
  version against the newest draft; any two versions of the prompt when named (``base``, ``other``).
  A version of another prompt is 404, as is a default with no draft to compare.
"""
from __future__ import annotations

import uuid

from core.services.prompt_history import line_diff
from tests.helpers_prd294_prompts import (  # noqa: F401 - fixtures used by name
    BASE, api, db_session, filled, settle, stored_prompt, version_id,
)

ONE = filled() + "\nKeep it short.\nAsk before you act."
TWO = filled() + "\nKeep it brief.\nAsk before you act.\nSay what you did."
THREE = filled() + "\nAsk before you act."


def test_line_diff_marks_each_line_same_removed_or_added_in_order():
    assert line_diff(ONE, TWO) == (
        ("same", filled()),
        ("removed", "Keep it short."), ("added", "Keep it brief."),
        ("same", "Ask before you act."),
        ("added", "Say what you did."),
    )
    assert line_diff(ONE, ONE) == tuple(("same", line) for line in ONE.splitlines())


def test_compare_defaults_to_the_live_version_against_the_newest_draft(api):  # noqa: F811
    prompt = stored_prompt(api.db, versions=[(ONE, "active"), (THREE, "draft"), (TWO, "draft")])
    settle(api.db)
    resp = api.client.get(f"{BASE}/{prompt.id}/compare")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert (body["base"]["version_number"], body["base"]["content"]) == (1, ONE)
    assert (body["other"]["version_number"], body["other"]["content"]) == (3, TWO)
    assert [(line["kind"], line["text"]) for line in body["lines"]] == list(line_diff(ONE, TWO))


def test_compare_takes_any_two_versions_of_the_prompt(api):  # noqa: F811
    prompt = stored_prompt(api.db, versions=[(ONE, "archived"), (TWO, "archived"), (THREE, "active")])
    settle(api.db)
    base, other = version_id(api.db, prompt.id, 3), version_id(api.db, prompt.id, 1)
    body = api.client.get(f"{BASE}/{prompt.id}/compare", params={"base": base, "other": other}).json()
    assert (body["base"]["version_number"], body["other"]["version_number"]) == (3, 1)
    assert [(line["kind"], line["text"]) for line in body["lines"]] == [
        ("same", filled()), ("added", "Keep it short."), ("same", "Ask before you act.")]


def test_compare_refuses_a_version_of_another_prompt_and_a_default_with_no_draft(api):  # noqa: F811
    prompt = stored_prompt(api.db, versions=[(ONE, "active")])
    other = stored_prompt(api.db, slug="auto-plan-mode")
    settle(api.db)
    foreign = version_id(api.db, other.id, 1)
    assert api.client.get(f"{BASE}/{prompt.id}/compare", params={"other": foreign}).status_code == 404
    assert api.client.get(f"{BASE}/{prompt.id}/compare").status_code == 404
    assert api.client.get(f"{BASE}/{uuid.uuid4()}/compare").status_code == 404
