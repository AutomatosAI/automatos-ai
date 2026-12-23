"""PRD-307 §4.3: the versions of a workspace's own prompt through their routes: save a draft, make it live, roll
back, delete a draft; who may; and that a workspace never reaches another's.

Postgres (``tests/helpers_prd307_prompts.py``).
"""
from __future__ import annotations

import uuid

import pytest

from core.models.workspace_prompts import ACTION_EDIT, WorkspacePromptVersion
from core.services.prompt_check import PROMPT_TEXT_MAX_CHARS
from core.services.prompt_versions import ONLY_A_DRAFT_GOES_LIVE, ONLY_A_DRAFT_IS_DELETED, ONLY_AN_EARLIER_VERSION
from tests.helpers_prd307_prompts import (  # noqa: F401 - fixtures used by name
    BASE, REASON, World, db_session, persona_url, said, step_url, world,
)

FIRST = "You are Ada."
SECOND = "You are Ada. Be brief."
THIRD = "You are Ada. Be warm."


def _activate(world, url, version_id, status=200):  # noqa: F811
    answer = world.client.post(f"{url}/versions/{version_id}/activate", json={"reason": REASON})
    assert answer.status_code == status, answer.text
    return answer.json()


def _roll_back(world, url, version_id, status=200):  # noqa: F811
    answer = world.client.post(f"{url}/rollback", json={"version_id": str(version_id), "reason": REASON})
    assert answer.status_code == status, answer.text
    return answer.json()


# ── the life of a persona's versions ────────────────────────────────────────

def test_a_prompt_nobody_has_changed_reads_as_it_is_and_has_no_versions(world):  # noqa: F811
    ada = world.agent(FIRST)
    assert world.client.get(persona_url(ada)).json() == {
        "target_kind": "agent_persona", "target_id": str(ada.id), "name": "Ada", "content": FIRST,
        "active_version_number": None, "draft_version_number": None, "version_count": 0, "case_keys": ["message"],
        "max_chars": PROMPT_TEXT_MAX_CHARS, "needs_passing_test": False}
    for path in ("versions", "changes", "cases", "runs"):
        assert world.client.get(f"{persona_url(ada)}/{path}").json() == []
    assert world.persona_history(ada) == [], "reading writes nothing"


def test_a_draft_changes_nothing_until_it_is_made_live_with_a_reason(world):  # noqa: F811
    warm = world.persona("Be warm.")
    ada = world.agent(persona_id=warm.id)
    url = persona_url(ada)

    draft = world.draft(url, SECOND, "Shorter")
    assert said(world.persona_history(ada)) == [(1, "active", "Be warm."), (2, "draft", SECOND)]
    assert (ada.use_custom_persona, ada.custom_persona_prompt) == (False, None)
    assert world.client.get(url).json()["draft_version_number"] == 2

    no_reason = world.client.post(f"{url}/versions/{draft}/activate", json={"reason": "  "})
    assert no_reason.status_code == 422
    live = _activate(world, url, draft)

    assert (live["version_number"], live["status"], live["content"], live["change_note"]) == (
        2, "active", SECOND, "Shorter")
    assert said(world.persona_history(ada)) == [(1, "archived", "Be warm."), (2, "active", SECOND)]
    assert (ada.use_custom_persona, ada.custom_persona_prompt, ada.persona_id) == (True, SECOND, warm.id)
    [change] = world.client.get(f"{url}/changes").json()
    assert (change["action"], change["from_version"], change["to_version"], change["reason"]) == (
        "make_live", 1, 2, REASON)
    assert (change["made_by"], change["without_test"]) == (world.owner.pk, True)
    assert _activate(world, url, draft, 409)["detail"] == ONLY_A_DRAFT_GOES_LIVE


def test_rolling_back_brings_the_words_back_as_a_new_version(world):  # noqa: F811
    ada = world.agent(FIRST)
    url = persona_url(ada)
    _activate(world, url, world.draft(url, SECOND))
    first = world.persona_history(ada)[0]

    again = _roll_back(world, url, first.id)

    assert (again["version_number"], again["content"], again["status"]) == (3, FIRST, "active")
    assert said(world.persona_history(ada)) == [(1, "archived", FIRST), (2, "archived", SECOND), (3, "active", FIRST)]
    assert ada.custom_persona_prompt == FIRST
    assert [(c["action"], c["from_version"], c["to_version"]) for c in world.client.get(f"{url}/changes").json()] == [
        ("roll_back", 2, 3), ("make_live", 1, 2)]
    assert _roll_back(world, url, again["id"], 409)["detail"] == ONLY_AN_EARLIER_VERSION


def test_an_agent_that_had_no_persona_can_go_back_to_none(world):  # noqa: F811
    ada = world.agent()
    url = persona_url(ada)
    _activate(world, url, world.draft(url, FIRST))
    nothing = world.persona_history(ada)[0]
    assert nothing.content == ""

    _roll_back(world, url, nothing.id)

    world.db.refresh(ada)
    assert (ada.use_custom_persona, ada.custom_persona_prompt, ada.persona_id) == (False, None, None)


def test_a_draft_made_live_after_an_edit_elsewhere_replaces_that_edit(world):  # noqa: F811
    ada = world.agent(FIRST)
    url = persona_url(ada)
    draft = world.draft(url, SECOND)
    world.client.put(f"/api/agents/{ada.id}/persona", json={"custom_prompt": THIRD, "use_custom": True})
    assert said(world.persona_history(ada))[1:] == [(2, "draft", SECOND), (3, "active", THIRD)]

    _activate(world, url, draft)

    assert said(world.persona_history(ada))[1:] == [(2, "active", SECOND), (3, "archived", THIRD)]
    changes = world.client.get(f"{url}/changes").json()
    assert [(c["action"], c["from_version"], c["to_version"], c["reason"]) for c in changes] == [
        ("make_live", 3, 2, REASON), (ACTION_EDIT, 1, 3, "")], "in the order they went live"


def test_only_a_draft_is_deleted(world):  # noqa: F811
    ada = world.agent(FIRST)
    url = persona_url(ada)
    draft = world.draft(url, SECOND)
    live = world.persona_history(ada)[0]
    assert world.client.delete(f"{url}/versions/{draft}").status_code == 204
    kept = world.client.delete(f"{url}/versions/{live.id}")
    assert (kept.status_code, kept.json()["detail"]) == (409, ONLY_A_DRAFT_IS_DELETED)
    assert said(world.persona_history(ada)) == [(1, "active", FIRST)]


def test_a_draft_is_compared_with_the_words_in_use_line_by_line(world):  # noqa: F811
    ada = world.agent("One.\nTwo.")
    url = persona_url(ada)
    assert world.client.get(f"{url}/compare").status_code == 404
    world.draft(url, "One.\nThree.")
    compared = world.client.get(f"{url}/compare").json()
    assert (compared["base"]["version_number"], compared["other"]["version_number"]) == (1, 2)
    assert [(line["kind"], line["text"]) for line in compared["lines"]] == [
        ("same", "One."), ("removed", "Two."), ("added", "Three.")]


@pytest.mark.parametrize("words", ["", "   ", "x" * (PROMPT_TEXT_MAX_CHARS + 1)])
def test_blank_or_too_long_words_are_refused(world, words):  # noqa: F811
    ada = world.agent(FIRST)
    assert world.client.post(f"{persona_url(ada)}/versions", json={"content": words}).status_code == 422
    assert world.persona_history(ada) == []


def test_what_a_person_does_is_in_the_audit_log_without_the_words(world):  # noqa: F811
    ada = world.agent(FIRST)
    url = persona_url(ada)
    _activate(world, url, world.draft(url, SECOND))
    rows = world.audit("prompt_version")
    assert "prompt_version:created" in {row.action for row in rows}
    assert "prompt_version:updated" in {row.action for row in rows}
    assert {row.user_id for row in rows} == {world.owner.pk}
    assert not any(FIRST in str(row.details) or SECOND in str(row.details) for row in rows)


# ── a Playbook's step ───────────────────────────────────────────────────────

def test_a_steps_draft_made_live_changes_that_step_alone_and_moves_the_playbooks_version(world):  # noqa: F811
    ada = world.agent(FIRST)
    weekly = world.playbook("Read the orders.", "Write the note.", agent=ada, lock_version=4)
    other = dict(weekly.steps[0])
    url = step_url(weekly, "s2")
    shown = world.client.get(url).json()
    assert (shown["name"], shown["content"], shown["target_id"]) == (
        "Weekly, step 2", "Write the note.", f"{weekly.id}:s2")
    assert shown["case_keys"] == ["input", "previous_steps"]

    _activate(world, url, world.draft(url, "Write a short note about {input.shop}."))

    world.db.refresh(weekly)
    assert weekly.steps[0] == other
    assert weekly.steps[1]["prompt_template"] == "Write a short note about {input.shop}."
    assert (weekly.steps[1]["agent_id"], weekly.steps[1]["output_key"]) == (ada.id, "answer_2")
    assert weekly.lock_version == 5, "an editor that has it open is told it changed"
    assert world.step_history(weekly, "s1") == []
    assert world.client.get(url).json()["case_keys"] == ["input", "previous_steps", "shop"]


def test_a_step_is_never_rolled_back_to_no_prompt(world):  # noqa: F811
    weekly = world.playbook("", agent=world.agent(FIRST))
    url = step_url(weekly, "s1")
    _activate(world, url, world.draft(url, "Read the orders."))
    _roll_back(world, url, world.step_history(weekly, "s1")[0].id, 422)
    world.db.refresh(weekly)
    assert weekly.steps[0]["prompt_template"] == "Read the orders."


def test_a_step_that_is_not_there_and_a_playbook_of_the_marketplace_are_not_found(world):  # noqa: F811
    weekly = world.playbook("Read the orders.")
    listed = world.playbook("Read the orders.", owner_type="marketplace")
    for url in (step_url(weekly, "s9"), step_url(listed, "s1"), f"{BASE}/playbook_step/{weekly.id}",
                f"{BASE}/playbook_step/x:s1", f"{BASE}/agent_persona/x", f"{BASE}/system_prompt/1"):
        assert world.client.get(url).status_code == 404, url


# ── who may ─────────────────────────────────────────────────────────────────

WRITES = (
    ("post", "versions", {"content": SECOND}), ("post", "versions/{id}/activate", {"reason": REASON}),
    ("post", "rollback", {"version_id": "{id}", "reason": REASON}), ("delete", "versions/{id}", None),
    ("post", "cases", {"name": "n", "input": {"message": "Hello"}, "must_contain": ["Hello"]}),
    ("put", "cases/{id}", {"name": "n", "input": {"message": "Hello"}, "must_contain": ["Hello"]}),
    ("delete", "cases/{id}", None), ("post", "runs", {"version_id": "{id}"}),
)
READS = ("", "/versions", "/changes", "/cases", "/runs")


def _write(world, url, method, path, body, version_id):  # noqa: F811
    filled = {key: str(value).replace("{id}", version_id) if isinstance(value, str) else value
              for key, value in (body or {}).items()}
    return world.client.request(method, f"{url}/{path.replace('{id}', version_id)}", json=filled or None)


def test_a_viewer_reads_and_changes_nothing(world):  # noqa: F811
    ada, weekly = world.agent(FIRST), world.playbook("Read the orders.")
    world.who = world.member("viewer")
    for url in (persona_url(ada), step_url(weekly, "s1")):
        assert [world.client.get(f"{url}{path}").status_code for path in READS] == [200] * len(READS)
        for method, path, body in WRITES:
            assert _write(world, url, method, path, body, str(uuid.uuid4())).status_code == 403, (url, path)


def test_an_editor_changes_an_agents_words_and_never_autos(world):  # noqa: F811
    ada, auto = world.agent(FIRST), world.auto("I am Auto.")
    world.who = world.member("editor")
    assert world.client.post(f"{persona_url(ada)}/versions", json={"content": SECOND}).status_code == 201
    for url in (persona_url(auto), persona_url("auto")):
        assert world.client.get(url).json()["content"] == "I am Auto."
        for method, path, body in WRITES:
            assert _write(world, url, method, path, body, str(uuid.uuid4())).status_code == 403, (url, path)


def test_the_owner_changes_autos_words_by_the_name_auto_and_settings_shows_them_as_its_own(world):  # noqa: F811
    auto = world.auto("I am Auto.", configuration={"personality_mode": "friendly", "communication_style": "balanced"})
    url = persona_url("auto")
    _activate(world, url, world.draft(url, "I am Auto, and brief."))
    world.db.refresh(auto)
    assert auto.custom_persona_prompt == "I am Auto, and brief."
    assert auto.configuration == {"personality_mode": "custom", "communication_style": "balanced"}
    assert world.persona_history(auto)[-1].target_id == str(auto.id)


def test_a_workspace_never_reaches_anothers_prompts(world, seed_workspace):  # noqa: F811
    other = World(world.db, uuid.UUID(seed_workspace()))
    theirs, their_playbook = other.agent(FIRST), other.playbook("Read the orders.")
    their_draft = other.draft(persona_url(theirs), SECOND)
    ada = world.agent(FIRST)
    mine = world.draft(persona_url(ada), THIRD)

    for url in (persona_url(theirs), step_url(their_playbook, "s1")):
        assert [world.client.get(f"{url}{path}").status_code for path in READS] == [404] * len(READS)
        for method, path, body in WRITES:
            assert _write(world, url, method, path, body, their_draft).status_code == 404, (url, path)
    url = persona_url(ada)
    assert world.client.get(f"{url}/compare", params={"base": their_draft}).status_code == 404
    for method, path, body in WRITES[1:4]:
        assert _write(world, url, method, path, body, their_draft).status_code == 404, path

    assert said(other.persona_history(theirs)) == [(1, "active", FIRST), (2, "draft", SECOND)]
    assert world.db.query(WorkspacePromptVersion).filter_by(id=uuid.UUID(mine), workspace_id=world.ws).count() == 1
