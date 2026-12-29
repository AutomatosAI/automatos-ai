"""PRD-320 US-203, US-204 and US-208: what Auto can do with a workflow, and what it cannot."""
from __future__ import annotations

import asyncio
import json
import re
import uuid

import pytest
from sqlalchemy import text

from consumers.chatbot.turn_parts import action_answer
from core.models.workflow_definitions import WorkflowRun
from modules.tools.discovery.action_registry import get_action_registry
from modules.tools.discovery import handlers_workflows
from modules.tools.discovery.handlers_workflows import MOST_CHARACTERS, WORKFLOW_HANDLERS
from modules.tools.execution.workflow_card import card_part, workflow_card
from services.workflow_engine import drafts, store
from services.workflow_engine.compare import compare
from services.workflow_engine.guide import guide
from tests.helpers_prd320 import flow

pytest_plugins = ("tests.helpers_prd320",)

LIVE = flow("""  - {id: review, title: Review it, agent: Reviewer, does: Review it, gives: {risk: {one_of: [low, high]}}}
  - {id: security, title: Security looks, after: [review], when: {fact: review.risk, in: [high]}, approval: [{from: [role:owner], count: 1}]}
  - {id: approve, title: Approve it, after: [review, security], approval: [{from: [role:admin], count: 2}]}   # two of them
  - {id: merge, title: Merge it, after: [approve], check: test.merge, with: {repo: "${repo}", number: "${pull}"}}
""")


@pytest.fixture
def db(world):
    with world.sessions() as session:
        yield session


@pytest.fixture
def saved(world, db):
    found = store.create(db, world.id, LIVE, saved_by=world.people["admin"])
    store.let_run(db, world.id, found.definition_id, 1, world.people["admin2"])
    db.commit()
    return found.definition_id


@pytest.fixture
def ask(world, db):
    def call(name, who="editor", ws=None, **params):
        person = {"_driving_user_id": world.people[who]} if who else {}
        return asyncio.run(WORKFLOW_HANDLERS[f"platform_{name}"](db, ws or world.id, {**params, **person}))
    return call


def test_no_tool_saves_starts_or_answers(world, db, saved, ask):
    said = ask("draft_workflow", workflow_id="live", edits=[{"old": "count: 2", "new": "count: 1"}], note="One is enough")
    assert said["success"] and ask("offer_workflow_start", workflow_id="live", facts={"repo": "acme/shop"})["success"]
    assert store.definition(db, world.id, saved).latest_version == 1 and db.query(WorkflowRun).filter_by(workspace_id=world.id).count() == 0
    assert sorted(WORKFLOW_HANDLERS) == ["platform_draft_workflow", "platform_list_workflow_deliveries", "platform_list_workflows",
                                         "platform_offer_workflow_start", "platform_read_workflow", "platform_try_workflow"]


def test_a_draft_keeps_every_other_letter_and_says_what_is_weaker(world, db, saved, ask):
    said = ask("draft_workflow", workflow_id="Live", edits=[{"old": "count: 2", "new": "count: 1"}], note="One is enough")
    kept = drafts.draft(db, world.id, uuid.UUID(said["draft_id"]))
    assert kept.source == LIVE.replace("count: 2", "count: 1")
    assert (kept.by_auto, kept.made_for, kept.note, kept.based_on) == (True, world.people["editor"], "One is enough", 1)
    assert said["warnings"] and "Say each warning" in said["note"] and said["changes"][0].startswith("Approve it: was")
    assert said["frontend_data"] == {"workflow_card": {"kind": "draft", "id": said["draft_id"]}}


def test_it_goes_on_with_a_draft_and_the_first_is_replaced(world, db, saved, ask):
    first = ask("draft_workflow", workflow_id="live", edits=[{"old": "Review it, agent", "new": "Read it, agent"}], note="a")["draft_id"]
    second = ask("draft_workflow", draft_id=first, edits=[{"old": "Merge it", "new": "Take it live"}], note="b")
    kept = drafts.draft(db, world.id, uuid.UUID(second["draft_id"]))
    assert "Read it, agent" in kept.source and "Take it live" in kept.source
    assert "newer draft" in ask("read_workflow", part="file", draft_id=first)["error"]


def test_what_auto_leaves_out_in_a_chat_costs_no_call(world, db, saved, ask):
    assert ask("read_workflow")["text"].startswith(guide(db, world.id)[:200])
    assert ask("read_workflow", workflow_id="live")["text"] == LIVE
    assert ask("draft_workflow", workflow_id="live", edits=[{"old": "count: 2", "new": "count: 3"}])["success"]


def test_the_prompt_shows_a_whole_call_for_a_change():
    """In a chat the model sees the name of each parameter and this text. It does not see the schema."""
    registry = get_action_registry()
    said = registry.build_filtered_prompt_summary(["platform_draft_workflow", "platform_read_workflow"], exclude_admin=True)
    call = re.search(r"(\{\"workflow.*?\}), Each|(\{\"workflow.*?\})\. Each", said)
    assert set(json.loads(next(filter(None, call.groups())))) == {"workflow_id", "edits", "note"}


def test_a_change_to_comments_alone_is_not_called_new(world, db, saved, ask):
    said = ask("draft_workflow", workflow_id="live", edits=[{"old": "two of them", "new": "2 of them"}], note="x")
    assert not said["success"] or said["changes"] == "Only comments or the layout of the file"


def test_the_list_has_the_open_runs_before_a_few_drafts(world, db, saved, ask):
    for count in range(3, 15):
        ask("draft_workflow", workflow_id="live", edits=[{"old": "count: 2", "new": f"count: {count}"}], note="x")
    said = ask("list_workflows")
    assert len(said["open_drafts"]) == 10 and list(said).index("open_runs") < list(said).index("open_drafts")


def test_a_new_workflow_that_nobody_approves_says_so(world, db, ask):
    alone = flow('  - {id: merge, title: Merge it, check: test.merge, with: {repo: "${repo}", number: "${pull}"}, without_approval: true}\n')
    said = ask("draft_workflow", file=alone, note="New")
    assert said["warnings"] == ["“Merge it” changes something outside, and nobody has to approve it"] and "than before" not in said["note"]


def test_nothing_is_locked_while_two_versions_are_compared(world, db, saved, ask, monkeypatch):
    """A second draft on the same event loop would wait for the lock, and the first could never go on to let go of it."""
    first = ask("draft_workflow", workflow_id="live", edits=[{"old": "count: 2", "new": "count: 3"}])["draft_id"]
    seen = []

    def compared(*both):
        with world.sessions() as other:
            other.execute(text("SELECT state FROM workflow_drafts WHERE workspace_id = :ws FOR UPDATE NOWAIT"), {"ws": world.id})
            seen.append(drafts.draft(other, world.id, uuid.UUID(first)).state)
        return compare(*both)
    monkeypatch.setattr(handlers_workflows, "compare", compared)
    assert ask("draft_workflow", draft_id=first, edits=[{"old": "count: 3", "new": "count: 4"}])["success"] and seen == ["replaced"]


def test_a_new_workflow_is_a_whole_file_and_a_fence_round_it_is_taken_off(world, db, ask):
    said = ask("draft_workflow", file=f"```yaml\n{LIVE}```", note="New")
    assert said["success"], said
    assert drafts.draft(db, world.id, uuid.UUID(said["draft_id"])).source.strip() == LIVE.strip()


@pytest.mark.parametrize("params, says", [
    ({"edits": [{"old": "count: 9", "new": "x"}]}, "0 times"),
    ({"edits": [{"old": "title", "new": "x"}]}, "it has to be there once"),
    ({"edits": [{"old": "", "new": "x"}]}, "needs old and new"),
    ({"edits": []}, "Give edits"),
    ({"edits": [{"old_text": "count: 2", "new_text": "count: 3"}]}, '"edits": [{"old": '),
    ({"edits": [{"old": "agent: Reviewer", "new": "agnt: Reviewer"}]}, "line"),
    ({"edits": [{"old": "count: 2", "new": "count: 2"}]}, "nothing to save"),
    ({"file": LIVE}, "new workflow only"),
])
def test_a_refused_draft_says_why_and_keeps_nothing(world, db, saved, ask, params, says):
    said = ask("draft_workflow", workflow_id="live", note="x", **params)
    assert not said["success"] and says in said["error"], said
    assert "frontend_data" not in said and drafts.drafts(db, world.id) == []


@pytest.mark.parametrize("who", ["viewer", None])
def test_a_draft_needs_a_person_who_may_change_workflows(world, db, saved, ask, who):
    said = ask("draft_workflow", who=who, workflow_id="live", edits=[{"old": "count: 2", "new": "count: 1"}], note="x")
    assert not said["success"] and "Ask an editor or an admin" in said["error"] and drafts.drafts(db, world.id) == []


def test_another_workspace_is_not_reached(world, db, saved, ask):
    made = ask("draft_workflow", workflow_id="live", edits=[{"old": "count: 2", "new": "count: 1"}], note="x")["draft_id"]
    for name, params in (("read_workflow", {"part": "file"}), ("try_workflow", {}), ("offer_workflow_start", {})):
        for which in ({"workflow_id": str(saved)}, {"draft_id": made}):
            assert not ask(name, ws=uuid.uuid4(), **params, **which)["success"]


def test_what_if_names_the_steps_and_what_the_way_depends_on(world, db, saved, ask):
    high, low = (ask("try_workflow", workflow_id="live", values={"review.risk": risk}) for risk in ("high", "low"))
    assert high["runs"] == ["Review it", "Security looks", "Approve it", "Merge it"] and high["skipped"] == []
    assert low["skipped"] == ["Security looks"] and low["the_way_depends_on"][0]["path"] == "review.risk"
    assert ask("try_workflow", workflow_id="live", values={"reviw.risk": "high"})["no_rule_on_this_way_looks_at"] == ["reviw.risk"]


def test_a_start_is_a_form_with_only_the_facts_it_has(world, db, saved, ask):
    said = ask("offer_workflow_start", workflow_id="live", facts={"repo": "acme/shop"})
    assert said["still_to_fill_in"] == ["pull"] and said["frontend_data"]["workflow_card"]["facts"] == {"repo": "acme/shop"}
    assert "It has no colour" in ask("offer_workflow_start", workflow_id="live", facts={"colour": "red"})["error"]
    assert not ask("offer_workflow_start", workflow_id="live", facts={"pull": "many"})["success"]


def test_the_guide_fits_two_answers_names_what_is_here_and_no_address(world, db, ask):
    text, start = "", 0
    for _turn in range(2):
        said = ask("read_workflow", part="guide", offset=start)
        text, start = text + said["text"], said.get("go_on_at_offset")
        if start is None:
            break
    assert start is None and text == guide(db, world.id) and len(said["text"]) <= MOST_CHARACTERS
    assert "`github.merge`" in text and "It changes something outside" in text and "Reviewer" in text
    assert "@" not in text.replace("person:", "")


def test_the_card_carries_an_id_and_nothing_the_model_wrote():
    one, two = str(uuid.uuid4()), str(uuid.uuid4())

    def call(kind, id, action="platform_draft_workflow", **more):
        return action, {}, {"success": True, "frontend_data": {"workflow_card": {"kind": kind, "id": id, "title": "<b>", **more}}}
    start = call("start", two, "platform_offer_workflow_start", facts={"pull": 12})
    assert workflow_card([call("draft", one), start], action_answer) == (
        {"type": "workflow_card@1", "kind": "start", "id": two, "facts": {"pull": 12}},)
    assert workflow_card([start, call("draft", one)], action_answer) == ({"type": "workflow_card@1", "kind": "draft", "id": one},)
    for bad in (call("start", one), call("draft", "nonsense"), ("platform_draft_workflow", {}, {"success": False})):
        assert workflow_card([bad], action_answer) == ()
    assert card_part("platform_offer_workflow_start", {"kind": "start", "id": one, "facts": {"x": "y" * 20_000}}) is None
    json.dumps(card_part("platform_offer_workflow_start", {"kind": "start", "id": one, "facts": {"x": True}}))
