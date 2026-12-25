"""PRD-320 US-307: a version that can change something outside runs only after a second person says that it may."""
from __future__ import annotations

import asyncio
import uuid

import pytest
from sqlalchemy import text

from config import config
from modules.tools.discovery.handlers_workflows import WORKFLOW_HANDLERS
from services.workflow_engine import confirm, drafts, start, store, views
from services.workflow_engine.checks import CATALOGUE, checks_here
from tests.helpers_prd320 import FACTS, flow

pytest_plugins = ("tests.helpers_prd320",)

MERGE = """  - id: approve
    title: Approve the change
    approval: [{from: [role:admin]}]
  - id: merge
    title: Merge it
    after: [approve]
    check: test.merge
    with: {repo: "${repo}", number: "${pull}"}
"""
BY_HAND = "  - {id: agree, title: Agree, approval: [{from: [role:admin]}]}\n  - {id: do, title: Do it, after: [agree], people: [role:editor], does: Do it, changes: true}\n"
QUIET = "  - {id: rest, title: Rest, wait: {for: 1h}}\n"


@pytest.fixture
def db(world):
    with world.sessions() as session:
        yield session


def saved(world, db, steps=MERGE, by="editor", **more):
    return store.create(db, world.id, flow(steps), saved_by=world.people[by], **more)


def go(world, db, version, by="editor", number=None):
    person = world.people[by]
    return start.start(db, world.id, version.definition_id, FACTS, start.Starter(person, str(person)), version=number)


def let(world, db, version, by):
    return store.let_run(db, world.id, version.definition_id, version.version, world.people[by])


@pytest.mark.parametrize("steps", [MERGE, BY_HAND])
def test_it_does_not_run_before_a_second_person_says_so(world, db, steps):
    version = saved(world, db, steps)
    with pytest.raises(start.CannotStart, match="Version 1 changes something outside, .* so a second person has to say"):
        go(world, db, version)
    with pytest.raises(confirm.CannotConfirm, match="You wrote this version, so someone else"):
        let(world, db, version, "editor")
    let(world, db, version, "editor2")
    assert go(world, db, version).version == 1


def test_one_that_changes_nothing_outside_just_runs(world, db):
    version = saved(world, db, QUIET)
    assert go(world, db, version).version == 1
    with pytest.raises(confirm.CannotConfirm, match="changes nothing outside"):
        let(world, db, version, "admin")


def test_a_yes_is_for_one_version(world, db):
    version = saved(world, db)
    let(world, db, version, "admin")
    second = store.save(db, world.id, version.definition_id, flow(MERGE).replace("Merge it", "Merge it now"), saved_by=world.people["editor"], based_on=1)
    assert go(world, db, version).version == 1, "the latest that may run"
    with pytest.raises(start.CannotStart, match="Version 2 changes something outside"):
        go(world, db, version, number=2)
    let(world, db, second, "admin")
    assert go(world, db, version).version == 2


@pytest.mark.parametrize("who, why", [("viewer", "Someone who may change workflows"), ("stranger", "Someone who may change workflows")])
def test_only_someone_who_may_change_workflows_can_say_so(world, db, who, why):
    with pytest.raises(confirm.CannotConfirm, match=why):
        let(world, db, saved(world, db), who)


def test_the_writer_of_a_draft_cannot_say_so_and_whoever_saved_it_can(world, db):
    made = drafts.make(db, world.id, flow(MERGE), made_for=world.people["editor"], by_auto=True)
    version = drafts.save(db, world.id, made.id, world.people["admin"])
    with pytest.raises(confirm.CannotConfirm, match="You wrote this version"):
        let(world, db, version, "editor")
    assert let(world, db, version, "admin").confirmed_by == world.people["admin"]


# --- each part is seen by somebody who did not write that part

WEAKER = flow(MERGE).replace("[role:admin]", "[role:editor]")
RETITLED = WEAKER.replace("Merge it", "Merge it now")


def next_one(world, db, first, source, by, based_on):
    return store.save(db, world.id, first.definition_id, source, saved_by=world.people[by], based_on=based_on)


@pytest.fixture
def on_top(world, db):
    """Version 1 runs. The editor asks for less in version 2, and nobody says yes. The admin changes a title in version 3."""
    first = saved(world, db)
    let(world, db, first, "admin2")
    next_one(world, db, first, WEAKER, "editor", 1)
    return next_one(world, db, first, RETITLED, "admin", 2)


def test_a_save_on_top_does_not_make_the_first_writer_a_second_person(world, db, on_top):
    page = views.workflow(db, world.id, on_top.definition_id, viewer=world.people["editor"])["waiting"]
    assert page["written_by"] == "Editor and Admin" or page["written_by"] == "Admin and Editor"
    let(world, db, on_top, "editor")  # that is a yes to what the admin wrote, and to nothing else
    with pytest.raises(start.CannotStart, match="Version 3"):
        go(world, db, on_top, number=3)
    assert go(world, db, on_top).version == 1
    with pytest.raises(confirm.CannotConfirm, match="You have said yes. You wrote part of it"):
        let(world, db, on_top, "editor")
    assert views.workflow(db, world.id, on_top.definition_id, viewer=world.people["admin"])["waiting"]["said_yes"] == "Editor"
    let(world, db, on_top, "admin")
    assert go(world, db, on_top).version == 3
    assert views.workflow(db, world.id, on_top.definition_id)["versions"][0]["let_run_by"] == "Editor and Admin"


def test_a_yes_counts_only_while_whoever_gave_it_may_still_give_it(world, db, on_top):
    """The admin's part was seen by the editor alone, who may not change workflows any more."""
    let(world, db, on_top, "editor")
    world.role("editor", "viewer")
    db.expire_all()
    let(world, db, on_top, "admin")
    with pytest.raises(start.CannotStart):
        go(world, db, on_top, number=3)
    let(world, db, on_top, "admin2")
    assert go(world, db, on_top).version == 3


def test_somebody_who_wrote_none_of_it_is_enough(world, db, on_top):
    let(world, db, on_top, "editor2")
    assert go(world, db, on_top).version == 3


def test_someone_who_edits_another_persons_draft_does_not_take_their_place(world, db):
    made = drafts.make(db, world.id, flow(MERGE), made_for=world.people["editor"], by_auto=True)
    edited = drafts.make(db, world.id, flow(MERGE).replace("Merge it", "Merge it now"), made_for=world.people["admin"], by_auto=False, replaces=made.id)
    version = drafts.save(db, world.id, edited.id, world.people["editor"])
    assert version.writers == sorted((world.people["editor"], world.people["admin"]))
    let(world, db, version, "editor")
    with pytest.raises(start.CannotStart):
        go(world, db, version)


def test_one_that_leaves_the_change_out_needs_it_too(world, db):
    """The same work as a plain step of a person: nothing in the file says any more that it changes something."""
    first = saved(world, db)
    let(world, db, first, "admin")
    plain = next_one(world, db, first, flow("  - {id: merge, title: Merge it, people: [role:editor], does: Merge it}\n"), "editor", 1)
    assert go(world, db, first).version == 1
    let(world, db, plain, "admin")
    assert go(world, db, first).version == 2
    after = next_one(world, db, first, flow(QUIET), "editor", 2)
    assert go(world, db, after).version == 3, "nothing outside is at stake any more"


def test_a_version_that_was_replaced_starts_no_more(world, db):
    first = saved(world, db)
    let(world, db, first, "admin")
    assert go(world, db, first, number=1).version == 1
    let(world, db, next_one(world, db, first, RETITLED, "editor", 1), "admin")
    with pytest.raises(start.CannotStart, match="Version 1 was replaced by version 2"):
        go(world, db, first, number=1)


def test_the_page_says_what_a_start_asks_for_and_not_what_the_waiting_version_would(world, db):
    first = saved(world, db)
    let(world, db, first, "admin")
    next_one(world, db, first, RETITLED.replace("pull: number}", "pull: number, day: text}"), "editor", 1)
    page = views.workflow(db, world.id, first.definition_id, viewer=world.people["editor"])
    assert [fact["name"] for fact in page["runs_head"]["facts"]] == ["repo", "pull"]
    assert [fact["name"] for fact in page["picture"]["head"]["facts"]] == ["repo", "pull", "day"]


def test_it_is_said_once(world, db):
    version = saved(world, db)
    let(world, db, version, "admin")
    with pytest.raises(confirm.CannotConfirm, match="Admin already said that version 1 may run"):
        let(world, db, version, "admin2")


def test_a_loaded_file_needs_it_too(world, db):
    good, _ = store.load(db, world.id, [("live.yaml", flow(MERGE))], saved_by=world.people["admin"], dry_run=False)
    row, = store.definitions(db, world.id)
    assert good and store.waiting(db, world.id, [row]) == {row.id}
    with pytest.raises(confirm.CannotConfirm):
        let(world, db, store.version(db, row), "admin")


def alone(world, db):
    db.execute(text("UPDATE workspace_members SET role = 'viewer' WHERE workspace_id = :ws AND user_id <> :me"), {"ws": world.id, "me": world.people["owner"]})


def test_someone_who_is_alone_here_says_it_for_themselves_and_the_record_says_so(world, db, monkeypatch):
    version = saved(world, db, by="owner")
    alone(world, db)
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    seen = views.workflow(db, world.id, version.definition_id, viewer=world.people["owner"])["waiting"]
    assert (seen["may"], seen["alone"]) == (True, True)
    let(world, db, version, "owner")
    details = db.execute(text("SELECT details FROM audit_logs WHERE workspace_id = :ws AND action = 'workflow:version_confirmed'"), {"ws": world.id}).scalar()
    assert details["alone"] is True and details["version"] == 1 and details["digest"] == version.digest


def test_on_an_organisations_own_install_nobody_says_it_for_themselves(world, db, monkeypatch):
    version = saved(world, db, by="owner")
    alone(world, db)
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    with pytest.raises(confirm.CannotConfirm, match="nobody else here may change workflows"):
        let(world, db, version, "owner")


def test_a_check_that_began_to_change_things_asks_for_it_too(world, db):
    version = saved(world, db, '  - {id: look, title: Look, check: test.read, with: {repo: "${repo}", number: "${pull}"}}\n')
    body, checks = store.body_of(version), dict(checks_here(db, world.id))
    assert not confirm.waits(version, body, checks)
    checks["test.read"] = CATALOGUE["test.merge"]
    assert confirm.waits(version, body, checks)


# --- what people see ------------------------------------------------------------------------------------------------------------------

def told(db, world):
    return dict(db.execute(text("SELECT user_id, title FROM notifications WHERE workspace_id = :ws AND event_type = 'workflow_version'"), {"ws": world.id}).all())


def test_the_admins_are_told(world, db):
    saved(world, db)
    assert told(db, world) == dict.fromkeys((world.people[one] for one in ("owner", "admin", "admin2")), "Take a change live: version 1 waits for a yes")


def test_the_writer_is_not_told_and_a_quiet_version_tells_nobody(world, db):
    saved(world, db, by="admin")
    store.create(db, world.id, flow(QUIET, name="quiet"), saved_by=world.people["editor"])
    assert set(told(db, world)) == {world.people["owner"], world.people["admin2"]}


def test_the_page_says_what_it_waits_for_and_what_it_changes(world, db):
    version = saved(world, db)
    first = views.workflow(db, world.id, version.definition_id, viewer=world.people["editor"])
    assert first["runs_version"] is None and first["versions"][0]["waits"]
    assert first["waiting"] == {"since": None, "changes": [], "warnings": [], "may": False, "why_not": confirm.YOU_WROTE_IT, "written_by": "Editor", "alone": False, "said_yes": None}
    let(world, db, version, "admin")
    store.save(db, world.id, version.definition_id, flow(MERGE).replace("role:admin", "role:editor"), saved_by=world.people["editor"], based_on=1)
    second = views.workflow(db, world.id, version.definition_id, viewer=world.people["admin"])
    assert (second["runs_version"], second["waiting"]["since"], second["waiting"]["may"]) == (1, 1, True)
    assert "no longer needs an owner or admin" in second["waiting"]["warnings"][0] and second["waiting"]["changes"]
    assert [(one["version"], one["waits"], one["let_run_by"]) for one in second["versions"]] == [(2, True, None), (1, False, "Admin")]
    old = views.workflow(db, world.id, version.definition_id, 1, viewer=None)
    assert old["waiting"] is None
    assert views.workflows(db, world.id, archived=False)[0]["waits"] is True


def test_auto_does_not_offer_a_start_that_cannot_happen(world, db):
    def offer():
        return asyncio.run(WORKFLOW_HANDLERS["platform_offer_workflow_start"](
            db, world.id, {"workflow_id": "live", "_driving_user_id": world.people["editor"]}))
    version = saved(world, db)
    db.commit()
    assert "cannot run yet" in offer()["error"]
    let(world, db, version, "admin")
    db.commit()
    assert offer()["success"]


def test_the_list_reads_the_versions_once(world, db):
    from sqlalchemy import event

    for number in range(4):
        store.create(db, world.id, flow(MERGE, name=f"live-{number}"), saved_by=world.people["editor"])
    db.flush()
    asked = []
    listen = lambda conn, cursor, sql, *_: asked.append(sql)  # noqa: E731
    event.listen(db.get_bind(), "before_cursor_execute", listen)
    try:
        assert all(one["waits"] for one in views.workflows(db, world.id, archived=False))
    finally:
        event.remove(db.get_bind(), "before_cursor_execute", listen)
    assert len([sql for sql in asked if "workflow_versions" in sql]) == 1


def test_a_moved_workspace_asks_again():
    from services.workspace_move.table_map import TABLE_RULES

    rules = TABLE_RULES["workflow_versions"]
    assert {"writers", "yeses", "confirmed_by", "confirmed_at"} <= set(rules.derived_columns)


def test_there_is_no_version_of_another_workspace(world, db):
    with pytest.raises(store.NotFound):
        store.let_run(db, uuid.uuid4(), saved(world, db).definition_id, 1, world.people["admin"])
