"""PRD-320 US-201 and US-206: a proposed file is a draft until a person saves it, and a small edit changes one value and no other letter."""
from __future__ import annotations

import importlib.util
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import sqlalchemy as sa
from sqlalchemy import inspect

from core.models.workflow_definitions import WorkflowDraft
from services.workflow_engine import drafts, examples, store, views
from services.workflow_engine.checks import CATALOGUE
from services.workflow_engine.format import BadWorkflow, parse
from services.workflow_engine.format.edit import CannotEdit, change, editable
from services.workflow_engine.format.errors import WrongType
from tests.helpers_prd320 import flow
from tests.test_prd320_w1_store import ONE, TWO

pytest_plugins = ("tests.helpers_prd320",)


@pytest.fixture
def db(world):
    with world.sessions() as session:
        yield session


@pytest.fixture
def saved(world, db):
    found = store.create(db, world.id, ONE, saved_by=world.people["editor"])
    db.commit()
    return found.definition_id


def by_auto(world, db, source, **more):
    return drafts.make(db, world.id, source, made_for=world.people["editor"], by_auto=True, **more)


# --- drafts --------------------------------------------------------------------------------------------------------------------------

def test_a_draft_is_not_a_version_until_a_person_saves_it(world, db, saved):
    draft = by_auto(world, db, TWO, definition_id=saved, note="Wait longer")
    assert store.definition(db, world.id, saved).latest_version == 1
    version = drafts.save(db, world.id, draft.id, world.people["admin"])
    assert (version.version, version.source, version.note, version.saved_by) == (2, TWO, "Wait longer", world.people["admin"])
    db.commit()
    row = db.execute(sa.text("SELECT user_id, details FROM audit_logs WHERE workspace_id = :ws AND action = 'workflow:saved' "
                             "ORDER BY created_at DESC, id DESC LIMIT 1"), {"ws": world.id}).one()
    assert row.user_id == world.people["admin"] and row.details["written_by"] == "auto" and row.details["draft"] == str(draft.id)


def test_a_draft_of_a_new_workflow_becomes_its_version_1(world, db):
    draft = by_auto(world, db, ONE)
    assert drafts.save(db, world.id, draft.id, world.people["editor"]).version == 1
    assert store.definitions(db, world.id)[0].name == "live"
    with pytest.raises(store.NameTaken):
        by_auto(world, db, TWO)


def test_a_draft_on_an_old_version_is_refused_and_says_so(world, db, saved):
    first = by_auto(world, db, TWO, definition_id=saved)
    store.save(db, world.id, saved, ONE.replace("1h", "3h"), saved_by=world.people["admin"], based_on=1)
    with pytest.raises(store.OutOfDate, match="This changes version 1, and version 2 is there now"):
        by_auto(world, db, TWO, definition_id=saved, based_on=1)
    with pytest.raises(store.OutOfDate, match="Version 2 was saved"):
        drafts.save(db, world.id, first.id, world.people["editor"])
    assert views.draft(db, world.id, first.id)["out_of_date"] == 2 and first.state == "open"


def test_another_try_replaces_the_first_and_the_first_cannot_be_saved(world, db, saved):
    first = by_auto(world, db, TWO, definition_id=saved)
    second = by_auto(world, db, ONE.replace("1h", "3h"), replaces=first.id)
    assert (second.definition_id, second.based_on, first.replaced_by) == (saved, 1, second.id)
    with pytest.raises(drafts.DraftClosed, match="a newer draft"):
        drafts.save(db, world.id, first.id, world.people["editor"])
    assert [one.id for one in drafts.drafts(db, world.id, saved)] == [second.id]
    assert by_auto(world, db, second.source, replaces=second.id).id == second.id


@pytest.mark.parametrize("close, said", [
    (lambda world, db, one: drafts.save(db, world.id, one, world.people["editor"]), "saved as version 2"),
    (lambda world, db, one: drafts.throw_away(db, world.id, one), "thrown away"),
])
def test_a_closed_draft_is_not_saved_again(world, db, saved, close, said):
    draft = by_auto(world, db, TWO, definition_id=saved)
    close(world, db, draft.id)
    assert drafts.drafts(db, world.id) == []
    for again in (lambda: drafts.save(db, world.id, draft.id, world.people["editor"]), lambda: drafts.throw_away(db, world.id, draft.id)):
        with pytest.raises(drafts.DraftClosed, match=said):
            again()
    assert said in views.draft(db, world.id, draft.id)["closed"]


def test_a_bad_file_the_same_file_and_another_name_make_no_draft(world, db, saved):
    with pytest.raises(BadWorkflow, match="line"):
        by_auto(world, db, ONE.replace("wait:", "wiat:"), definition_id=saved)
    with pytest.raises(drafts.NothingNew):
        by_auto(world, db, ONE, definition_id=saved)
    with pytest.raises(BadWorkflow, match="called live"):
        by_auto(world, db, ONE.replace("name: live", "name: other"), definition_id=saved)
    assert drafts.drafts(db, world.id) == []


def test_another_workspace_sees_no_draft(world, db, saved):
    draft = by_auto(world, db, TWO, definition_id=saved)
    for read in (drafts.draft, views.draft, drafts.throw_away):
        with pytest.raises(drafts.NoDraft):
            read(db, uuid.uuid4(), draft.id)
    assert drafts.drafts(db, uuid.uuid4()) == []


def test_drafts_that_nobody_touched_or_that_were_closed_go_after_a_while(world, db, saved):
    closed, left_alone, fresh, reopened = (by_auto(world, db, ONE.replace("1h", f"{hours}h"), definition_id=saved) for hours in (3, 4, 5, 6))
    for one in (closed, reopened):
        drafts.throw_away(db, world.id, one.id)
    ids = {one.id: one for one in (closed, left_alone, fresh, reopened)}
    old = datetime.now(timezone.utc) - timedelta(days=99)
    closed.closed_at = left_alone.created_at = reopened.created_at = old
    keep = {fresh.id, reopened.id}  # made long ago, and closed today
    db.flush()
    keep.add(by_auto(world, db, ONE.replace("1h", "7h"), definition_id=saved).id)
    assert {one for one, in db.query(WorkflowDraft.id).filter(WorkflowDraft.workspace_id == world.id)} == keep and len(ids) == 4


def test_a_draft_that_is_older_than_that_can_still_be_changed(world, saved):
    """The app's own sessions write nothing by themselves before a query."""
    with world.sessions(autoflush=False) as db:
        first = by_auto(world, db, ONE.replace("1h", "3h"), definition_id=saved)
        first.created_at = datetime.now(timezone.utc) - timedelta(days=99)
        db.commit()
        second = by_auto(world, db, ONE.replace("1h", "4h"), replaces=first.id)
        db.commit()
        assert (drafts.draft(db, world.id, first.id).state, first.replaced_by) == ("replaced", second.id)


def test_a_list_of_drafts_does_not_read_their_files(world, db, saved):
    by_auto(world, db, TWO, definition_id=saved)
    db.commit()
    db.expire_all()
    found, = drafts.drafts(db, world.id)
    assert "source" in inspect(found).unloaded


def test_a_draft_shows_what_it_changes_and_what_it_asks_less_for(world, db):
    path = flow("""  - {id: approve, title: Approve it, approval: [{from: [role:admin], count: 2}]}
  - {id: merge, title: Merge it, after: [approve], check: test.merge, with: {repo: "${repo}", number: "${pull}"}}
""")
    first = store.create(db, world.id, path, saved_by=world.people["editor"])
    shown = views.draft(db, world.id, by_auto(world, db, path.replace("count: 2", "count: 1"), definition_id=first.definition_id).id)
    assert shown["warnings"] == ["“Merge it” needs one yes fewer from an owner or admin, other than the person who started the run"]
    assert shown["changes"][0]["title"] == "Approve it" and shown["by_auto"] and shown["made_for"] == "Editor"
    assert {card["id"]: card["state"] for card in shown["picture"]["cards"]} == {"approve": "changed", "merge": "same"}


# --- small edits -----------------------------------------------------------------------------------------------------------------------

FILES = {one["name"]: one["source"] for one in examples.offered()}
OTHER = {"title": "Something: “else”, #1 - yes", "number": 7, "length": "45m", "time": "2031-05-05T09:00:00+00:00", "who": "person:sam@example.com"}


def every_edit():
    for name, source in FILES.items():
        for some in editable(parse(source, CATALOGUE).body).values():
            for one in some:
                yield pytest.param(source, one, id=f"{name} {'.'.join(map(str, one['path']))}")


@pytest.mark.parametrize("source, one", every_edit())
def test_an_edit_changes_that_value_and_no_other_letter(source, one):
    new = change(source, tuple(one["path"]), OTHER[one["kind"]])
    start = next(n for n, (a, b) in enumerate(zip(source, new)) if a != b)
    end = next(n for n, (a, b) in enumerate(zip(reversed(source), reversed(new))) if a != b)
    was = source[start:len(source) - end]
    assert "\n" not in was and "#" not in was and len(was) <= len(str(one["value"])) + 2
    at = parse(new, CATALOGUE).body
    for key in one["path"]:
        at = at[key]
    assert at == OTHER[one["kind"]]


ODD = """name: live  # its name
title: 'Pat''s way'   # why: "this"
about: ${repo}
facts: {repo: text}
starts: {by: hand}
steps:
- {id: rest, title: "Rest: a bit", wait: {for: 1h}}   # {not: this}
- id: until
  title: >
    Over more
    than one line
  wait: {until: 2030-01-01T00:00:00Z}
"""


def test_quotes_comments_and_odd_spacing_stay():
    assert change(ODD, ("title",), "Sam's way") == ODD.replace("'Pat''s way'", "'Sam''s way'")
    assert change(ODD, ("steps", 0, "title"), 'A "short" rest') == ODD.replace('"Rest: a bit"', '"A \\"short\\" rest"')
    assert change(ODD, ("steps", 0, "wait", "for"), "2h") == ODD.replace("1h", "2h")
    assert change(ODD, ("steps", 1, "wait", "until"), "2031-01-01T00:00:00Z") == ODD.replace("2030", "2031")
    plain = change(ODD.replace("'Pat''s way'", "Mine"), ("title",), "true")
    assert 'title: "true"' in plain and parse(plain, CATALOGUE).body["title"] == "true"


def test_what_the_picture_does_not_offer_is_not_changed():
    for path in (("name",), ("steps", 0, "id"), ("steps", 9, "title"), ("starts", "by"), ("steps",)):
        with pytest.raises(CannotEdit):
            change(ODD, path, "x")
    with pytest.raises(CannotEdit, match="more than one line"):
        change(ODD, ("steps", 1, "title"), "Short")
    with pytest.raises(WrongType):
        change(ODD, ("title",), 3)


# --- the migration ------------------------------------------------------------------------------------------------------------------------

def test_the_migration_is_the_one_head_and_builds_what_the_model_says(db):
    from alembic.operations import Operations
    from alembic.runtime.migration import MigrationContext

    from core.database.base import Base
    from tests.test_prd277_w4_migration import _parents, _revisions
    from tests.test_prd320_w1_store import _SNAPSHOT

    name = "prd320_w2_workflow_drafts_20261225"
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / "alembic" / "versions" / f"{name}.py")
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    revisions = _revisions()
    assert set(revisions) - {parent for down in revisions.values() for parent in _parents(down)} == {migration.revision}

    conn = db.connection()
    schema = f"prd320_{uuid.uuid4().hex[:12]}"
    conn.execute(sa.text(f"CREATE SCHEMA {schema}"))
    conn.execute(sa.text(f"SET LOCAL search_path TO {schema}"))
    for table, kind in (("workspaces", "UUID"), ("users", "INTEGER"), ("workflow_definitions", "UUID")):
        conn.execute(sa.text(f"CREATE TABLE {table} (id {kind} PRIMARY KEY)"))

    def built():
        return [sorted(tuple(map(str, row)) for row in conn.execute(sa.text(sql), {"t": ["workflow_drafts"]})) for sql in _SNAPSHOT]
    try:
        Base.metadata.create_all(conn, tables=[WorkflowDraft.__table__], checkfirst=False)
        by_model = built()
        with Operations.context(MigrationContext.configure(conn)):
            migration.upgrade()
            assert built() == by_model and all(by_model)
            migration.downgrade()
            assert built() == [[], [], []]
            migration.upgrade()
        assert built() == by_model
    finally:
        db.rollback()
