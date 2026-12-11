"""A workspace persona whose slug another create takes between the check and the insert is still made.

``services.personas.create_workspace_persona`` checks the slug is free, then inserts. A second create with the
same name can insert that slug in between, and the unique index on ``personas.slug`` refuses the first insert.
The create then rolls back and inserts once more under a suffixed slug, instead of failing.

PURE: a stand-in session whose check finds the slug free and whose first commit is refused as the unique index
refuses it.
"""
from __future__ import annotations

from sqlalchemy.exc import IntegrityError

from services import personas
from services.personas import SLUG_CHARS, SLUG_SUFFIX_CHARS

WORKSPACE_ID = "6f1c2d3e-0000-4000-8000-000000000001"


class SlugTakenMeanwhile:
    """A session: the slug check finds nothing; the first commit is refused by the slug's unique index."""

    def __init__(self) -> None:
        self.added, self.commits, self.rollbacks, self.refreshed = [], 0, 0, []

    def query(self, *_models):
        return self

    def filter(self, *_conditions):
        return self

    def first(self):
        return None

    def add(self, row) -> None:
        self.added.append(row)

    def commit(self) -> None:
        self.commits += 1
        if self.commits == 1:
            raise IntegrityError("INSERT INTO personas", {}, Exception("duplicate key value: personas_slug_key"))

    def rollback(self) -> None:
        self.rollbacks += 1

    def refresh(self, row) -> None:
        self.refreshed.append(row)


def test_a_create_whose_slug_was_taken_meanwhile_is_made_under_a_suffixed_slug():
    db = SlugTakenMeanwhile()

    made = personas.create_workspace_persona(db, WORKSPACE_ID, {"name": "House Voice"})

    assert (db.commits, db.rollbacks) == (2, 1)
    assert [row.slug for row in db.added][0] == "house-voice"
    assert made is db.added[1] and db.refreshed == [made]
    assert made.slug.startswith("house-voice-") and len(made.slug) == len("house-voice-") + SLUG_SUFFIX_CHARS
    assert (made.name, made.scope, made.source) == ("House Voice", personas.WORKSPACE, personas.WORKSPACE)


def test_a_suffixed_slug_of_a_name_as_long_as_the_column_still_fits_the_column():
    db = SlugTakenMeanwhile()
    name = "v" * SLUG_CHARS

    made = personas.create_workspace_persona(db, WORKSPACE_ID, {"name": name})

    assert db.added[0].slug == name
    assert len(made.slug) == SLUG_CHARS
    assert made.slug.startswith("v" * (SLUG_CHARS - 1 - SLUG_SUFFIX_CHARS) + "-")
