"""A repository's skills are saved one by one, and the answer says "uploaded" only for a saved one. A skill's tags are
taken only as a list."""
from __future__ import annotations

import uuid

import pytest

from api import github_skill_import as skills
from core.models.core import Skill
from tests import helpers_prd288_w1_modules as h


@pytest.fixture
def db(test_engine):
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


def _repo(tmp_path, *described):
    """A cloned repository holding one SKILL.md per ``(name, version)``."""
    for name, version in described:
        folder = tmp_path / name
        folder.mkdir()
        (folder / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: Writes a summary.\nversion: '{version}'\n---\n\nWrite a short summary.\n",
            encoding="utf-8",
        )
    return tmp_path


def _statuses(results):
    return {result.slug: result.status for result in results}


def test_a_skill_that_cannot_be_saved_does_not_cost_the_others_theirs(db, tmp_path):
    tag = uuid.uuid4().hex[:8]
    first, refused, last = f"a-{tag}", f"m-{tag}", f"z-{tag}"
    repo = _repo(tmp_path, (first, "1.0.0"), (refused, "a-version-longer-than-its-column"), (last, "1.0.0"))

    results = skills.import_standalone_skills(repo, f"acme/{tag}", db)

    assert _statuses(results) == {first: "uploaded", refused: "error", last: "uploaded"}
    saved = db.query(Skill.name).filter(Skill.skill_source == f"github:acme/{tag}").all()
    assert {row.name for row in saved} == {first, last}


@pytest.mark.parametrize("written, stored", [("month", []), ("[2026, month]", ["2026", "month"])],
                         ids=["one-word", "a-list"])
def test_a_skills_tags_are_taken_only_as_a_list(db, tmp_path, written, stored):
    name = f"a-{uuid.uuid4().hex[:8]}"
    (tmp_path / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Writes a summary.\ntags: {written}\n---\n\nWrite a short summary.\n",
        encoding="utf-8",
    )

    results = skills.import_standalone_skills(tmp_path, f"acme/{name}", db)

    assert _statuses(results) == {name: "uploaded"}
    assert db.query(Skill.tags).filter(Skill.name == name).scalar() == stored


def test_nothing_is_called_uploaded_when_the_commit_fails(db, tmp_path, monkeypatch):
    name = f"a-{uuid.uuid4().hex[:8]}"

    def refuse():
        raise RuntimeError("the database went away")

    monkeypatch.setattr(db, "commit", refuse)
    results = skills.import_standalone_skills(_repo(tmp_path, (name, "1.0.0")), "acme/tools", db)

    assert _statuses(results) == {name: "error"}
    assert results[0].plugin_id is None and results[0].error == skills.IMPORT_FAILED


def test_a_long_repository_name_is_imported_and_found_again(db, tmp_path):
    tag = uuid.uuid4().hex[:8]
    repo_name = f"an-organisation-with-a-long-name/{tag}-a-repository-with-a-long-name"
    repo = _repo(tmp_path, (f"a-{tag}", "1.0.0"))

    assert _statuses(skills.import_standalone_skills(repo, repo_name, db)) == {f"a-{tag}": "uploaded"}
    assert _statuses(skills.import_standalone_skills(repo, repo_name, db)) == {f"a-{tag}": "updated"}


def test_two_long_names_that_start_alike_stay_two_sources():
    start = "github-organisation/" + "a" * 60

    assert skills.source_tag("acme/tools") == "github:acme/tools"
    assert skills.source_tag(start + "1") != skills.source_tag(start + "2")
    assert len(skills.source_tag(start + "1")) == skills.SOURCE_MAX_CHARS
