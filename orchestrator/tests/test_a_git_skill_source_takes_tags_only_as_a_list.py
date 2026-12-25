"""A git skill source stores a skill's tags only when SKILL.md gives a list, when the skill is added and when it is
updated. A tag written as a number is kept as its text."""
from __future__ import annotations

import uuid

import pytest

from core.models.core import Skill
from modules.agents.services.skill_loader import SkillLoader, SkillLoaderConfig
from tests import helpers_prd288_w1_modules as h


@pytest.fixture(autouse=True)
def skills_folder(monkeypatch, tmp_path):
    monkeypatch.setattr(SkillLoaderConfig, "SKILLS_BASE_DIR", str(tmp_path / "cache"))


@pytest.fixture
def db(test_engine):
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.mark.parametrize("written, stored", [("month", []), ("[2026, month]", ["2026", "month"])],
                         ids=["one-word", "a-list"])
def test_a_skill_added_and_then_updated_takes_tags_only_as_a_list(db, tmp_path, written, stored):
    name = f"weekly-{uuid.uuid4().hex[:8]}"
    source_id = uuid.uuid4().int % 1_000_000_000
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Writes a summary.\ntags: {written}\n---\n\nWrite a short summary.\n",
        encoding="utf-8",
    )
    loader = SkillLoader(db)

    for change in ("added", "updated"):
        indexed = loader._index_repository(db, source_id, str(repo))

        assert indexed["changes"][change] == [name]
        assert db.query(Skill.tags).filter(Skill.name == name).scalar() == stored


@pytest.mark.parametrize("stored, read", [("month", []), (["month", "year"], ["month", "year"])],
                         ids=["one-word", "a-list"])
def test_a_skill_with_no_metadata_of_its_own_gives_its_stored_tags_only_as_a_list(stored, read):
    skill = Skill(name="weekly", skill_type="custom", tags=stored)

    assert SkillLoader().load_metadata_for_skill(skill)["tags"] == read
