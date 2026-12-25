"""Saving a skill with an emptied description or category stores it empty; a field left out comes from SKILL.md."""
from types import SimpleNamespace

from api.workspace_skills import UpdateSkillBody, _apply_frontmatter

CONTENT = "---\nname: weekly-report\ndescription: From the file\ncategory: finance\n---\n\n# Weekly report\n"
PLAIN = "# Weekly report\n"


def _applied(content, **sent):
    skill = SimpleNamespace(description="Stored", category="reporting", tags=["week"], skill_version="1.0.0",
                            skill_metadata={})
    _apply_frontmatter(skill, content, UpdateSkillBody(content=content, **sent))
    return skill


def _saved(content, **sent):
    skill = _applied(content, **sent)
    return skill.description, skill.category


def test_an_emptied_field_is_stored_empty_though_the_file_has_one():
    assert _saved(CONTENT, description="", category="") == ("", "")


def test_a_field_left_out_is_taken_from_the_file_and_then_from_the_skill():
    assert _saved(CONTENT) == ("From the file", "finance")
    assert _saved(PLAIN) == ("Stored", "reporting")


def test_a_sent_field_wins_over_the_file():
    assert _saved(CONTENT, description="Typed", category="ops") == ("Typed", "ops")


def test_tags_are_taken_from_the_file_only_as_a_list():
    assert _applied("---\nname: weekly-report\ntags: [month, year]\n---\n\n# Weekly report\n").tags == ["month", "year"]
    assert _applied("---\nname: weekly-report\ntags: month\n---\n\n# Weekly report\n").tags == ["week"]
    assert _applied("---\nname: weekly-report\ntags: [2026, month]\n---\n\n# Weekly report\n").tags == ["2026", "month"]
