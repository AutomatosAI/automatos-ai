"""PRD-298 US-301 (core's copy): Auto's seeded skill explains the review gate.

Auto reads its skill to know what a Playbook step can do. The gate is a key on
a step that only the step tools' descriptions named, so the skill's Playbooks
section says: how to set one, that ``send_back_to`` is a step's order and not
the 0-based index the step tools take, that the review step's prompt needs no
format instructions, that a verdict is not an approval, and where a review
belongs. Each tool the section names is one the seed lists, and each field it
names is one the tools take.

Pure and LLM-free: the seed is read as text.
"""
from __future__ import annotations

import re
from pathlib import Path

from core.playbook_review_gate import DEFAULT_MAX_LOOPS, MAX_LOOPS, MAX_LOOPS_CAP, REVIEW_GATE_KEY, SEND_BACK_TO
from modules.tools.discovery.actions_playbook_steps import REVIEW_GATE_PROPERTIES

SEED = Path(__file__).resolve().parents[1] / "core" / "seeds" / "platform-management-skill.md"
SECTION_HEAD = "### 7i. Review Steps — Send the Work Back"
NEXT_SECTION = "## 8. Board & Task Management"
SAID = (
    "never write verdict or format instructions",
    "It is **not** the 0-based `index` / `step_index` the step tools take.",
    "**A verdict only routes the run.** It is not an approval.",
    "the run stops and asks the owner",
    "a review can't be skipped",
    "**Where to put it:** before any step that sends, posts, files or publishes something",
    "**Say the cost when you propose it.**",
)


def _skill() -> str:
    return SEED.read_text(encoding="utf-8")


def _section() -> str:
    text = _skill()
    assert text.count(SECTION_HEAD) == 1, "the skill has one review-gate section"
    return text[text.index(SECTION_HEAD):text.index(NEXT_SECTION)]


def _frontmatter_tools(text: str) -> set[str]:
    return set(re.findall(r"^\s*- name: (\S+)", text.split("---", 2)[1], re.M))


def test_the_skill_says_how_a_review_gate_works():
    section = _section()
    assert not [line for line in SAID if line not in section]


def test_the_section_names_the_fields_the_step_tools_take():
    section = _section()
    assert set(REVIEW_GATE_PROPERTIES) == {SEND_BACK_TO, MAX_LOOPS}
    assert f'"{REVIEW_GATE_KEY}": {{ "{SEND_BACK_TO}": 2, "{MAX_LOOPS}": 2 }}' in section
    assert f'"{REVIEW_GATE_KEY}": null' in section
    assert f"1 to {MAX_LOOPS_CAP}; {DEFAULT_MAX_LOOPS} when left out" in section


def test_every_tool_the_section_names_is_one_the_seed_lists():
    named = set(re.findall(r"`(platform_[a-z_]+)`", _section())) | set(re.findall(r'"tool": "(platform_[a-z_]+)"', _section()))
    assert named, "the section shows the tool calls"
    assert named <= _frontmatter_tools(_skill())


def test_the_step_shape_and_the_social_pattern_point_to_it():
    text = _skill()
    assert "gets a review gate (§7i)" in text
    assert "a review gate on Step 3 that sends the work back to Step 2, §7i" in text
