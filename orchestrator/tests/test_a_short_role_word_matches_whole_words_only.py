"""An agent is no designer because it "builds" things.

The words of a role were looked for anywhere in an agent's text, so "ui" was found in "build" and "ops" in "shops",
and steps went to agents that had nothing to do with them. A word of three letters or fewer must stand alone, or in
the plural.
"""
from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from modules.coordination.agent_matcher import _compute_skill_match


def _agent(description, *, name="AGENT", skills=(), tags=()):
    return NS(name=name, description=description, skills=[NS(name=skill) for skill in skills], tags=list(tags))


@pytest.mark.parametrize("role, description", [
    ("designer", "Builds invoices"), ("admin", "Counts what the coffee shops owe"), ("ui", "Builds invoices")])
def test_a_short_word_inside_another_word_is_no_match(role, description):
    assert _compute_skill_match(_agent(description), role) == 0.0


def test_a_short_word_in_a_tag_must_stand_alone_too():
    assert _compute_skill_match(_agent("Pays bills", tags=["shops"]), "admin") == 0.0
    assert _compute_skill_match(_agent("Pays bills", tags=["ops"]), "admin") == 0.5


@pytest.mark.parametrize("description, skills", [("UI and UX for the shop", ()), ("Draws", ("ui_ux",))])
def test_the_same_word_on_its_own_still_matches(description, skills):
    assert _compute_skill_match(_agent(description, skills=skills), "designer") >= 0.6


@pytest.mark.parametrize("role, description", [("api", "Builds REST APIs"), ("api designer", "Looks after our APIs")])
def test_the_plural_of_a_short_word_matches_too(role, description):
    assert _compute_skill_match(_agent(description), role) >= 0.6


def test_a_longer_word_is_still_found_inside_another():
    assert _compute_skill_match(_agent("A ghostwriter for founders"), "writer") == 0.75
