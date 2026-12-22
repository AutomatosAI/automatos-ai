"""PRD-300 §5.9 (22 Dec 2026): a parameter's choices, read from the app's own listing (``feeds.choices``). Pure.

The things of a listing's answer, nested ones included, become ``{id, name}`` choices: a thing with no text id is
skipped, one with no name is named by its id, an id is listed once, at most ``CHOICES_MAX``, names cut. The sources
tool reads them only for the one action a search names whole.
"""
from __future__ import annotations

from services.dashboards.feeds import choices as c
from services.dashboards.feeds.definition import checked_feed
from modules.tools.discovery import dashboard_source_choices as joins

GA = c.CHOICE_SOURCES[0]
SUMMARIES = {"accountSummaries": [
    {"account": "accounts/1", "displayName": "Shop", "propertySummaries": [
        {"property": "properties/11", "displayName": "Shop web"},
        {"property": "properties/12", "displayName": "  "}]},
    {"account": "accounts/2", "displayName": "Blog", "propertySummaries": [
        {"property": "properties/11", "displayName": "Shop web again"},
        {"property": 21, "displayName": "not a text id"},
        {"displayName": "no id"}]},
    {"account": "accounts/3"}]}


def test_ga_properties_are_its_report_choices():
    assert (GA.app, GA.param, GA.action) == ("GOOGLE_ANALYTICS", "property", "GOOGLE_ANALYTICS_LIST_ACCOUNT_SUMMARIES")
    assert c.sources_for("GOOGLE_ANALYTICS", ["dateRanges", "property"]) == (GA,)
    assert c.sources_for("GOOGLE_ANALYTICS", ["dateRanges"]) == ()
    assert c.sources_for("ACME", ["property"]) == ()


def test_nested_things_become_choices_once_each_named_by_their_id_when_they_have_no_name():
    assert c.choices_in(SUMMARIES, GA) == [{"id": "properties/11", "name": "Shop web"},
                                           {"id": "properties/12", "name": "properties/12"}]


def test_an_answer_with_no_list_has_no_choices():
    assert c.choices_in({}, GA) == [] and c.choices_in(None, GA) == []
    assert c.choices_in({"accountSummaries": 3}, GA) == []


def test_flat_things_are_read_without_each():
    flat = c.ChoiceSource(app="ACME", param="board", action="ACME_LIST_BOARDS", rows="/boards", each=None, id="/id",
                          name="/title")
    assert c.choices_in({"boards": [{"id": "b1", "title": "Ops"}]}, flat) == [{"id": "b1", "name": "Ops"}]


def test_at_most_the_cap_is_listed_and_names_are_cut():
    many = {"accountSummaries": [{"propertySummaries": [
        {"property": f"properties/{n}", "displayName": "x" * 200} for n in range(c.CHOICES_MAX + 5)]}]}
    listed = c.choices_in(many, GA)
    assert len(listed) == c.CHOICES_MAX and {len(choice["name"]) for choice in listed} == {c.NAME_MAX}


def test_a_listing_is_admitted_as_a_feed_that_keeps_no_field():
    feed = checked_feed("choices", c.listing_definition(GA))
    assert feed.source == {"kind": "tool", "app": GA.app, "action": GA.action, "params": {}}
    assert feed.shape == {"kind": "count", "rows": "/accountSummaries"}


def test_choices_are_read_only_for_the_one_action_a_search_names_whole():
    one = {"app": "GOOGLE_ANALYTICS", "actions": [{"action": "GOOGLE_ANALYTICS_RUN_REPORT", "input": {"property": {}}}]}
    short = {"app": "GOOGLE_ANALYTICS", "actions": [{"action": "GOOGLE_ANALYTICS_RUN_REPORT", "what": "Run"}]}
    two = {"app": "GOOGLE_ANALYTICS", "actions": [one["actions"][0], one["actions"][0]]}
    assert joins.choice_sources(one) == (GA,)
    assert joins.choice_sources(short) == () and joins.choice_sources(two) == ()


def test_the_choices_read_join_the_listing_and_a_failed_read_says_so_in_cut():
    listing = {"app": "GOOGLE_ANALYTICS", "actions": [], "cut": ["earlier"]}
    joined = joins.joined(listing, [{"param": "property", "choices": [{"id": "properties/11", "name": "Shop web"}]}])
    assert joined["choices"] == {"property": [{"id": "properties/11", "name": "Shop web"}]}
    assert joined["about_choices"] == joins.ABOUT_CHOICES and joined["cut"] == ["earlier"]
    failed = joins.joined(listing, [{"param": "property", "error": "It could not be read."}])
    assert "choices" not in failed and failed["cut"] == ["earlier", "It could not be read."]
    assert listing["cut"] == ["earlier"]
