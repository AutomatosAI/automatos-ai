"""PRD-300 (13 Dec 2026): the page's edits on the server, and a change read from flat parameters. No database.

``services/dashboards/edits.py`` ports the page's edits (``frontend/lib/dashboards/edit.ts`` and ``width-edit.ts``):
each answers a new document, or the one given and the page's sentence, and never changes what it was given; a
document they change still passes the page check. ``services/dashboards/change.py`` reads the change tool's flat
parameters, finds the tile by id or label, and makes the changes in order, refusing with one sentence.
"""
from __future__ import annotations

import copy

import pytest

from services.a2ui_pages.catalogue import CATALOG_ID, COLOUR_EACH_BAR, DASHBOARD, LABEL_MAX
from services.a2ui_pages.document import checked_page, dashboard_surface_id, feeds_of
from services.dashboards import chart_edits, edits
from services.dashboards.change import (
    NO_CHANGE, NO_SUCH_TILE, NO_TILE_NAMED, NOT_A_KIND, NOT_A_PLACE_NUMBER, REMOVE_ALONE, TWO_TILES, Change,
    apply_change, change_of, find_tile,
)
from services.dashboards.starters import agents_week_document
from services.module_host.module_pages import PageProblem

DASHBOARD_ID = "6f1c0d2a-b4e8-4c57-a0d3-9b2f5e7a1c44"
CHART_ID, CHART_LABEL = "by_agent", "Tasks done by each agent"
ROOT_ORDER = ["done", "agents", "board", "deliverables", "by_agent", "latest"]


def _parts(document):
    return {part["id"]: part for part in document["createSurface"]["components"]}


def _passes(document):
    """The edited document passes the page check a draft's checks begin with."""
    checked_page(document, kind=DASHBOARD, surface_id=dashboard_surface_id(DASHBOARD_ID))


def stat(part_id, label):
    return {"id": part_id, "component": "Stat", "label": label, "value": 1}


def _sectioned():
    """A dashboard with a figure and a section of two figures, and a row of two figures (an older layout)."""
    components = [
        {"id": "root", "component": "Stack", "children": ["first", "group", "row"]},
        stat("first", "First"),
        {"id": "group", "component": "Section", "title": "Group", "children": ["inner_a", "inner_b"]},
        stat("inner_a", "Inner A"), stat("inner_b", "Inner B"),
        {"id": "row", "component": "Columns", "children": ["left", "right"]},
        stat("left", "Left"), stat("right", "Right"),
    ]
    return {"version": "1.0", "createSurface": {"surfaceId": "x", "catalogId": CATALOG_ID, "components": components}}


@pytest.fixture
def week():
    return agents_week_document()


# ── each edit, as the page makes it ───────────────────────────────────────────

def test_a_charts_kind_changes_and_nothing_else(week):
    given = copy.deepcopy(week)

    edited = chart_edits.set_chart_kind(week, CHART_ID, "line")

    assert edited.refused is None and _parts(edited.document)[CHART_ID]["kind"] == "line"
    assert {key: part for key, part in _parts(edited.document).items() if key != CHART_ID} == {
        key: part for key, part in _parts(given).items() if key != CHART_ID}
    assert week == given                                                    # never the one given
    _passes(edited.document)


@pytest.mark.parametrize("part_id, kind", [("done", "line"), (CHART_ID, "spiral")])
def test_a_kind_on_a_figure_or_an_unknown_kind_is_refused_with_the_pages_sentence(week, part_id, kind):
    edited = chart_edits.set_chart_kind(week, part_id, kind)

    assert edited.refused == edits.NOT_A_CHART and edited.document == week


def test_a_width_is_written_and_full_is_written_by_leaving_it_out(week):
    third = edits.set_width(week, CHART_ID, "third")
    full = edits.set_width(week, CHART_ID, "full")

    assert _parts(third.document)[CHART_ID]["width"] == "third"
    assert "width" not in _parts(full.document)[CHART_ID] and full.refused is None
    _passes(third.document)
    _passes(full.document)


def test_the_dashboard_itself_takes_no_width_and_a_width_is_one_of_five(week):
    assert edits.set_width(week, "root", "half").refused == edits.NO_WIDTH
    assert edits.set_width(week, CHART_ID, "wide").refused == edits.NOT_A_WIDTH


def test_a_tiles_label_changes_within_its_length(week):
    edited = edits.set_label(week, CHART_ID, "Tasks per agent")

    assert _parts(edited.document)[CHART_ID]["label"] == "Tasks per agent"
    assert edits.set_label(week, CHART_ID, "").refused == edits.LABEL_LENGTH
    assert edits.set_label(week, CHART_ID, "x" * (LABEL_MAX + 1)).refused == edits.LABEL_LENGTH
    assert edits.set_label(week, "root", "Top").refused == edits.NOT_A_TILE
    _passes(edited.document)


def test_colour_each_bar_on_writes_true_and_off_removes_the_key(week):
    on = edits.set_colour_each_bar(week, CHART_ID, True)
    off = edits.set_colour_each_bar(on.document, CHART_ID, False)

    assert _parts(on.document)[CHART_ID][COLOUR_EACH_BAR] is True
    assert COLOUR_EACH_BAR not in _parts(off.document)[CHART_ID] and off.document == week
    assert edits.set_colour_each_bar(week, "done", True).refused == edits.NOT_A_CHART_COLOURS
    _passes(on.document)


def test_removing_a_tile_takes_it_and_the_feeds_only_it_read(week):
    edited = edits.remove_part(week, "deliverables")

    assert "deliverables" not in _parts(edited.document)
    assert _parts(edited.document)["root"]["children"] == [part for part in ROOT_ORDER if part != "deliverables"]
    assert set(feeds_of(week)) - set(feeds_of(edited.document)) == {"deliverables_made", "deliverables_change"}
    _passes(edited.document)


def test_removing_a_section_takes_every_part_under_it():
    edited = edits.remove_part(_sectioned(), "group")

    assert set(_parts(edited.document)) == {"root", "first", "row", "left", "right"}


@pytest.mark.parametrize("part_id, sentence", [
    ("root", edits.CANNOT_REMOVE_ROOT), ("nowhere", edits.NOT_ON_DASHBOARD), ("left", edits.ROW_NEEDS_TWO)])
def test_a_removal_the_page_refuses_is_refused_with_its_sentence(part_id, sentence):
    document = _sectioned()

    assert edits.remove_part(document, part_id).refused == sentence


def test_a_section_and_the_dashboard_keep_one_part():
    document = _sectioned()
    one_left = edits.remove_part(document, "inner_a").document
    alone = {**document, "createSurface": {**document["createSurface"], "components": [
        {"id": "root", "component": "Stack", "children": ["only"]},
        stat("only", "Only")]}}

    assert edits.remove_part(one_left, "inner_b").refused == edits.SECTION_KEEPS_ONE
    assert edits.remove_part(alone, "only").refused == edits.LAST_PART


def test_a_part_moves_among_the_parts_of_its_place(week):
    first = edits.move_within(week, "latest", 0)
    past_the_end = edits.move_within(week, "done", 40)

    assert _parts(first.document)["root"]["children"] == ["latest", *ROOT_ORDER[:-1]]
    assert _parts(past_the_end.document)["root"]["children"] == [*ROOT_ORDER[1:], "done"]
    _passes(first.document)


def test_a_part_in_a_section_moves_within_the_section():
    edited = edits.move_within(_sectioned(), "inner_b", 0)

    assert _parts(edited.document)["group"]["children"] == ["inner_b", "inner_a"]


@pytest.mark.parametrize("part_id, index, sentence", [
    ("root", 0, edits.CANNOT_MOVE_ROOT), ("first", -1, edits.NOT_A_POSITION), ("left", 0, edits.NOT_INTO_A_ROW),
    ("nowhere", 0, edits.NOT_ON_DASHBOARD)])
def test_a_move_the_page_refuses_is_refused_with_its_sentence(part_id, index, sentence):
    assert edits.move_within(_sectioned(), part_id, index).refused == sentence


def test_a_document_that_is_not_a_page_has_no_parts():
    assert chart_edits.set_chart_kind({"version": "1.0"}, CHART_ID, "line").refused == edits.NOT_ON_DASHBOARD


# ── the change tool's parameters ──────────────────────────────────────────────

def test_the_parameters_read_as_a_change():
    change = change_of({"kind": " Line ", "width": "Full", "colour_each_bar": "true", "move_to": "2",
                        "label": "  Per agent "})

    assert change == Change(kind="line", width="full", label="Per agent", colour_each_bar=True, move_to=2)
    assert change_of({"remove": True}) == Change(remove=True)
    assert change_of({"colour_each_bar": False}).colour_each_bar is False
    assert change_of({"move_to": 2.0}).move_to == 2      # JSON's 2.0, as a small model may send it


@pytest.mark.parametrize("params, sentence", [
    ({}, NO_CHANGE), ({"remove": False}, NO_CHANGE), ({"remove": True, "kind": "line"}, REMOVE_ALONE),
    ({"kind": "spiral"}, NOT_A_KIND), ({"move_to": 0}, NOT_A_PLACE_NUMBER), ({"move_to": True}, NOT_A_PLACE_NUMBER),
    ({"move_to": "first"}, NOT_A_PLACE_NUMBER), ({"move_to": 1.5}, NOT_A_PLACE_NUMBER), ({"colour_each_bar": "maybe"}, "colour_each_bar is true or false."),
    ({"label": 5}, "label is text.")])
def test_parameters_of_the_wrong_form_are_refused_with_a_sentence(params, sentence):
    with pytest.raises(PageProblem) as refused:
        change_of(params)

    assert refused.value.status == 422 and refused.value.message == sentence


# ── the tile ──────────────────────────────────────────────────────────────────

def test_a_tile_is_found_by_its_id_or_its_label_without_case(week):
    assert find_tile(week, CHART_ID) == CHART_ID
    assert find_tile(week, "  tasks DONE by each agent ") == CHART_ID


def test_an_unknown_tile_is_refused_naming_the_tiles_there_are(week):
    with pytest.raises(PageProblem) as refused:
        find_tile(week, "Revenue")

    said = refused.value.message
    assert said.startswith(NO_SUCH_TILE.split("{")[0]) and "Revenue" in said
    for part_id, label in [(CHART_ID, CHART_LABEL), ("done", "Tasks done"), ("latest", "Latest deliverables")]:
        assert part_id in said and label in said


def test_a_label_two_tiles_share_is_refused_naming_both_ids():
    document = _sectioned()
    for part in document["createSurface"]["components"]:
        if part["id"] in ("left", "right"):
            part["label"] = "Same"

    with pytest.raises(PageProblem) as refused:
        find_tile(document, "same")

    assert refused.value.message.startswith(TWO_TILES.split("{")[0])
    assert "left" in refused.value.message and "right" in refused.value.message


@pytest.mark.parametrize("named", [None, "", "   ", 7])
def test_no_tile_named_is_refused(week, named):
    with pytest.raises(PageProblem) as refused:
        find_tile(week, named)

    assert refused.value.message == NO_TILE_NAMED


# ── the changes made ──────────────────────────────────────────────────────────

def test_the_exact_failing_request_is_one_word_changed(week):
    applied = apply_change(week, find_tile(week, CHART_LABEL), change_of({"kind": "line"}))

    expected = copy.deepcopy(week)
    _parts(expected)[CHART_ID]["kind"] = "line"
    assert applied.document == expected
    assert applied.said == ("its kind is now line (it was bar)",) and CHART_LABEL in applied.tile


def test_several_changes_in_one_call_are_made_in_turn(week):
    applied = apply_change(week, CHART_ID, change_of({"kind": "line", "width": "full", "move_to": 1}))

    chart = _parts(applied.document)[CHART_ID]
    assert chart["kind"] == "line" and "width" not in chart
    assert _parts(applied.document)["root"]["children"][0] == CHART_ID
    assert len(applied.said) == 3 and "place 1 of 6 on the dashboard" in applied.said[2]
    _passes(applied.document)


def test_a_change_that_does_not_apply_to_the_tile_refuses_the_whole_call(week):
    with pytest.raises(PageProblem) as refused:
        apply_change(week, "done", change_of({"width": "half", "kind": "line"}))

    assert "Stat" in refused.value.message and edits.NOT_A_CHART in refused.value.message
    assert "Tasks done" in refused.value.message


def test_a_removal_says_which_feeds_went_with_it(week):
    applied = apply_change(week, CHART_ID, change_of({"remove": "true"}))

    assert CHART_ID not in _parts(applied.document)
    assert applied.said == ("removed it, and the feed done_by_agent only it read",)
