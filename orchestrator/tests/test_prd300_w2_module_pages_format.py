"""PRD-300 Wave 2 (US-220): the surface id of a module's page, and reading a page in either form.

Pure, no database.

* ``module_surface_id``: ``module_<namespace>_<slug>__<page id>``, each hyphen an underscore; on a component id's
  characters, as a dashboard's ``dashboard_<hex>`` is; two different pages never share one.
* ``is_page_v1`` knows the old format by its ``format``; ``as_a2ui`` converts it with the one converter, gives an
  A2UI page core's surface id (wherever the given one was), and hands anything else back as it is for the check to
  name; it never changes its argument.
"""
from __future__ import annotations

import itertools
import re

import pytest

from services.a2ui_pages.convert import from_page_v1
from services.module_host.page_format import as_a2ui, is_page_v1, module_surface_id
from tests import helpers_prd300_w2_module_pages as w2

SURFACE_FORM = re.compile(r"^[a-z0-9_]+$")


@pytest.mark.parametrize("module_id, page_id, surface_id", [
    ("acme.incidents", "incidents", "module_acme_incidents__incidents"),
    ("acme.incidents", "new-incident", "module_acme_incidents__new_incident"),
    ("acme.night-shift", "board", "module_acme_night_shift__board"),
    ("ops2.a-b-c", "x-1", "module_ops2_a_b_c__x_1"),
])
def test_the_surface_id_of_a_module_s_page(module_id, page_id, surface_id):
    assert module_surface_id(module_id, page_id) == surface_id
    assert SURFACE_FORM.fullmatch(surface_id)


def test_two_different_pages_never_share_a_surface_id():
    modules = ("acme.a", "acme.a-b", "acme.ab", "acme.a-b-c", "acmeb.c", "acme.b-c")
    pages = ("c", "b-c", "a", "b", "c-d", "bc")
    pairs = list(itertools.product(modules, pages))
    assert len({module_surface_id(module_id, page_id) for module_id, page_id in pairs}) == len(pairs)


def test_the_old_format_is_known_by_its_format():
    assert is_page_v1(w2.v1_list_page()) is True
    assert is_page_v1(w2.example_page()) is False
    assert is_page_v1({"format": "automatos-page/v2", "components": []}) is False
    assert is_page_v1([w2.v1_list_page()]) is False


def test_an_old_page_is_converted_with_the_one_converter():
    page = w2.v1_one_page()
    before = w2.copied(page)
    surface = module_surface_id("acme.incidents", "incident")

    assert as_a2ui(page, surface) == from_page_v1(before, surface_id=surface)
    assert page == before


@pytest.mark.parametrize("given", ["module_elsewhere__x", None])
def test_an_a2ui_page_gets_core_s_surface_id(given):
    page = w2.example_page()
    if given is None:
        w2.create(page).pop("surfaceId")
    else:
        w2.create(page)["surfaceId"] = given
    before = w2.copied(page)

    read = as_a2ui(page, "module_acme_incidents__incidents")

    assert w2.create(read)["surfaceId"] == "module_acme_incidents__incidents"
    assert {key: item for key, item in w2.create(read).items() if key != "surfaceId"} == {
        key: item for key, item in w2.create(before).items() if key != "surfaceId"}
    assert page == before


@pytest.mark.parametrize("value", [{"components": []}, {"createSurface": "x"}, [], "words", 7, None])
def test_anything_else_comes_back_as_it_is(value):
    assert as_a2ui(value, "module_acme_incidents__incidents") == value
