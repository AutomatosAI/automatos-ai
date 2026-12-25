"""A change to the brand kit's style references keeps whatever else was saved meanwhile.

The references live in the workspace's settings, one JSON value with the brand kit and every
other setting. Each change locks the row, reads it again and is made to what it finds. Here the
locked read (``Session.refresh(..., with_for_update=True)``) finds what another request committed
while this one was under way.
"""
from __future__ import annotations

import pytest

from tests import test_prd251bw3_brand_style as style_tests

storage = style_tests.storage  # the api fixture's document store
api = style_tests.api  # the documents router over workspaces held in memory
ROUTE, WS = style_tests.ROUTE, style_tests.WS
STYLE_ROUTE = "/api/documents/brand-kit/style"


def _meanwhile(api, change):
    """Another request commits ``change(settings)`` before this one's locked read."""
    def refresh(workspace, with_for_update=None):
        assert with_for_update is True
        workspace.settings = change(workspace.settings)

    api.db.refresh.side_effect = refresh


def _style(api):
    return api.workspaces[WS].settings["brand_style"]


def _with_first(settings, **fields):
    style = settings["brand_style"]
    first, *rest = style["references"]
    return {**settings, "brand_style": {**style, "references": [{**first, **fields}, *rest]}}


def _files(api):
    folder = api.storage / str(WS) / "brand" / "references"
    return sorted(path.stem for path in folder.iterdir()) if folder.exists() else []


def test_an_upload_keeps_a_setting_and_a_reference_saved_while_it_ran(api):
    other = {"id": "other", "note": "Saved first", "stance": "like"}
    _meanwhile(api, lambda settings: {**settings, "brand_kit": {"name": "Renamed"}, "brand_style": {"references": [other]}})
    answer = style_tests._upload(api)
    assert answer.status_code == 201, answer.text
    assert api.workspaces[WS].settings["brand_kit"] == {"name": "Renamed"}
    assert [ref["note"] for ref in _style(api)["references"]] == ["Saved first", "Warm light"]
    assert [ref["note"] for ref in answer.json()["references"]] == ["Saved first", "Warm light"]


def test_a_note_and_a_stance_saved_at_once_both_hold(api):
    ref = style_tests._upload(api, note="", stance="like").json()["references"][0]
    _meanwhile(api, lambda settings: _with_first(settings, stance="avoid"))
    answer = api.client.put(f"{ROUTE}/{ref['id']}", json={"note": "Too dark"})
    assert answer.status_code == 200, answer.text
    (saved,) = _style(api)["references"]
    assert (saved["note"], saved["stance"]) == ("Too dark", "avoid")


def test_the_last_place_taken_while_an_image_uploaded_refuses_it_and_keeps_no_file(api, monkeypatch):
    monkeypatch.setattr(style_tests.refs, "MAX_REFERENCES", 1)
    _meanwhile(api, lambda settings: {**settings, "brand_style": {"references": [{"id": "other"}]}})
    answer = style_tests._upload(api)
    assert answer.status_code == 422 and "remove one first" in answer.text
    assert [ref["id"] for ref in _style(api)["references"]] == ["other"]
    assert _files(api) == [] and api.launched == []


def test_a_removal_that_is_not_saved_keeps_the_image(api):
    ref = style_tests._upload(api).json()["references"][0]
    api.db.commit.side_effect = RuntimeError("the database went away")
    with pytest.raises(RuntimeError):
        api.client.delete(f"{ROUTE}/{ref['id']}")
    assert _files(api) == [ref["id"]]


def test_a_reference_removed_meanwhile_is_404(api):
    ref = style_tests._upload(api).json()["references"][0]
    _meanwhile(api, lambda settings: {**settings, "brand_style": {"references": []}})
    assert api.client.put(f"{ROUTE}/{ref['id']}", json={"note": "x"}).status_code == 404
    assert api.client.delete(f"{ROUTE}/{ref['id']}").status_code == 404


def test_the_ai_tools_setting_keeps_a_reference_added_meanwhile(api):
    _meanwhile(api, lambda settings: {**settings, "brand_style": {"references": [{"id": "other"}]}})
    answer = api.client.put(STYLE_ROUTE, json={"send_liked": False})
    assert answer.status_code == 200 and answer.json()["send_liked"] is False
    assert [ref["id"] for ref in _style(api)["references"]] == ["other"]
