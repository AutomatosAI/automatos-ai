"""A cloud drive's listing is read to its end, or it is an error.

A provider gives a folder one page at a time. The listing follows every page and, for a
sync, every folder below; when a page fails or is cut short it raises, so nobody takes
part of a folder, or nothing, for the whole of it.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS

import pytest

import core.cache as cache_mod
import core.models  # noqa: F401 — every mapper registered before rows are built
from modules.rag.services import cloud_listing
from modules.rag.services import cloud_sync_service as sync_mod
from modules.rag.services.cloud_listing import CloudListing, CloudListingError

FOLDER = "application/vnd.google-apps.folder"
PROVIDER_DETAIL = "HTTP 401 trace at /srv/internal"


class _Drive:
    """Stands in for Composio's executor: answers each listing call from ``pages``."""

    def __init__(self, pages):
        self.pages, self.calls = pages, []

    async def execute(self, *, action, params, **_kw):
        self.calls.append((action, params))
        answer = self.pages(action, params)
        if isinstance(answer, dict) and "success" in answer:
            return answer
        return {"success": True, "data": {"data": answer, "successful": True}, "error": None}


def _failed(**extra):
    return {"success": False, "data": None, "error": PROVIDER_DETAIL, **extra}


def _listing(app_name, pages):
    drive = _Drive(pages)
    return drive, CloudListing(drive, app_name, "ws")


def _names(files):
    return sorted(f["name"] for f in files)


def _google_pages(_action, params):
    """A root folder of two pages; the folder on its first page holds one more file."""
    if "'root-id' in parents" in params["q"]:
        if params.get("pageToken") == "page-2":
            return {"files": [{"id": "f2", "name": "b.md"}]}
        return {
            "files": [{"id": "f1", "name": "a.md", "size": "12", "modifiedTime": "2026-03-01T10:00:00.123Z"},
                      {"id": "sub", "name": "Sub", "mimeType": FOLDER}],
            "nextPageToken": "page-2",
        }
    assert "'sub' in parents" in params["q"]
    return {"files": [{"id": "f3", "name": "c.md"}, {"id": "root-id", "name": "loop", "mimeType": FOLDER}]}


def test_a_drive_folder_is_read_through_every_page_and_every_folder_below():
    drive, listing = _listing("GOOGLEDRIVE", _google_pages)
    files = asyncio.run(listing.files("root-id", recursive=True))
    assert _names(files) == ["a.md", "b.md", "c.md"]
    assert len(drive.calls) == 3  # the folder that leads back to the first is not opened again
    first = next(f for f in files if f["name"] == "a.md")
    assert (first["size"], first["modified_at"]) == (12, "2026-03-01T10:00:00.123Z")


def test_drive_is_asked_for_the_time_of_change_and_the_next_pages_token():
    drive, listing = _listing("GOOGLEDRIVE", _google_pages)
    asyncio.run(listing.files("root-id"))
    assert {"modifiedTime", "size", "nextPageToken"} <= set(drive.calls[0][1]["fields"].split(","))


def test_browsing_one_folder_reads_its_pages_and_not_the_folders_below():
    drive, listing = _listing("GOOGLEDRIVE", _google_pages)
    assert _names(asyncio.run(listing.files("root-id"))) == ["a.md", "b.md"]
    assert len(drive.calls) == 2


def test_dropbox_reads_below_by_itself_and_is_followed_by_its_cursor():
    def pages(action, params):
        if action == "DROPBOX_LIST_FOLDER_CONTINUE":
            assert params == {"cursor": "c1"}
            return {"entries": [{".tag": "file", "id": "id:2", "name": "b.md", "path_display": "/Docs/Sub/b.md"}],
                    "cursor": "c2", "has_more": False}
        assert (action, params) == ("DROPBOX_LIST_FILES_IN_FOLDER", {"path": "/Docs", "recursive": True})
        return {"entries": [{".tag": "file", "id": "id:1", "name": "a.md", "path_display": "/Docs/a.md"},
                            {".tag": "folder", "id": "id:9", "name": "Sub", "path_display": "/Docs/Sub"}],
                "cursor": "c1", "has_more": True}

    drive, listing = _listing("DROPBOX", pages)
    files = asyncio.run(listing.files("/Docs", recursive=True))
    assert [f["external_file_id"] for f in files] == ["/Docs/a.md", "/Docs/Sub/b.md"]
    assert len(drive.calls) == 2


def test_a_dropbox_path_too_long_to_keep_is_known_by_its_id():
    path = "/" + "d" * 300 + "/a.md"
    _drive, listing = _listing("DROPBOX", lambda *_a: {
        "entries": [{".tag": "file", "id": "id:1", "name": "a.md", "path_display": path}], "has_more": False})
    [found] = asyncio.run(listing.files("/Docs"))
    assert (found["external_file_id"], found["path"]) == ("id:1", path)


def test_box_folders_are_opened_by_id_and_pages_followed_by_marker():
    def pages(action, params):
        assert action == "BOX_LIST_ITEMS_IN_FOLDER" and params["usemarker"] is True
        if params["folder_id"] == "7":
            return {"entries": [{"type": "file", "id": "3", "name": "c.md"}]}
        if params.get("marker") == "m2":
            return {"entries": [{"type": "file", "id": "2", "name": "b.md"}]}
        return {"entries": [{"type": "folder", "id": "7", "name": "Sub"}], "next_marker": "m2"}

    _drive, listing = _listing("BOX", pages)
    assert _names(asyncio.run(listing.files("/", recursive=True))) == ["b.md", "c.md"]
    [folder] = asyncio.run(listing.folders("/"))
    assert (folder["name"], folder["path"]) == ("Sub", "7")


def test_a_failed_first_page_is_an_error_and_says_nothing_of_the_provider():
    _drive, listing = _listing("GOOGLEDRIVE", lambda *_a: _failed())
    for read in (listing.files, listing.folders):
        with pytest.raises(CloudListingError) as failed:
            asyncio.run(read("root-id"))
        assert PROVIDER_DETAIL not in str(failed.value)


def test_a_listing_that_breaks_off_is_an_error_not_a_short_list():
    def second_page_fails(action, params):
        return _failed() if params.get("pageToken") else _google_pages(action, params)

    _drive, listing = _listing("GOOGLEDRIVE", second_page_fails)
    with pytest.raises(CloudListingError):
        asyncio.run(listing.files("root-id", recursive=True))

    _drive, listing = _listing("DROPBOX", lambda *_a: {"entries": [], "has_more": True})
    with pytest.raises(CloudListingError, match="cut short"):
        asyncio.run(listing.files("/Docs"))


@pytest.mark.parametrize("answer", [{}, {"results": [{"id": "f1", "name": "a.md"}]}, {"files": None}, ["a.md"]])
def test_an_answer_that_names_no_list_is_an_error_not_an_empty_folder(answer):
    _drive, listing = _listing("GOOGLEDRIVE", lambda *_a: answer)
    for read in (listing.files, listing.folders):
        with pytest.raises(CloudListingError, match="Could not read the file listing"):
            asyncio.run(read("root-id"))


@pytest.mark.parametrize(("app_name", "answer"), [
    ("GOOGLEDRIVE", {"files": []}), ("DROPBOX", {"entries": [], "has_more": False}), ("BOX", {"entries": []})])
def test_an_empty_folder_is_an_empty_list(app_name, answer):
    _drive, listing = _listing(app_name, lambda *_a: answer)
    assert asyncio.run(listing.files("/", recursive=True)) == []


def test_a_listing_that_never_ends_is_an_error(monkeypatch):
    monkeypatch.setattr(cloud_listing, "_MAX_PAGES_PER_FOLDER", 3)
    drive, listing = _listing("GOOGLEDRIVE", lambda *_a: {"files": [], "nextPageToken": "again"})
    with pytest.raises(CloudListingError, match="too many files"):
        asyncio.run(listing.files("root-id"))
    assert len(drive.calls) == 3


def test_an_expired_sign_in_is_said_as_such():
    _drive, listing = _listing("DROPBOX", lambda *_a: _failed(error_type="composio_sign_in_expired"))
    with pytest.raises(CloudListingError, match="sign-in to DROPBOX has expired"):
        asyncio.run(listing.files("/Docs"))


# ── the service: what is cached, and what a sync asks for ───────────────────

class _NoRows:
    def query(self, _model):
        return self

    def filter(self, *_a):
        return self

    def all(self):
        return []


def _service(monkeypatch, pages, cached=None):
    kept = []
    monkeypatch.setattr(cache_mod, "get_cache_service", lambda: NS(
        get_cloud_listing=lambda *_a: cached, set_cloud_listing=lambda *a: kept.append(a)))
    service = sync_mod.CloudSyncService.__new__(sync_mod.CloudSyncService)
    service.db, service.executor = _NoRows(), _Drive(pages)
    monkeypatch.setattr(service, "_get_connection", lambda _id: NS(app_name="googledrive"))
    monkeypatch.setattr(service, "_workspace_id_for_connection", lambda _connection: "ws")
    return service, kept


def test_a_failed_listing_is_raised_and_never_cached(monkeypatch):
    service, kept = _service(monkeypatch, lambda *_a: _failed())
    with pytest.raises(CloudListingError):
        asyncio.run(service.list_files(5, "root-id"))
    with pytest.raises(CloudListingError):
        asyncio.run(service.list_folders(5, "root-id"))
    assert kept == []


def test_a_fresh_listing_asks_the_provider_even_when_one_is_cached(monkeypatch):
    old = [{"external_file_id": "old", "name": "old.md"}]
    service, _kept = _service(monkeypatch, _google_pages, cached=old)
    assert _names(asyncio.run(service.list_files(5, "root-id", recursive=True))) == ["old.md"]
    fresh = asyncio.run(service.list_files(5, "root-id", recursive=True, fresh=True))
    assert _names(fresh) == ["a.md", "b.md", "c.md"]
