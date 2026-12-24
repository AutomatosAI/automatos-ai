"""
Reading a cloud drive's folders and files
=========================================

A provider answers a listing one page at a time, and each has its own way to ask for
the next page. This module follows every page and, when asked, every folder below the
one it starts at, so a caller gets the whole listing or an error: a listing that failed
or was cut short is never handed on as if the folder held no more.
"""

import logging
from collections import deque
from dataclasses import dataclass, replace
from typing import Any, AsyncIterator, Dict, List, Optional
from uuid import UUID

from core.composio.expired_calls import ERROR_TYPE as SIGN_IN_EXPIRED

logger = logging.getLogger(__name__)

_DRIVE_FOLDER = "application/vnd.google-apps.folder"
# Without these Drive answers names and ids only: no size, no time of change. Naming any
# field also leaves out the next page's token unless it is named too.
_DRIVE_FIELDS = "id,name,mimeType,size,modifiedTime,nextPageToken"
_BOX_FIELDS = "id,type,name,size,modified_at"
_PAGE_SIZE = 1000  # the most Drive and Box give in one page

# What Drive, Dropbox or Box, and some answers of Composio's, call the list in a page.
_LIST_NAMES = ("files", "entries", "items")

# Bounds on one listing, so a drive that never stops answering cannot hold a sync for ever.
_MAX_PAGES_PER_FOLDER = 200
_MAX_FOLDERS = 2000

# cloud_documents.external_file_id holds this many characters.
_MAX_FILE_ID = 255


class CloudListingError(RuntimeError):
    """The listing could not be read to its end. The message is written for the
    workspace; what the provider answered goes to the server log."""


@dataclass(frozen=True)
class _Call:
    """One listing request to a provider."""

    action: str
    params: Dict[str, Any]


def _first_call(app_name: str, path: str, *, recursive: bool, folders_only: bool) -> _Call:
    """The request for the first page of the folder at ``path``."""
    at_root = path == "/"
    if app_name == "GOOGLEDRIVE":
        query = f"'{'root' if at_root else path}' in parents and trashed = false"
        if folders_only:
            query += f" and mimeType = '{_DRIVE_FOLDER}'"
        return _Call("GOOGLEDRIVE_LIST_FILES", {"q": query, "pageSize": _PAGE_SIZE, "fields": _DRIVE_FIELDS})
    if app_name == "DROPBOX":
        return _Call("DROPBOX_LIST_FILES_IN_FOLDER", {"path": "" if at_root else path, "recursive": recursive})
    if app_name == "BOX":
        return _Call("BOX_LIST_ITEMS_IN_FOLDER", {
            "folder_id": "0" if at_root else path, "fields": _BOX_FIELDS, "limit": _PAGE_SIZE, "usemarker": True,
        })
    raise CloudListingError(f"Listing the files of {app_name} is not supported.")


def _next_call(app_name: str, call: _Call, page: Dict[str, Any]) -> Optional[_Call]:
    """The request for the page after ``page``, or None when it was the last."""
    if app_name == "DROPBOX":
        if not page.get("has_more"):
            return None
        if not page.get("cursor"):
            raise CloudListingError(f"The file listing from {app_name} was cut short. Try again.")
        return _Call("DROPBOX_LIST_FOLDER_CONTINUE", {"cursor": page["cursor"]})
    asked_with, answered_as = ("marker", "next_marker") if app_name == "BOX" else ("pageToken", "nextPageToken")
    token = page.get(answered_as)
    return replace(call, params={**call.params, asked_with: token}) if token else None


def _items(page: Dict[str, Any]) -> List[Dict[str, Any]]:
    """A page's files and folders, under the name the provider gives the list."""
    return next((page[name] for name in _LIST_NAMES if page.get(name)), [])


def _is_folder(item: Dict[str, Any]) -> bool:
    """Whether an entry is a folder, in the words of Drive, Dropbox or Box."""
    return item.get("mimeType") == _DRIVE_FOLDER or item.get(".tag") == "folder" or item.get("type") == "folder"


def _folder_path(app_name: str, item: Dict[str, Any]) -> str:
    """What a folder is asked for by: its id on Drive and Box, its path on Dropbox."""
    if app_name == "DROPBOX":
        return item.get("path_display") or item.get("path") or item.get("name", "")
    return str(item.get("id") or "")


def _file_id(app_name: str, item: Dict[str, Any]) -> str:
    """What a file is downloaded by: its id on Drive and Box, its path on Dropbox, which
    also takes the id where the path is too long to keep."""
    path, item_id = item.get("path_display") or "", str(item.get("id") or "")
    if app_name == "DROPBOX" and path and (len(path) <= _MAX_FILE_ID or not item_id):
        return path
    return item_id or path


def _folder_entry(app_name: str, item: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "name": item.get("name") or item.get("title") or "",
        "path": _folder_path(app_name, item),
        "has_children": True,  # assume expandable
    }


def _file_entry(app_name: str, item: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "external_file_id": _file_id(app_name, item),
        "name": item.get("name") or item.get("title") or "",
        "path": item.get("path_display") or item.get("path") or "",
        "mime_type": item.get("mimeType") or item.get("mime_type") or "",
        "size": int(item.get("size") or item.get("fileSize") or 0),  # Drive sends it as text
        "modified_at": item.get("modifiedTime") or item.get("server_modified") or item.get("modified_at"),
    }


class CloudListing:
    """The folders and files of one connected drive, read through Composio."""

    def __init__(self, executor: Any, app_name: str, workspace_id: UUID):
        self._executor = executor
        self._app_name = app_name
        self._workspace_id = workspace_id

    async def folders(self, path: str) -> List[Dict[str, Any]]:
        """The folders directly in ``path``: name, path and has_children of each."""
        first = _first_call(self._app_name, path, recursive=False, folders_only=True)
        return [
            _folder_entry(self._app_name, item)
            async for page in self._pages(first) for item in _items(page) if _is_folder(item)
        ]

    async def files(self, path: str, recursive: bool = False) -> List[Dict[str, Any]]:
        """The files in ``path`` and, when ``recursive``, in every folder below it; each once."""
        files: Dict[str, Dict[str, Any]] = {}
        waiting, seen = deque([path]), {path}
        while waiting:
            first = _first_call(self._app_name, waiting.popleft(), recursive=recursive, folders_only=False)
            async for page in self._pages(first):
                entries = [_file_entry(self._app_name, item) for item in _items(page) if not _is_folder(item)]
                files.update({entry["external_file_id"]: entry for entry in entries if entry["external_file_id"]})
                below = self._folders_to_read(page) if recursive else []
                found = [folder for folder in dict.fromkeys(below) if folder not in seen]
                waiting.extend(found)
                seen.update(found)
            if len(seen) > _MAX_FOLDERS:
                raise CloudListingError(
                    f"This folder holds more than {_MAX_FOLDERS:,} folders, too many for one sync. Choose a smaller one."
                )
        return list(files.values())

    def _folders_to_read(self, page: Dict[str, Any]) -> List[str]:
        """The folders of a page still to be opened. Dropbox opens them itself."""
        if self._app_name == "DROPBOX":
            return []
        paths = (_folder_path(self._app_name, item) for item in _items(page) if _is_folder(item))
        return [path for path in paths if path]

    async def _pages(self, first: _Call) -> AsyncIterator[Dict[str, Any]]:
        """Every page of one folder's listing, in order."""
        call: Optional[_Call] = first
        for _ in range(_MAX_PAGES_PER_FOLDER):
            page = await self._read(call)
            yield page
            call = _next_call(self._app_name, call, page)
            if call is None:
                return
        raise CloudListingError("This folder holds too many files to list in one go. Choose a smaller one.")

    async def _read(self, call: _Call) -> Dict[str, Any]:
        """One page, out of Composio's envelope."""
        result = await self._executor.execute(
            action=call.action, params=call.params, agent_id=0, workspace_id=self._workspace_id,
            app_name=self._app_name, skip_validation=True,
        )
        if not result.get("success"):
            logger.error("Cloud listing %s failed: %s", call.action, result.get("error"))
            if result.get("error_type") == SIGN_IN_EXPIRED:
                raise CloudListingError(f"The sign-in to {self._app_name} has expired. Connect it again, then sync.")
            raise CloudListingError(f"Could not read the file listing from {self._app_name}. Try again.")
        outer = result.get("data")
        page = outer["data"] if isinstance(outer, dict) and "data" in outer else outer
        # An empty folder still names its list. An answer without one is not an empty folder.
        if not isinstance(page, dict) or not any(isinstance(page.get(name), list) for name in _LIST_NAMES):
            answered = list(page) if isinstance(page, dict) else type(page).__name__
            logger.error("Cloud listing %s answered without a list of files: %s", call.action, answered)
            raise CloudListingError(f"Could not read the file listing from {self._app_name}. Try again.")
        return page
