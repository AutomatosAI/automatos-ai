"""The file parameters of a Composio call, handed to Composio as files.

An agent names a file by its link or by its workspace path; Composio's upload actions
take a file already in Composio's store. For the actions in ``UPLOAD_ACTIONS``, the
parameters whose name says they hold a file are uploaded and replaced; every other
parameter (the text of a post above all, which may be a bare link) is sent as given.

A file that can't be uploaded stops the call (``upload_spec.FileUploadFailed``): the
action would otherwise get a link where it needs a file, or post without its picture.
"""
from __future__ import annotations

import asyncio
import logging
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from uuid import UUID

from core.composio import upload_spec
from core.composio.client import get_composio_client
from core.composio.linkedin_image_workaround import leaves_its_images_to_the_direct_api

logger = logging.getLogger(__name__)

UPLOAD_ACTIONS = {
    "TWITTER_UPLOAD_MEDIA",
    "TWITTER_INITIALIZE_MEDIA_UPLOAD",
    "TWITTER_UPLOAD_LARGE_MEDIA",
    "TWITTER_APPEND_MEDIA_UPLOAD",
    "LINKEDIN_CREATE_LINKED_IN_POST",
    "LINKEDIN_CREATE_IMAGE_POST",
    "LINKEDIN_CREATE_SHARE",
    "LINKEDIN_INITIALIZE_IMAGE_UPLOAD",
    "LINKEDIN_REGISTER_IMAGE_UPLOAD",
}

_URL_PREFIXES = ("http://", "https://")
_FILE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg",
    ".mp4", ".mov", ".avi", ".webm",
    ".pdf", ".bmp", ".tiff", ".heic",
}
# The last word of a parameter that holds a file (``media``, ``share_media``, ``image``),
# once a closing word for where it is ("url", "path") is taken off (``media_urls``).
_FILE_WORDS = frozenset({
    "media", "image", "images", "photo", "photos", "picture", "pictures", "thumbnail", "thumbnails",
    "video", "videos", "file", "files", "document", "documents", "attachment", "attachments",
})
_LOCATION_WORDS = frozenset({"url", "urls", "uri", "link", "links", "src", "path", "paths"})
_WORD_BREAK = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|[^A-Za-z0-9]+")


def is_file_reference(value: str) -> bool:
    """Return True if a string looks like a URL or workspace file path."""
    if value.startswith(_URL_PREFIXES):
        return True
    return "/" in value and Path(value).suffix.lower() in _FILE_EXTENSIONS


def _words(name: str) -> List[str]:
    """The lower-case words of a parameter name, without a closing "url" or "path"."""
    words = [word.lower() for word in _WORD_BREAK.split(name) if word]
    return words[:-1] if words and words[-1] in _LOCATION_WORDS else words


def _holds_a_file(name: str) -> bool:
    """Whether a parameter's name says its value is a file."""
    words = _words(name)
    return bool(words) and words[-1] in _FILE_WORDS


def _reference_in(item: Any) -> Optional[str]:
    """The link or path one item of a file parameter names: the item itself, or in a dict the
    value of a file key or of a bare ``url`` or ``path``. ``None`` for a file Composio already
    holds (``s3key``) and for anything else."""
    if isinstance(item, str):
        return item if is_file_reference(item) else None
    if not isinstance(item, dict) or "s3key" in item:
        return None
    named = (value for key, value in item.items() if _holds_a_file(key) or not _words(key))
    return next((value for value in named if isinstance(value, str) and is_file_reference(value)), None)


@leaves_its_images_to_the_direct_api   # P256-FIX-RVW-2: the direct LinkedIn API reads them itself
async def resolve_file_uploads(
    action: str,
    params: Dict[str, Any],
    workspace_id: UUID,
) -> tuple[Dict[str, Any], list[Path]]:
    """``params`` with its file parameters uploaded to Composio, and the temporary files to remove.

    Shared by ``ComposioToolExecutor.execute`` and the Playbook step, so every Composio
    action gets the same file handling. ``params`` itself is not changed. Raises
    ``upload_spec.FileUploadFailed`` when a file it names can't be uploaded.
    """
    temp_files: list[Path] = []
    action_upper = action.upper()
    if action_upper not in UPLOAD_ACTIONS:
        return params, temp_files

    converted = dict(params)
    try:
        for name, value in params.items():
            if not _holds_a_file(name):
                continue
            if isinstance(value, list):
                converted[name] = [
                    await _as_composio_file(item, f"{name}[{index}]", action_upper, workspace_id, temp_files)
                    for index, item in enumerate(value)
                ]
            elif isinstance(value, str):
                converted[name] = await _as_composio_file(value, name, action_upper, workspace_id, temp_files)
    except upload_spec.FileUploadFailed:
        remove_temp_files(temp_files)
        raise
    return converted, temp_files


def remove_temp_files(temp_files: List[Path]) -> None:
    """Delete the local copies an upload left behind."""
    for path in temp_files:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logger.warning("[FileUpload] Could not remove a temporary file", exc_info=True)


async def _as_composio_file(
    item: Any, label: str, action_upper: str, workspace_id: UUID, temp_files: List[Path],
) -> Any:
    """``item`` as the file Composio now holds, or as it is when it names no file."""
    reference = _reference_in(item)
    if reference is None:
        return item
    try:
        source: Union[str, Path] = reference
        if not reference.startswith(_URL_PREFIXES):
            source = await _workspace_copy(reference, workspace_id)
            temp_files.append(source)
        uploadable = await asyncio.to_thread(_upload, source, action_upper)
    except Exception as exc:
        logger.exception("[FileUpload] %s: %s could not be uploaded to Composio", action_upper, label)
        raise upload_spec.FileUploadFailed(f"{label} could not be uploaded to Composio: {exc}") from exc
    logger.info("[FileUpload] Resolved %s -> s3key=%s", label, uploadable.s3key)
    return uploadable.model_dump()


async def _workspace_copy(path: str, workspace_id: UUID) -> Path:
    """A temporary local copy of a workspace file."""
    from core.workspace_client import WorkspaceClient

    download = await WorkspaceClient(workspace_id).download_file(path)
    if not download.get("success"):
        raise upload_spec.FileUploadFailed(f"the workspace file {path} could not be read ({download.get('error')})")
    named = Path(path).suffix.lower()
    suffix = next((known for known in _FILE_EXTENSIONS if known == named), ".png")
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as copy:
        copy.write(download["content"])
    return Path(copy.name)


def _upload(source: Union[str, Path], action_upper: str) -> Any:
    """Hand one link or local file to Composio. Blocking (the SDK uploads): run it in a thread."""
    file_uploadable = upload_spec._file_uploadable_class()
    target = {
        "client": get_composio_client().composio.client,
        "tool": upload_spec.composio_tool_slug(action_upper),
        "toolkit": action_upper.split("_", 1)[0].lower(),
    }
    if isinstance(source, Path):
        return file_uploadable.from_path(file=source, sensitive_file_upload_protection=False, **target)
    return file_uploadable.from_url(url=source, **target)
