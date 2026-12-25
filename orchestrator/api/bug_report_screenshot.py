"""The screenshot a person pastes into a bug report, attached to the Jira issue it became.

The issue is created first and never waits on its picture: a screenshot that cannot be
read or sent leaves the report filed, and the answer says it is missing.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import logging
import tempfile
from pathlib import Path
from typing import Any, NamedTuple, Optional
from uuid import UUID

logger = logging.getLogger(__name__)

ATTACH_ACTION = "JIRA_ADD_ATTACHMENT"
FILE_PARAM = "file_to_upload"
MAX_SCREENSHOT_BYTES = 5 * 1024 * 1024  # the paste box's own limit
_MAX_BASE64_CHARS = 4 * (MAX_SCREENSHOT_BYTES // 3 + 1)


class Screenshot(NamedTuple):
    file_name: str
    content: bytes


def _extension(content: bytes) -> Optional[str]:
    """The picture's file extension by its first bytes; None for anything that is not one."""
    if content.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if content.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if content.startswith((b"GIF87a", b"GIF89a")):
        return "gif"
    if content[:4] == b"RIFF" and content[8:12] == b"WEBP":
        return "webp"
    return None


def read_screenshot(pasted: str) -> Optional[Screenshot]:
    """The pasted picture (a ``data:`` URL, or its base64 alone); None when it is not one we attach."""
    encoded = pasted.partition(",")[2] if pasted.startswith("data:") else pasted
    if len(encoded) > _MAX_BASE64_CHARS:
        return None
    try:
        content = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        return None
    extension = _extension(content)
    if extension is None or len(content) > MAX_SCREENSHOT_BYTES:
        return None
    return Screenshot(f"screenshot.{extension}", content)


async def attach_screenshot(executor: Any, workspace_id: UUID, issue_key: Optional[str], pasted: str) -> bool:
    """Attach the pasted picture to ``issue_key``; False, with the reason logged, when it could not be."""
    screenshot = read_screenshot(pasted)
    if screenshot is None or not issue_key:
        logger.warning("Bug report %s: the screenshot was not a picture that can be attached", issue_key)
        return False
    try:
        with tempfile.TemporaryDirectory(prefix="bug_report_") as folder:
            path = Path(folder) / screenshot.file_name
            await asyncio.to_thread(path.write_bytes, screenshot.content)
            result = await executor.execute_with_uploads(
                ATTACH_ACTION,
                {"issue_key": issue_key, FILE_PARAM: path},
                agent_id=0,
                workspace_id=workspace_id,
                app_name="JIRA",
                upload_params=(FILE_PARAM,),
            )
    except Exception:  # the report is already filed: only its picture is missing
        logger.exception("Bug report %s: attaching the screenshot failed", issue_key)
        return False
    if not result.get("success"):
        logger.error("Bug report %s: attaching the screenshot failed: %s", issue_key, result.get("error"))
        return False
    return True
