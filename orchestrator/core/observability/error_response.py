"""What a 500 says, and the request id it may repeat.

``core.middleware.unhandled_errors`` answers an unhandled exception with these; the request's id is
cleaned by the same ``safe_request_id`` wherever one is read from a header.
"""

from __future__ import annotations

import re

INTERNAL_ERROR_DETAIL = "Internal server error"

# A request id is client-supplied; keep only what a correlation id needs so a
# crafted header cannot forge log lines (CRLF) or bloat the response.
_REQUEST_ID_RE = re.compile(r"[^A-Za-z0-9._:-]")
MAX_REQUEST_ID_LEN = 128


def safe_request_id(raw: str | None) -> str:
    return _REQUEST_ID_RE.sub("", raw or "")[:MAX_REQUEST_ID_LEN]


__all__ = ["INTERNAL_ERROR_DETAIL", "MAX_REQUEST_ID_LEN", "safe_request_id"]
