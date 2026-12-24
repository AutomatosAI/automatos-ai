"""Responses are compressed for a caller that says it reads gzip.

Lists of agents and tickets, analytics and the like are JSON, which shrinks a great deal.
Starlette's ``GZipMiddleware`` does the work: a body under ``MINIMUM_BYTES`` goes out as it is,
so does a partial (206) answer and one that already has a ``Content-Encoding``, and a large body
is compressed in a worker thread, off the event loop.

Some types are never touched. Starlette's own list has ``text/event-stream``, sound, video and the
common picture, font and archive types. ``UNCOMPRESSED_TYPES`` adds ``text/plain``, because the
chat and the rooms stream their tokens as it and each must reach the reader as it is sent, and the
downloads that are compressed files already.
"""
from __future__ import annotations

from typing import Any

from starlette.middleware.gzip import DEFAULT_EXCLUDED_CONTENT_TYPES, GZipMiddleware

MINIMUM_BYTES = 1024  # below this the saving is less than a network packet
COMPRESS_LEVEL = 5  # most of what the highest level, 9, saves, for much less processor time

_OFFICE = "application/vnd.openxmlformats-officedocument."
UNCOMPRESSED_TYPES = (
    *DEFAULT_EXCLUDED_CONTENT_TYPES,
    "text/plain",
    "application/pdf",
    "application/octet-stream",  # a file of no known type, a stored archive among them
    f"{_OFFICE}wordprocessingml.document",  # .docx, .xlsx and .pptx are zip files
    f"{_OFFICE}spreadsheetml.sheet",
    f"{_OFFICE}presentationml.presentation",
    "application/epub+zip",
    "application/x-zip-compressed",
    "application/x-7z-compressed",
    "application/x-bzip2",
    "application/x-xz",
    "application/zstd",
    "application/vnd.rar",
    "application/x-rar-compressed",
    "application/x-git-upload-pack-result",  # a git packfile
)


def add_compression(app: Any) -> None:
    """Compress ``app``'s responses. Add it inside anything that splits a body into chunks: a
    body that arrives whole keeps its ``Content-Length`` and is left alone when it is small."""
    app.add_middleware(
        GZipMiddleware, minimum_size=MINIMUM_BYTES, compresslevel=COMPRESS_LEVEL,
        exclude_content_types=UNCOMPRESSED_TYPES,
    )


__all__ = ["COMPRESS_LEVEL", "MINIMUM_BYTES", "UNCOMPRESSED_TYPES", "add_compression"]
