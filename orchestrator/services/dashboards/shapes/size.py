"""PRD-300: how large shaped data is, measured one way for every shape. Pure.

Shaped data is stored as canonical JSON (sorted keys, no spaces, UTF-8) and is at most ``SHAPED_MAX_BYTES``.
``apply.apply_shape`` refuses data over it; a ``pairs`` shape (more chart kinds, 14 Dec 2026) keeps instead the
points that fit, measured by the same ``shaped_size``.
"""
from __future__ import annotations

import json
from typing import Any

from services.dashboards.shapes.errors import ShapeRefused

SHAPED_MAX_BYTES = 64 * 1024
NOT_JSON = "The shaped data holds a value that JSON cannot carry: point the shape at plain text and numbers."


def shaped_size(value: Any) -> int:
    """``value`` as canonical JSON, in UTF-8 bytes. ``ShapeRefused`` when JSON cannot carry it."""
    try:
        text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ShapeRefused(NOT_JSON) from error
    return len(text.encode("utf-8"))


__all__ = ["NOT_JSON", "SHAPED_MAX_BYTES", "shaped_size"]
