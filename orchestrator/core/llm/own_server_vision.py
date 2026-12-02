"""Whether a model on your own server reads images: its row says (PRD-285 §5.7).

A person adding a model to their own model server says whether it can read images: the row's
``supports_vision``. The attachment resolver (``modules.attachments.resolver``) used to decide by the
model's name (a list of prefixes, then the registry by name), so ``llava-13b`` on a server where it
cannot read images was sent images, and ``qwen3-vl-32b`` named its own way was refused them.

For a call to your own server the row for the server that receives it (``own_server_models
.row_for_call`` with the call's ``serving``) decides, and no row means no images (rule 1 refuses that
call anyway). Any other route is decided by name, as before.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from core.llm import own_server_models as own

logger = logging.getLogger(__name__)


def vision_on_own_server(db: Any, route: Any) -> Optional[bool]:
    """For a call to your own server (``route``, a ``core.llm.model_size.CallRoute``): does its row say the
    model reads images? None for any other route, or with no session: the caller decides as before."""
    if db is None or route is None or getattr(route, "provider", None) != own.OWN_SERVER:
        return None
    try:
        row = own.row_for_call(db, route.model, route.serving)
    except Exception:
        logger.exception("Could not read whether %s on your own model server reads images", route.model)
        return False
    return bool(getattr(row, "supports_vision", False)) if row is not None else False


__all__ = ["vision_on_own_server"]
