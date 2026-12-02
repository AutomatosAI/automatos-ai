"""The context window of a named Azure deployment, for the context guard (PRD-287 US-204).

``core.context_guard.get_context_window`` asks here first on a provider whose model names are the
customer's own, other than your own model server (Azure): the window of the row
``own_server_models.deployment_row`` picks, which is the deployment the calling workspace named only for
a call on its own key. None (another provider, no such row, a row of no stated size, or a failed read)
leaves the answer to the context guard's read by name.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


def _positive(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def deployment_window(db_session: Any, model_name: str, provider: Any, workspace_id: Any,
                      own_key: Optional[bool] = None) -> Optional[int]:
    """The window of the row a call for ``model_name`` on ``provider`` is sized by, or None.

    ``own_key`` is whether the call runs on the workspace's own key (a built call's ``is_byok``); None
    when the caller does not know, and the resolver's first tier answers (``own_server_models.on_own_key``).
    A failed read is logged and answers None."""
    from core.llm import own_server_models as own
    from core.llm.model_size import provider_slug
    from core.llm.providers import model_is_deployment_name

    slug = provider_slug(provider)
    if not db_session or slug == own.OWN_SERVER or not model_is_deployment_name(slug):
        return None
    try:
        row = own.deployment_row(db_session, model_name, workspace_id, slug, own_key)
    except Exception:  # noqa: BLE001 — logged; the read by name, else the default, answers
        logger.exception("[ContextGuard] the deployment row of %s is unreadable; reading by name", model_name)
        return None
    return _positive(getattr(row, "context_window", None))


__all__ = ["deployment_window"]
