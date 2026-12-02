"""The context window of a named Azure deployment, for the context guard (PRD-287 US-204).

``core.context_guard.get_context_window`` asks here first on a provider whose model names are the
customer's own, other than your own model server (Azure): the window of the row
``own_server_models.deployment_row`` picks (the deployment the calling workspace named, only for a call
on its own key; then the install's row of that name). None (another provider, no such row, a row of no
stated size, or a failed read) leaves the answer to the context guard's read by name.

The answer is kept in the context guard's window cache (F105: ``CONTEXT_WINDOW_CACHE_TTL_SECONDS``) per
provider, workspace, own key and name, as an ``own_server`` window is, so a turn does not read the
database for it each time. A failed read is never kept. Naming, changing or removing a deployment drops
what is kept for it (:func:`forget_deployment_window`).
"""
from __future__ import annotations

import logging
from typing import Any, List, Optional

logger = logging.getLogger(__name__)

NO_WINDOW = 0  # kept for "no row, or no stated size": the read by name answers
KEY_SEPARATOR = "\x00"  # never in a model name, so a deployment's key never meets a name's
OWN_KEY_STATES = (True, False, None)  # told on its own key, told not, not told


def _positive(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def window_key(slug: str, workspace_id: Any, own_key: Optional[bool], model_name: str) -> str:
    """The cache key of a deployment's window for one workspace, one own-key state and one name."""
    return KEY_SEPARATOR.join(("deployment", slug, str(workspace_id or ""), repr(own_key), model_name))


def _read_window(db_session: Any, model_name: str, workspace_id: Any, slug: str,
                 own_key: Optional[bool]) -> Optional[int]:
    """The row's window, ``NO_WINDOW`` when there is none; None when the read failed (logged)."""
    from core.llm import own_server_models as own

    try:
        row = own.deployment_row(db_session, model_name, workspace_id, slug, own_key)
    except Exception:  # noqa: BLE001 — logged; the read by name, else the default, answers
        logger.exception("[ContextGuard] the deployment row of %s is unreadable; reading by name", model_name)
        return None
    return _positive(getattr(row, "context_window", None)) or NO_WINDOW


def deployment_window(db_session: Any, model_name: str, provider: Any, workspace_id: Any,
                      own_key: Optional[bool] = None) -> Optional[int]:
    """The window of the row a call for ``model_name`` on ``provider`` is sized by, or None.

    ``own_key`` is whether the call runs on the workspace's own key (a built call's ``is_byok``); None
    when the caller does not know, and the resolver's first tier answers (``own_server_models.on_own_key``).
    A failed read is logged and answers None."""
    from core import context_guard as cg
    from core.llm import own_server_models as own
    from core.llm.model_size import provider_slug
    from core.llm.providers import model_is_deployment_name

    slug = provider_slug(provider)
    if not db_session or slug == own.OWN_SERVER or not model_is_deployment_name(slug):
        return None
    key = window_key(slug, workspace_id, own_key, model_name)
    kept = cg._kept_context_window(key)
    if kept is None:
        kept = _read_window(db_session, model_name, workspace_id, slug, own_key)
        if kept is None:
            return None
        cg._keep_context_window(key, kept)
    return kept or None


def forget_deployment_window(workspace_id: Any, provider: str, model_name: str) -> None:
    """Drop what is kept for ``model_name`` on ``provider`` for ``workspace_id`` (named, changed, removed)."""
    from core import context_guard as cg
    from core.llm.model_size import provider_slug

    slug = provider_slug(provider) or provider
    keys: List[str] = [window_key(slug, workspace_id, state, model_name) for state in OWN_KEY_STATES]
    with cg._context_window_lock:
        for key in keys:
            cg._context_windows.pop(key, None)


__all__ = ["NO_WINDOW", "deployment_window", "forget_deployment_window", "window_key"]
