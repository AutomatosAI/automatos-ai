"""Keys kept to the install (PRD-287 §4.1, D14): the refusal the key routes give.

With ``WORKSPACE_KEYS_ALLOWED`` off a workspace may not save a model key of its own or test one it saved
earlier (``POST /api/keys``, ``POST /api/keys/{id}/test``); a key saved earlier is kept, never deleted,
and never used (``key_resolver.own_keys_readable``). Switching a "use my key" switch on is refused by the
one rule both its doors ask, ``model_policy_install.byok_override_refusal``.
"""
from __future__ import annotations

from fastapi import HTTPException

from core.llm import providers as registry

# The same status an install lock's refusal of a key gives (``user_api_keys._enforce_install_provider``).
KEYS_KEPT_STATUS = 422


def refuse_when_keys_kept_to_install() -> None:
    """Raise 422 with ``WORKSPACE_KEYS_REFUSED`` when the install keeps keys to itself; else nothing."""
    if not registry.workspace_keys_allowed():
        raise HTTPException(status_code=KEYS_KEPT_STATUS, detail=registry.WORKSPACE_KEYS_REFUSED)
