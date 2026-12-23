"""PRD-293 US-409 (D22): Settings → Webhooks → Replace address.

* ``GET /api/workspaces/current/webhook-address/replace-preview``: what Replace will do, changing nothing:
  each connected channel that receives at the workspace's address, whether Automatos gives its platform the
  new address itself (``re_registers``) and, when not, what the person does (``step``); any other holder the
  workspace's settings name (``elsewhere``); and what Automatos cannot know of (``outside``).
* ``POST /api/workspaces/current/webhook-address/replace``: a new key, saved; the old address stops working
  at once. Then each channel, one by one: ``re_registered``, ``must_reconnect`` or ``failed``, each with one
  sentence. A failed channel does not undo the replace. The answer carries the new address once, as
  ``GET /api/workspaces/current`` gives it (``webhook_url`` and ``webhook_key``, to the people shown the
  address). One audit record per replace, with no address and no key.

Both are for the people who may change the workspace's settings and are shown its address
(``workspace:manage``: owners and admins; never a key that is not a person), scoped to the caller's
workspace, plain ``def`` routes. Replace also needs a fresh sign-in (``require_step_up``, as creating and
revoking a key do): it passes on the local edition, asks a hosted person to confirm it's them, and refuses a
caller that is not a person. Replace is limited per workspace (``REPLACE_LIMIT`` in
``REPLACE_WINDOW_SECONDS``), counted in the shared Redis window by ``RateLimitStore`` (the
``api/readiness.py`` pattern; Redis unreachable lets it through and logs an ERROR naming this limiter).
The logic is ``services.workspace_webhook_address``.
"""
from __future__ import annotations

from typing import Any, Dict

import anyio
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from api.widgets.rate_limit import RateLimitStore
from config import config
from core.auth.dependencies import RequestContext
from core.auth.hybrid import get_request_context_hybrid
from core.auth.step_up import require_step_up
from core.auth.workspace_permission import may_see_webhook_address, require_workspace_permission
from core.database.database import get_db
from services import workspace_webhook_address as webhook_address
from services.workspace_view import webhook_fields

router = APIRouter(prefix="/api/workspaces/current/webhook-address", tags=["workspaces"])

MANAGE_PERMISSION = "workspace:manage"
REPLACE_LIMIT = 5                 # replaces per workspace ...
REPLACE_WINDOW_SECONDS = 3600     # ... in an hour
RATE_OPERATION = "webhook_address_replace"
RATE_LIMITER_LABEL = "webhook address replace rate limiter"
HTTP_NOT_FOUND, HTTP_TOO_MANY_REQUESTS, HTTP_SERVER_ERROR = 404, 429, 500
LIMITED_MESSAGE = (f"The address can be replaced {REPLACE_LIMIT} times an hour in a workspace. "
                   "Try again later.")
NOT_SAVED_MESSAGE = "The address could not be replaced. Nothing was changed."
NO_WORKSPACE_MESSAGE = "Workspace not found"

# Module-level so a test can hand it a fake Redis (RateLimitStore's redis_factory seam).
_rate_store = RateLimitStore()

_MANAGE = Depends(require_workspace_permission(MANAGE_PERMISSION))
# A fresh sign-in on Replace, as on creating and revoking credentials (api/api_keys.py, api/auth_sessions.py).
STEP_UP = require_step_up(config.STEP_UP_MAX_AGE_MINUTES)
_STEP_UP = Depends(STEP_UP)


def _limit(workspace_id: Any) -> None:
    """429 with ``Retry-After`` once the workspace has used its replaces in the window."""
    allowed, _limit_count, _remaining, reset_seconds = _rate_store.check(
        f"{RATE_OPERATION}:{workspace_id}", REPLACE_LIMIT, REPLACE_WINDOW_SECONDS, label=RATE_LIMITER_LABEL,
    )
    if not allowed:
        raise HTTPException(HTTP_TOO_MANY_REQUESTS, LIMITED_MESSAGE, headers={"Retry-After": str(reset_seconds)})


@router.get("/replace-preview", dependencies=[_MANAGE])
def preview_webhook_address_replace(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """What Replace will do; nothing is changed."""
    return webhook_address.preview(db, ctx.workspace_id)


@router.post("/replace", dependencies=[_MANAGE, _STEP_UP])
def replace_webhook_address(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Replace the workspace's webhook address and give each connected channel the new one where it can.

    Needs a fresh sign-in, as creating or revoking a key does (``STEP_UP``). The rate limit lets a replace
    through when Redis is unreachable, on purpose: Replace is what a person does when an address has leaked.
    Everything the answer needs is read before the new key is saved, so a saved replace always answers.
    """
    _limit(ctx.workspace_id)
    address_shown = may_see_webhook_address(db, ctx)
    try:
        new_key, outcomes = webhook_address.replace(db, ctx, anyio.from_thread.run)
    except LookupError:
        raise HTTPException(HTTP_NOT_FOUND, NO_WORKSPACE_MESSAGE) from None
    except webhook_address.AddressNotSaved:
        raise HTTPException(HTTP_SERVER_ERROR, NOT_SAVED_MESSAGE) from None
    return {"channels": outcomes, **webhook_fields(new_key, address_shown)}
