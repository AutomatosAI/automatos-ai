"""PRD-268 §6.11.3, PRD-299 Wave 4 — the workspace's one allowance of readiness checks run now.

"Check again" in Studio (``POST /api/readiness/check``) and ``platform_get_readiness`` with ``check_now``
spend the same allowance: ``readiness_check`` in ``DEFAULT_LIMITS``, counted per workspace in the shared Redis
window by ``RateLimitStore`` under one name, so a check from either side counts against the other. Redis
unreachable lets the check through and logs an ERROR naming this limiter (``RateLimitStore.check``).
"""
from __future__ import annotations

from typing import Any, Optional

from api.widgets.rate_limit import RateLimitStore
from core.security.rate_limiter import DEFAULT_LIMITS
from services.readiness.service import CHECK_OPERATION

RATE_LIMITER_LABEL = "readiness check rate limiter"

# Module-level so a test can hand it a fake Redis (RateLimitStore's redis_factory seam).
store = RateLimitStore()


def spend_a_check(workspace_id: Any, limiter: Optional[RateLimitStore] = None) -> Optional[int]:
    """Count one check of ``workspace_id`` now: None when it may run (and it is counted), else the seconds
    until the workspace's window lets another check run. ``limiter`` is the store to count in (the route
    passes its own); this module's ``store`` otherwise."""
    limit, window = DEFAULT_LIMITS[CHECK_OPERATION]
    allowed, _limit, _remaining, reset_seconds = (limiter or store).check(
        f"{CHECK_OPERATION}:{workspace_id}", limit, window, label=RATE_LIMITER_LABEL,
    )
    return None if allowed else int(reset_seconds)


__all__ = ["RATE_LIMITER_LABEL", "spend_a_check", "store"]
