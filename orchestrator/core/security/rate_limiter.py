"""
Per-workspace rate limiting for security-sensitive operations — PRD-70 FIX-07.

Uses Redis sliding window counters keyed by (workspace_id[, subject_id], operation).
Endpoints call ``check_rate_limit()`` and raise 429 if exceeded. A refused request does not
count: a caller that keeps trying is let in again once its allowed requests have aged out.

Subject scope: pass an optional ``subject_id`` (typically the calling agent
id) to give each subject its own bucket. Without this, every agent in a
workspace shares one bucket — a single chatty Auto session can starve
mission tasks of platform_write headroom.

Usage::

    from core.security.rate_limiter import check_rate_limit

    # Workspace-scoped (default, legacy behaviour):
    await check_rate_limit(workspace_id, "git_clone", max_requests=5, window_seconds=3600)

    # Per-agent-scoped (preferred for in-chat platform tool calls):
    await check_rate_limit(workspace_id, "platform_write", subject_id=str(agent_id))
"""

import logging
import time
from typing import Any, NoReturn, Optional
from uuid import uuid4

from fastapi import HTTPException

from config import config

logger = logging.getLogger(__name__)


# Default limits per operation. Overridable via env vars
# RATE_LIMIT_<OPERATION>_MAX and RATE_LIMIT_<OPERATION>_WINDOW_SECONDS,
# resolved through config.rate_limit_for (PRD-142 W3-S5 / G7).
DEFAULT_LIMITS: dict[str, tuple[int, int]] = {
    # (max_requests, window_seconds)
    "git_clone":       config.rate_limit_for("git_clone", 5, 3600),         # 5 per hour
    "nl2sql_query":    config.rate_limit_for("nl2sql_query", 30, 60),       # 30 per minute
    "admin_action":    config.rate_limit_for("admin_action", 20, 60),       # 20 per minute
    "skill_import":    config.rate_limit_for("skill_import", 3, 3600),      # 3 per hour
    "plugin_import":   config.rate_limit_for("plugin_import", 3, 3600),     # 3 per hour
    # Bumped from 10/min → 60/min and now scopes per-agent when caller
    # supplies subject_id. A long working chat that touches many agents
    # (job_title / team / description updates etc.) no longer starves
    # itself or mission tasks running in parallel.
    "platform_write":  config.rate_limit_for("platform_write", 60, 60),     # 60 write/destructive actions per minute, per subject
    # #848: guessing a pairing code (8 characters, 10 minutes) once session mode is reachable
    # beyond loopback, e.g. through a cluster's ingress. One bucket for local; per client IP on multi-tenant.
    "cli_host_pair":    config.rate_limit_for("cli_host_pair", 10, 600),    # 10 pairing attempts per 10 minutes
    "cli_host_pair_ip": config.rate_limit_for("cli_host_pair_ip", 10, 600), # 10 pairing attempts per IP per 10 minutes
    # PRD-266 K13: the public POST /api/v1/mobile/pair, one bucket per client IP (an IPv6 /64),
    # counted off the event loop by api/mobile_devices.py through RateLimitStore (the provenance
    # pattern). Per IP only: an instance-wide bucket would let one caller block pairing for everyone.
    "mobile_pair_ip":  config.rate_limit_for("mobile_pair_ip", 10, 600),    # 10 pairing attempts per IP per 10 minutes
    # PRD-266 W2 review: POST /api/v1/mobile/devices, one bucket per client IP (an IPv6 /64), the same
    # way as mobile_pair_ip. Each registration can add a push target: a script cannot add thousands.
    "mobile_devices_ip": config.rate_limit_for("mobile_devices_ip", 30, 600),  # 30 registrations per IP per 10 minutes
    # PRD-277 US-601: POST /api/v1/mobile/pairing-codes where codes are a person's own (enterprise), one
    # bucket per person, the mobile_pair_ip way. A person pairing a phone needs one or two codes; a loop
    # gets ten codes, each replacing the last.
    "mobile_codes_person": config.rate_limit_for("mobile_codes_person", 10, 600),  # 10 per person per 10 minutes
    # PRD-268 US-C18: POST /api/readiness/check ("Check again"), one bucket per workspace, counted off
    # the event loop by api/readiness.py through RateLimitStore. GET /api/readiness answers the last
    # check while it is younger than this window.
    "readiness_check": config.rate_limit_for("readiness_check", 3, 60),     # 3 checks per workspace per minute
    # PRD-293 US-107: POST /api/heartbeat/orchestrator/run (Run now), one bucket per workspace, counted off
    # the event loop by api/heartbeat.py through RateLimitStore. Each run spends the workspace's model
    # budget, so it has a bucket of its own rather than a share of admin_action.
    "heartbeat_run_now": config.rate_limit_for("heartbeat_run_now", 3, 300),  # 3 runs per workspace per 5 minutes
    # PRD-277 US-402: the public GET /api/v1/auth/oidc/start and /callback, one bucket each per client
    # IP (an IPv6 /64), counted off the event loop by api/auth_oidc.py the mobile_pair_ip way. Room for
    # an office behind one address signing in at nine; a script cannot fill the sign-in table.
    "oidc_start_ip":    config.rate_limit_for("oidc_start_ip", 300, 600),    # 300 sign-ins started per IP per 10 minutes
    "oidc_callback_ip": config.rate_limit_for("oidc_callback_ip", 300, 600), # 300 callbacks per IP per 10 minutes
    # PRD-277 US-603: the confirmation page's routes (GET /api/v1/auth/oidc/phone/waiting, POST .../continue
    # and .../cancel), one bucket per client IP, counted by api/auth_oidc.py as the callback is. A phone's
    # sign-in makes two calls (the page's read, then Continue or Cancel) per callback: twice its room.
    "oidc_phone_confirm_ip": config.rate_limit_for("oidc_phone_confirm_ip", 600, 600),  # 600 per IP per 10 minutes
    # PRD-277 US-603: the public POST /api/v1/mobile/sign-in/exchange, one bucket per client IP, counted by
    # api/mobile_devices.py as /pair is, in a bucket of its own. One exchange follows each callback a person
    # confirmed, so it has the callback's room: an office behind one address signs its phones in at nine.
    # A caller sending junk gets 300 tries in ten minutes at a 256-bit code that lives sixty seconds.
    "phone_sign_in_exchange_ip": config.rate_limit_for("phone_sign_in_exchange_ip", 300, 600),  # 300 per IP per 10 min
}


def _get_redis():
    """Lazy import to avoid circular deps and missing redis in test."""
    try:
        from core.redis import get_redis_client
        client = get_redis_client()
        if client is None:
            return None
        return client.get_redis()
    except Exception:
        return None


def _count_request(redis: Any, key: str, member: str, now: float, window: int) -> int:
    """Put this request in the window; returns how many were in it before."""
    pipe = redis.pipeline()
    # Remove expired entries
    pipe.zremrangebyscore(key, 0, now - window)
    # Count current window
    pipe.zcard(key)
    # Add current request
    pipe.zadd(key, {member: now})
    # Set TTL so keys auto-expire
    pipe.expire(key, window + 10)
    return pipe.execute()[1]


def _take_back(redis: Any, key: str, member: str) -> None:
    """Take a refused request out of the window. When that fails it is refused all the same, and
    only counts until it ages out."""
    try:
        redis.zrem(key, member)
    except Exception:  # noqa: BLE001 — logged; the caller raises the 429 either way
        logger.exception("Rate limit: a refused request stays counted in %s", key)


def _refuse(operation: str, who: str, count: int, limit: int, window: int) -> NoReturn:
    """Log the refusal and raise the 429."""
    logger.warning(
        "Rate limit exceeded: %s operation=%s count=%d limit=%d window=%ds",
        who, operation, count, limit, window,
    )
    raise HTTPException(
        status_code=429,
        detail=f"Rate limit exceeded for {operation}. "
               f"Max {limit} requests per {window}s.",
        headers={"Retry-After": str(window)},
    )


async def check_rate_limit(
    workspace_id: str,
    operation: str,
    max_requests: Optional[int] = None,
    window_seconds: Optional[int] = None,
    subject_id: Optional[str] = None,
) -> None:
    """Check and increment rate limit counter. Raises HTTPException(429) if exceeded.

    Falls back to no-op if Redis is unavailable (fail-open for availability).

    ``subject_id`` (e.g. agent id) gives each subject its own bucket within
    the workspace. Without it, all callers in the workspace share one bucket.
    """
    defaults = DEFAULT_LIMITS.get(operation, (60, 60))
    limit = max_requests or defaults[0]
    window = window_seconds or defaults[1]

    redis = _get_redis()
    if redis is None:
        logger.debug("Redis unavailable — rate limit check skipped for %s", operation)
        return

    key_suffix = f"{workspace_id}:{subject_id}" if subject_id else workspace_id
    key = f"ratelimit:{operation}:{key_suffix}"
    now = time.time()
    member = f"{now}:{uuid4().hex}"  # two requests at the same instant are two entries

    try:
        current_count = _count_request(redis, key, member, now, window)
        if current_count >= limit:
            _take_back(redis, key, member)
            who = f"workspace={workspace_id}" + (f" subject={subject_id}" if subject_id else "")
            _refuse(operation, who, current_count, limit, window)
    except HTTPException:
        raise
    except Exception as e:
        # Fail open — don't block requests if Redis has issues
        logger.warning("Rate limit check failed (fail-open): %s", e)
