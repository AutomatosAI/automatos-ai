"""The two request limits a minute, read on every request (PRD-293 US-202, D25).

* **Requests a minute from one address** (``api_rate_limiting.requests_per_minute``, environment
  twin ``APP_RATE_LIMIT_PER_MINUTE``): slowapi's limit on every route (``core.auth.app_rate_limit``),
  and the per-address limit the routes a server key reaches give their other callers
  (``core.auth.server_key_ip_limit``). It applies while the policy plane is on, as it always has,
  and on any install once a value is set on the Limits screen. With the plane off and nothing set
  there, no request is limited.
* **Requests a minute for one server key** (``api_rate_limiting.server_key_requests_per_minute``,
  twin ``SERVER_KEY_REQUESTS_PER_MINUTE``): the ceiling every server key meets
  (``services.key_limits``); a key's own limit can only lower it.

Both are read through the settings resolver (a value set on the screen, then the environment, then
the default; PRD-293 D24), so a saved value applies within the resolver's cache time, without a
restart.

A value below ``MIN_REQUESTS_PER_MINUTE`` is refused where it is saved (``floor_refusal``), and one
stored anyway is read as the floor. The environment's value is applied as it is, as before.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

CATEGORY = "api_rate_limiting"
REQUESTS_KEY = "requests_per_minute"
SERVER_KEY_REQUESTS_KEY = "server_key_requests_per_minute"

# The lowest value the screen may set for either limit. slowapi counts each route on its own, and the
# web app's fastest poll reads one route every 2 seconds (a Mission's live progress): 30 a minute
# from one open page. Below that, the page an operator would open to raise the limit again is
# refused by its own polling. The health checks need far less: Docker's check and the liveness
# watchdog each call /health every 30 seconds. One floor holds for both limits.
MIN_REQUESTS_PER_MINUTE = 30
BELOW_FLOOR = (
    "Choose at least {floor} requests a minute. A lower limit would refuse the requests "
    "the app's own pages make."
)
NOT_A_WHOLE_NUMBER = "Requests a minute must be a whole number."


def _whole_number(value: Any) -> Optional[int]:
    """``value`` as a whole number, or None when it is missing, empty or not one."""
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return int(number) if number.is_integer() else None


def floor_refusal(value: Any) -> Optional[str]:
    """The sentence a save of ``value`` to either limit is refused with, or None when it may be saved."""
    count = _whole_number(value)
    if count is None:
        return NOT_A_WHOLE_NUMBER
    if count < MIN_REQUESTS_PER_MINUTE:
        return BELOW_FLOOR.format(floor=MIN_REQUESTS_PER_MINUTE)
    return None


def _per_minute(key: str, configured: int) -> int:
    """The limit in force for ``key``: the resolver's value, a value set here never under the floor.

    ``configured`` is the config attribute, which holds the environment's value or the default, so it
    is both the resolver's environment value and its default.
    """
    from core.settings_register import resolver

    count = _whole_number(resolver.setting_value(CATEGORY, key, configured, configured))
    if count is None:
        return configured
    if count < MIN_REQUESTS_PER_MINUTE and resolver.source_of(CATEGORY, key) == resolver.SOURCE_HERE:
        logger.warning("[limits] %s.%s holds %d, under the floor; %d applies",
                       CATEGORY, key, count, MIN_REQUESTS_PER_MINUTE)
        return MIN_REQUESTS_PER_MINUTE
    return count


def requests_per_minute() -> int:
    """Requests a minute from one address, on each route."""
    from config import config

    return _per_minute(REQUESTS_KEY, int(config.APP_RATE_LIMIT_PER_MINUTE))


def server_key_requests_per_minute() -> int:
    """Requests a minute any one server key may make on the routes named for it."""
    from config import config

    return _per_minute(SERVER_KEY_REQUESTS_KEY, int(config.SERVER_KEY_REQUESTS_PER_MINUTE))


def plane_on() -> bool:
    """Whether the policy plane is on (any stage but off)."""
    from config import config

    return bool(getattr(config, "POLICY_PLANE_ENABLED", False))


def limit_applies() -> bool:
    """Whether requests a minute from one address are limited now: while the policy plane is on, or
    once a value is set on the screen."""
    if plane_on():
        return True
    from core.settings_register import resolver

    return resolver.source_of(CATEGORY, REQUESTS_KEY) == resolver.SOURCE_HERE
