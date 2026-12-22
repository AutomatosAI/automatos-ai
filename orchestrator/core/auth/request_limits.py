"""The two request limits a minute, read on every request (PRD-293 US-202, D25).

* **Requests a minute from one address** (``api_rate_limiting.requests_per_minute``, environment
  twin ``APP_RATE_LIMIT_PER_MINUTE``): slowapi's limit on every route (``core.auth.app_rate_limit``),
  and the per-address limit the routes a server key reaches give their other callers
  (``core.auth.server_key_ip_limit``). It applies while the policy plane enforces (its
  ``destructive`` and ``on`` stages), and on any install once a value is set on the Limits screen.
  With the plane off or only watching (``shadow``) and nothing set there, no request is limited.
* **Requests a minute for one server key** (``api_rate_limiting.server_key_requests_per_minute``,
  twin ``SERVER_KEY_REQUESTS_PER_MINUTE``): the ceiling every server key meets
  (``services.key_limits``); a key's own limit can only lower it.

Both follow the settings resolver's order (a value set on the screen, then the environment, then
the default; PRD-293 D24), from memory: they are read in async middleware on the event loop, where
a database read would block every request. Their rows are read off the loop, every
``request_limit_sync.REFRESH_SECONDS`` (``core.auth.request_limit_sync``), and kept here
(``keep_limit_rows``); every reader below answers from the rows kept, so a saved value applies
within that time, without a restart. Until a first read succeeds no row is kept, and each limit
answers as a failed read does: the environment's value or the default, and a limit nobody set on
the screen does not apply.

A value below ``MIN_REQUESTS_PER_MINUTE`` is refused where it is saved (``floor_refusal``), and one
stored anyway is read as the floor. The environment's value is applied as it is, as before.
"""
from __future__ import annotations

import logging
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional

if TYPE_CHECKING:  # the resolver is imported where it is used: core.settings_register imports this module
    from core.settings_register.resolver import StoredRow

logger = logging.getLogger(__name__)

CATEGORY = "api_rate_limiting"
REQUESTS_KEY = "requests_per_minute"
SERVER_KEY_REQUESTS_KEY = "server_key_requests_per_minute"
LIMIT_KEYS = (REQUESTS_KEY, SERVER_KEY_REQUESTS_KEY)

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


class _KeptRows:
    """The limits' rows as last read off the event loop, by key: a read-only mapping, replaced whole."""

    def __init__(self) -> None:
        self._rows: Mapping[str, "StoredRow"] = MappingProxyType({})

    def get(self, key: str) -> Optional["StoredRow"]:
        return self._rows.get(key)

    def replace(self, rows: Mapping[str, "StoredRow"]) -> None:
        self._rows = MappingProxyType(dict(rows))


_kept = _KeptRows()


def read_limit_rows() -> Dict[str, "StoredRow"]:
    """Both limits' rows, read now from the database, by key. Raises what the read raises. Call it off the
    event loop (``core.auth.request_limit_sync``)."""
    from core.settings_register import resolver

    return {key: resolver.read_row(CATEGORY, key) for key in LIMIT_KEYS}


def keep_limit_rows(rows: Mapping[str, "StoredRow"]) -> None:
    """Keep ``rows`` (by key, as ``read_limit_rows`` answers them) as the rows every reader here answers from;
    an empty mapping keeps none."""
    _kept.replace(rows)


def _row(key: str) -> Optional["StoredRow"]:
    """The kept row of ``key``; None until a read of it succeeded."""
    return _kept.get(key)


def _per_minute(key: str, configured: int) -> int:
    """The limit in force for ``key``, from its kept row in the resolver's order: a value set here never
    under the floor. No database read.

    ``configured`` is the config attribute, which holds the environment's value or the default, so it
    is both the resolver's environment value and its default.
    """
    from core.settings_register import resolver

    row = _row(key)
    count = _whole_number(resolver.value_of_row(CATEGORY, key, row, configured, configured))
    if count is None:
        return configured
    if count < MIN_REQUESTS_PER_MINUTE and resolver.source_of_stored(CATEGORY, key, row) == resolver.SOURCE_HERE:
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


def plane_enforces() -> bool:
    """Whether the policy plane enforces. Its ``shadow`` stage only watches, so it limits no request."""
    from modules.policy.flag import enforcement_active

    return enforcement_active()


def limit_applies() -> bool:
    """Whether requests a minute from one address are limited now: while the policy plane enforces, or
    once a value is set on the screen (its kept row; no database read)."""
    if plane_enforces():
        return True
    from core.settings_register import resolver

    return resolver.source_of_stored(CATEGORY, REQUESTS_KEY, _row(REQUESTS_KEY)) == resolver.SOURCE_HERE
