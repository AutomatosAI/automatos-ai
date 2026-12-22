"""PRD-299 wave 3: ``platform_get_auto_reporting_prefs`` as a server key holding settings:read reads it.

``workspace.settings.auto_reporting`` is a JSON object that every write merges into
(``core.services.auto_reporting.update_auto_reporting_settings`` stores whatever names and values it is
given), so a stored setting may hold names beside the ones its shape documents, and values the shape does not
name. A key reads the documented shape alone, as the top of ``core/services/auto_reporting.py`` writes it down:

- ``enabled``, ``primary_channel``, ``fallback_channel``, ``digest_frequency`` and ``digest_time``, each a
  single value;
- ``quiet_hours``: its ``enabled``, ``start``, ``end`` and ``timezone``;
- ``routes``: each event type's destination, where the destination is one the shape names (a channel or
  destination the dispatcher delivers to, or ``primary`` / ``fallback``).

Each of these values is given only when it is one the platform documents, and as ``None`` otherwise. Every name
has its check (``VALUE_CHECKS``, ``QUIET_HOURS_CHECKS``), and a name with none is given as ``None``:

- ``enabled``, at both levels, is true or false;
- a channel is one the dispatcher delivers to (``core.services.auto_reporting._VALID_CHANNELS``); the fallback
  channel may also be unset;
- the digest's frequency is one ``platform_update_auto_reporting_prefs`` takes (its ``digest_frequency``
  values, ``actions_auto_reporting``);
- a time (the digest's, the quiet hours' start and end) is HH:MM on the 24-hour clock (``CLOCK``);
- the quiet hours' time zone is an IANA zone name zoneinfo knows.

A name stored beside these, at any level, is not given, and neither is an object or a list stored where the
shape names a single value: it holds names the shape does not. Any other turn reads the setting exactly as
before.
"""
from __future__ import annotations

import re
from types import MappingProxyType
from typing import Any, Callable, Dict, FrozenSet, Iterable, Mapping

SINGLE_VALUES = ("enabled", "primary_channel", "fallback_channel", "digest_frequency", "digest_time")
QUIET_HOURS = "quiet_hours"
QUIET_HOURS_VALUES = ("enabled", "start", "end", "timezone")
ROUTES = "routes"
ROUTE_ALIASES = ("primary", "fallback")
FREQUENCY = "digest_frequency"
CLOCK = re.compile(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]")  # HH:MM, 24 hours
_SINGLE_TYPES = (str, bool, int, float, type(None))

Check = Callable[[Any], bool]


def _single_values(stored: Mapping[str, Any], names: Iterable[str]) -> Dict[str, Any]:
    """The ``names`` ``stored`` holds, each where its value is a single value (not an object or a list)."""
    return {name: stored[name] for name in names if name in stored and isinstance(stored[name], _SINGLE_TYPES)}


def _is_switch(value: Any) -> bool:
    return isinstance(value, bool)


def _is_channel(value: Any) -> bool:
    from core.services.auto_reporting import _VALID_CHANNELS

    return isinstance(value, str) and value in _VALID_CHANNELS


def _is_fallback(value: Any) -> bool:
    return value is None or _is_channel(value)


def _frequencies() -> FrozenSet[str]:
    """The digest frequencies ``platform_update_auto_reporting_prefs`` takes."""
    from modules.tools.discovery.actions_auto_reporting import _UPDATE_PREFS_PARAMETERS

    return frozenset(_UPDATE_PREFS_PARAMETERS["properties"][FREQUENCY]["enum"])


def _is_frequency(value: Any) -> bool:
    return isinstance(value, str) and value in _frequencies()


def _is_clock(value: Any) -> bool:
    return isinstance(value, str) and CLOCK.fullmatch(value) is not None


def _is_zone(value: Any) -> bool:
    """Whether ``value`` is an IANA zone name zoneinfo knows; any name it cannot load is not one."""
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    if not isinstance(value, str) or not value:
        return False
    try:
        ZoneInfo(value)
    except (ZoneInfoNotFoundError, ValueError, OSError):
        return False
    return True


VALUE_CHECKS: Mapping[str, Check] = MappingProxyType({
    "enabled": _is_switch, "primary_channel": _is_channel, "fallback_channel": _is_fallback,
    FREQUENCY: _is_frequency, "digest_time": _is_clock})
QUIET_HOURS_CHECKS: Mapping[str, Check] = MappingProxyType({
    "enabled": _is_switch, "start": _is_clock, "end": _is_clock, "timezone": _is_zone})


def _documented(seen: Mapping[str, Any], checks: Mapping[str, Check]) -> Dict[str, Any]:
    """``seen`` in a new dict, each value given only when ``checks`` names it and it is a documented one, else
    None."""
    return {name: value if name in checks and checks[name](value) else None for name, value in seen.items()}


def _routes(stored: Any) -> Dict[str, str]:
    """Each event type's destination, where the destination is one the documented shape names."""
    from core.services.auto_reporting import _VALID_DESTINATIONS

    if not isinstance(stored, Mapping):
        return {}
    named = frozenset(_VALID_DESTINATIONS) | frozenset(ROUTE_ALIASES)
    return {str(event): destination for event, destination in stored.items()
            if isinstance(destination, str) and destination in named}


def prefs_as_a_key_reads_them(settings: Mapping[str, Any]) -> Dict[str, Any]:
    """``settings`` (the effective auto_reporting setting) as this turn reads it: on a server key's turn the
    documented shape and values alone (see the module); on any other turn every name, as before."""
    from core.security.surface import server_key_turn

    if not server_key_turn():
        return dict(settings)
    seen = _documented(_single_values(settings, SINGLE_VALUES), VALUE_CHECKS)
    quiet = settings.get(QUIET_HOURS)
    if isinstance(quiet, Mapping):
        seen[QUIET_HOURS] = _documented(_single_values(quiet, QUIET_HOURS_VALUES), QUIET_HOURS_CHECKS)
    if ROUTES in settings:
        seen[ROUTES] = _routes(settings[ROUTES])
    return seen


__all__ = ["QUIET_HOURS", "QUIET_HOURS_CHECKS", "QUIET_HOURS_VALUES", "ROUTES", "ROUTE_ALIASES", "SINGLE_VALUES",
           "VALUE_CHECKS", "prefs_as_a_key_reads_them"]
