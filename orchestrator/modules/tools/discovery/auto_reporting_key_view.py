"""PRD-299 wave 3: ``platform_get_auto_reporting_prefs`` as a server key holding settings:read reads it.

``workspace.settings.auto_reporting`` is a JSON object that every write merges into
(``core.services.auto_reporting.update_auto_reporting_settings`` stores whatever names it is given), so a
stored setting may hold names beside the ones its shape documents. A key reads the documented shape alone,
as the top of ``core/services/auto_reporting.py`` writes it down:

- ``enabled``, ``primary_channel``, ``fallback_channel``, ``digest_frequency`` and ``digest_time``, each a
  single value, as stored;
- ``quiet_hours``: its ``enabled``, ``start``, ``end`` and ``timezone``;
- ``routes``: each event type's destination, where the destination is one the shape names (a channel or
  destination the dispatcher delivers to, or ``primary`` / ``fallback``).

A name stored beside these, at any level, is not given, and neither is an object or a list stored where the
shape names a single value: it holds names the shape does not. Any other turn reads the setting exactly as
before.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping

SINGLE_VALUES = ("enabled", "primary_channel", "fallback_channel", "digest_frequency", "digest_time")
QUIET_HOURS = "quiet_hours"
QUIET_HOURS_VALUES = ("enabled", "start", "end", "timezone")
ROUTES = "routes"
ROUTE_ALIASES = ("primary", "fallback")
_SINGLE_TYPES = (str, bool, int, float, type(None))


def _single_values(stored: Mapping[str, Any], names: Iterable[str]) -> Dict[str, Any]:
    """The ``names`` ``stored`` holds, each where its value is a single value (not an object or a list)."""
    return {name: stored[name] for name in names if name in stored and isinstance(stored[name], _SINGLE_TYPES)}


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
    documented shape alone (see the module); on any other turn every name, as before."""
    from core.security.surface import server_key_turn

    if not server_key_turn():
        return dict(settings)
    seen = _single_values(settings, SINGLE_VALUES)
    quiet = settings.get(QUIET_HOURS)
    if isinstance(quiet, Mapping):
        seen[QUIET_HOURS] = _single_values(quiet, QUIET_HOURS_VALUES)
    if ROUTES in settings:
        seen[ROUTES] = _routes(settings[ROUTES])
    return seen


__all__ = ["QUIET_HOURS", "QUIET_HOURS_VALUES", "ROUTES", "ROUTE_ALIASES", "SINGLE_VALUES",
           "prefs_as_a_key_reads_them"]
