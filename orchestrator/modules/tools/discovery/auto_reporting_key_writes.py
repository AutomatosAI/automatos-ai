"""PRD-299 wave 3: ``platform_update_auto_reporting_prefs`` on a server key's turn, under ``settings:write``.

The action asks for confirmation in the registry, so a key's call waits for a person on every call. Before anybody
is asked, the call is put to ``key_rule`` (``modules.tools.execution.key_pre_ask``); the handler holds the same rule
again on the run after the yes (``a_keys_reporting_change``).

A key's call is read in the setting's documented shape, the one a key reads it in (``auto_reporting_key_view``):

- where the owner is reached is never a key's to set (rule W2): the switch that turns reporting on or off
  (``enabled``), the primary and the fallback channel, and the routes (each sends an event type to a channel, or
  mutes it) are each refused by name with ``OWNERS``;
- what is left a key may ask to change: the quiet hours (``quiet_hours``: its ``enabled``, ``start``, ``end`` and
  ``timezone``), and the digest's frequency and time (``digest_frequency``, ``digest_time``). Each value is one the
  documented shape names, checked as the read checks it (``VALUE_CHECKS``, ``QUIET_HOURS_CHECKS``);
- any other name, at either level, is refused by name (``NOT_A_NAME``), and a value outside the shape is refused by
  its name (``NOT_A_VALUE``). A call naming nothing a key may change is refused with ``NOTHING_TO_CHANGE``.

Names that begin with an underscore are the executor's own and are left out, as the handler leaves them out.

The answer is the setting as a key reads it (``prefs_as_a_key_reads_them``), and a failure the handler meets reads
as one fixed sentence (``NOT_SAVED``), its text in the log. The change is recorded as the key's in the tool log and
on the approval the person granted: the setting has no field that names who changed it.

Every other turn is untouched.
"""
from __future__ import annotations

import functools
import logging
from types import MappingProxyType
from typing import Any, Awaitable, Callable, Dict, Mapping, Optional

logger = logging.getLogger(__name__)

Handler = Callable[[Any, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

QUIET_HOURS = "quiet_hours"
# What a key may ask to change, and why each owner's name is not a key's.
KEYS_NAMES = (QUIET_HOURS, "digest_frequency", "digest_time")
OWNERS_NAMES: Mapping[str, str] = MappingProxyType({
    "enabled": "it switches the owner's reports on or off",
    "primary_channel": "it is where the owner is reached",
    "fallback_channel": "it is where the owner is reached when the primary channel fails",
    "routes": "each route sends an event type to a channel, or mutes it",
})
OWNERS = "A key does not set {name} of the reporting setting: {why}. Nothing changed."
NOT_A_NAME = ("{name} is not part of the reporting setting a key may change (quiet_hours, with enabled, start, end "
              "and timezone; digest_frequency; digest_time). Nothing changed.")
NOT_A_VALUE = "{name} must be {what}. Nothing changed."
WHAT = MappingProxyType({
    "digest_frequency": "one of immediate, daily or weekly",
    "digest_time": "a time as HH:MM on the 24-hour clock",
    QUIET_HOURS: "an object holding enabled, start, end or timezone",
    f"{QUIET_HOURS}.enabled": "true or false",
    f"{QUIET_HOURS}.start": "a time as HH:MM on the 24-hour clock",
    f"{QUIET_HOURS}.end": "a time as HH:MM on the 24-hour clock",
    f"{QUIET_HOURS}.timezone": "an IANA time zone name, such as Europe/Dublin",
})
NOTHING_TO_CHANGE = ("The call names nothing of the reporting setting a key may change (quiet_hours, "
                     "digest_frequency, digest_time). Nothing changed.")
NOT_SAVED = "The reporting setting could not be changed. The details are in the server's log."
COULD_NOT_CHECK = "This call could not be checked, so the reporting setting was not changed. Try again."


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def _sent(params: Mapping[str, Any]) -> Dict[str, Any]:
    """The call's names, less the executor's own (an underscore first), as the handler reads them."""
    return {name: value for name, value in params.items() if not str(name).startswith("_")}


def _quiet_hours_problem(value: Any) -> Optional[str]:
    """Why the quiet hours a key sent are refused, by the name at fault; None when each is documented."""
    from modules.tools.discovery.auto_reporting_key_view import QUIET_HOURS_CHECKS

    if not isinstance(value, Mapping):
        return NOT_A_VALUE.format(name=QUIET_HOURS, what=WHAT[QUIET_HOURS])
    for name, inner in value.items():
        dotted = f"{QUIET_HOURS}.{name}"
        if name not in QUIET_HOURS_CHECKS:
            return NOT_A_NAME.format(name=dotted)
        if not QUIET_HOURS_CHECKS[name](inner):
            return NOT_A_VALUE.format(name=dotted, what=WHAT[dotted])
    return None


def _value_problem(name: str, value: Any) -> Optional[str]:
    """Why one name a key may change holds a value outside the documented shape; None when it does not."""
    from modules.tools.discovery.auto_reporting_key_view import VALUE_CHECKS

    if name == QUIET_HOURS:
        return _quiet_hours_problem(value)
    return None if VALUE_CHECKS[name](value) else NOT_A_VALUE.format(name=name, what=WHAT[name])


def refusal(params: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Why a key's call is refused (see the module), by the first name at fault; None when it may go on."""
    sent = _sent(params or {})
    for name, value in sent.items():
        if name in OWNERS_NAMES:
            return _failed(OWNERS.format(name=name, why=OWNERS_NAMES[name]))
        if name not in KEYS_NAMES:
            return _failed(NOT_A_NAME.format(name=name))
        problem = _value_problem(name, value)
        if problem:
            return _failed(problem)
    return None if sent else _failed(NOTHING_TO_CHANGE)


async def key_rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The rule for a key's call, before anybody is asked: None when it may be asked about, or the refusal that is
    the call's answer. It reads nothing stored. Fails closed: an error is logged and the call is refused."""
    try:
        return refusal(params)
    except Exception:  # noqa: BLE001 — logged; a call that cannot be checked is refused
        logger.exception("[prd299-reporting] could not check a key's %s", action)
        return _failed(COULD_NOT_CHECK)


def _as_a_key_reads_it(out: Any) -> Any:
    """The handler's answer as a key reads it: the setting in its documented shape, a failure as ``NOT_SAVED``."""
    from modules.tools.discovery.auto_reporting_key_view import prefs_as_a_key_reads_them

    if not isinstance(out, dict):
        return out
    if out.get("success") is True and isinstance(out.get("data"), Mapping):
        return {**out, "data": prefs_as_a_key_reads_them(out["data"])}
    if out.get("success") is not True:
        logger.warning("[prd299-reporting] a key's change was not saved: %s", out.get("error"))
        return _failed(NOT_SAVED)
    return out


def a_keys_reporting_change(handler: Handler) -> Handler:
    """Wrap ``platform_update_auto_reporting_prefs``: on a server key's turn the call meets its rule again on the run
    after the yes, and is answered as a key reads the setting; every other turn is the handler's."""
    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        from core.security.surface import server_key_turn

        if not server_key_turn():
            return await handler(db, workspace_id, params)
        refused = await key_rule(db, workspace_id, "platform_update_auto_reporting_prefs", dict(params or {}))
        if refused is not None:
            return refused
        return _as_a_key_reads_it(await handler(db, workspace_id, params))
    return wrapped


__all__ = ["COULD_NOT_CHECK", "KEYS_NAMES", "NOTHING_TO_CHANGE", "NOT_A_NAME", "NOT_A_VALUE", "NOT_SAVED", "OWNERS",
           "OWNERS_NAMES", "WHAT", "a_keys_reporting_change", "key_rule", "refusal"]
