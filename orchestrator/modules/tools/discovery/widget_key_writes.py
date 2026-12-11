"""PRD-299 wave 3: ``platform_update_widget_config`` on a server key's turn, under ``widgets:write``.

The action runs on the call (no person is asked). A key sets the chat widget's two visitor settings and nothing else:

- ``widget_proactive``: the product-page opener (when it pops, how often, what it says if the agent is slow);
- ``cart_idle``: the cart-page nudge (after how long, how often, what it says).

``callback`` (where a visitor's callback request goes: an address, a chat) and ``ai_disclosure`` (the AI notice) are
the owner's (rule W2), each refused by name with ``OWNERS_SETTING``; any other key with ``NOT_A_SETTING``.

The value is an object holding only the names the widget reads for that setting, each of the type it reads. The
shape is the widget's own (its loader's ``WidgetProactiveConfig`` and ``WidgetCartIdleConfig``, which the Studio's
widget settings and ``integrations/shopify/provision.DEFAULT_WIDGET_PROACTIVE_CONFIG`` write too):

- ``widget_proactive``: ``enabled``; ``page_types`` (words); ``triggers`` (each a ``type``, with ``seconds`` or
  ``percent``); ``frequency_cap`` (``scope``, ``max_pops``); ``greeting_source``; ``canned_fallback``;
  ``agent_timeout_ms``; ``popup_style``; ``respect_consent``; ``dismissal_persistence``;
- ``cart_idle``: ``enabled``; ``idle_seconds`` (the range the Studio's settings take); ``greeting``;
  ``frequency_cap``.

Whether the opener waits for a visitor's consent (``respect_consent``) is the owner's: a key may leave it on, never
switch it off. A name the widget does not read, or a value of another type or past its bound (named below), is
refused by its name with ``NOT_A_NAME`` or ``NOT_A_VALUE``, and the whole object is at most
``KEY_WIDGET_CONFIG_CHARS`` long as JSON. Nothing is stored when the call is refused.

The change is made where the widget is served from (``widget_key_source``: the oldest Site whose settings are not
empty, else the workspace's own settings), and the key's object is merged over the stored block field by field, so
the fields it leaves out stay as stored and ``respect_consent`` is never dropped. The answer is the handler's shape:
the block as written and the ``previous`` one, as stored. A key reads both visitor settings as the widget is served
them (``widget_key_view``), so ``previous`` follows the read. A failure reads as one fixed sentence (``NOT_SAVED``),
its text in the log. The change is recorded as the key's in the tool log: the setting has no field that names who
changed it.

Every other turn is untouched.
"""
from __future__ import annotations

import functools
import json
import logging
import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Awaitable, Callable, Dict, Mapping, Optional

logger = logging.getLogger(__name__)

Handler = Callable[[Any, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

PROACTIVE, CART_IDLE = "widget_proactive", "cart_idle"
KEYS_SETTINGS = (PROACTIVE, CART_IDLE)
OWNERS_SETTINGS: Mapping[str, str] = MappingProxyType({
    "callback": "it says where a visitor's callback request is sent",
    "ai_disclosure": "it is the notice that tells a visitor they are talking to an AI",
})
KEY_WIDGET_CONFIG_CHARS = 4_000  # the whole value, as JSON
WIDGET_TEXT_CHARS = 500  # a greeting, or the opener's fallback words
PAGE_TYPE_CHARS = 50
MOST_PAGE_TYPES = 20
MOST_TRIGGERS = 10
MOST_POPS = 100
MOST_TRIGGER_SECONDS = 3_600
MOST_PERCENT = 100
IDLE_SECONDS_LEAST, IDLE_SECONDS_MOST = 10, 600  # the range the Studio's cart-idle setting takes
AGENT_TIMEOUT_MS_MOST = 30_000

OWNERS_SETTING = "A key does not set the widget's {key}: {why}. The owner sets it in Studio. Nothing changed."
NOT_A_SETTING = "A key sets the widget's widget_proactive or cart_idle, and '{key}' is neither. Nothing changed."
NOT_AN_OBJECT = "config must be an object holding the names the widget reads for {key}. Nothing changed."
TOO_LARGE = "config is longer than a key may send ({limit:,} characters as JSON). Nothing changed."
NOT_A_NAME = "{name} is not a setting the widget reads. Nothing changed."
NOT_A_VALUE = "{name} must be {what}. Nothing changed."
NOT_SAVED = "The widget's settings could not be changed. The details are in the server's log."


@dataclass(frozen=True)
class Leaf:
    """One value the widget reads: its check, and what it must be, as the refusal says it."""

    check: Callable[[Any], bool]
    what: str


@dataclass(frozen=True)
class ListOf:
    """A list the widget reads: at most ``most`` items, each of ``item``'s shape."""

    most: int
    item: Any


def _switch() -> Leaf:
    return Leaf(lambda value: isinstance(value, bool), "true or false")


def _whole(least: int, most: int) -> Leaf:
    return Leaf(lambda value: isinstance(value, int) and not isinstance(value, bool) and least <= value <= most,
                f"a whole number from {least} to {most:,}")


def _number(most: int) -> Leaf:
    def check(value: Any) -> bool:
        return (isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
                and 0 <= value <= most)
    return Leaf(check, f"a number from 0 to {most:,}")


def _text(most: int) -> Leaf:
    return Leaf(lambda value: isinstance(value, str) and len(value) <= most, f"text of at most {most} characters")


def _one_of(*choices: str) -> Leaf:
    return Leaf(lambda value: isinstance(value, str) and value in choices, "one of " + ", ".join(choices))


FREQUENCY_CAP = MappingProxyType({"scope": _one_of("session", "day", "product_session"),
                                  "max_pops": _whole(0, MOST_POPS)})
TRIGGER = MappingProxyType({"type": _one_of("time_on_page", "scroll_depth", "exit_intent", "idle"),
                            "seconds": _number(MOST_TRIGGER_SECONDS), "percent": _number(MOST_PERCENT)})
KEPT_ON = Leaf(lambda value: value is True,
               "true: whether the opener waits for a visitor's consent is the owner's, so a key never switches it off")
SHAPES: Mapping[str, Mapping[str, Any]] = MappingProxyType({
    PROACTIVE: MappingProxyType({
        "enabled": _switch(), "page_types": ListOf(MOST_PAGE_TYPES, _text(PAGE_TYPE_CHARS)),
        "triggers": ListOf(MOST_TRIGGERS, TRIGGER), "frequency_cap": FREQUENCY_CAP,
        "greeting_source": _one_of("agent", "canned", "agent_with_canned_fallback"),
        "canned_fallback": _text(WIDGET_TEXT_CHARS), "agent_timeout_ms": _whole(0, AGENT_TIMEOUT_MS_MOST),
        "popup_style": _one_of("corner_bubble", "slide_in_card"), "respect_consent": KEPT_ON,
        "dismissal_persistence": _one_of("session", "day", "until_navigation"),
    }),
    CART_IDLE: MappingProxyType({
        "enabled": _switch(), "idle_seconds": _whole(IDLE_SECONDS_LEAST, IDLE_SECONDS_MOST),
        "greeting": _text(WIDGET_TEXT_CHARS), "frequency_cap": FREQUENCY_CAP,
    }),
})


def _list_problem(name: str, value: Any, shape: ListOf) -> Optional[str]:
    if not isinstance(value, list) or len(value) > shape.most:
        return NOT_A_VALUE.format(name=name, what=f"a list of at most {shape.most} items")
    return next((problem for problem in (_problem(f"{name}[{index}]", item, shape.item)
                                         for index, item in enumerate(value)) if problem), None)


def _object_problem(name: str, value: Any, shape: Mapping[str, Any]) -> Optional[str]:
    if not isinstance(value, Mapping):
        return NOT_A_VALUE.format(name=name, what="an object holding " + ", ".join(shape))
    for inner, held in value.items():
        if inner not in shape:
            return NOT_A_NAME.format(name=f"{name}.{inner}")
        problem = _problem(f"{name}.{inner}", held, shape[inner])
        if problem:
            return problem
    return None


def _problem(name: str, value: Any, shape: Any) -> Optional[str]:
    """Why ``value`` is not of ``shape`` (a leaf, a list or an object), by the name at fault; None when it is."""
    if isinstance(shape, Leaf):
        return None if shape.check(value) else NOT_A_VALUE.format(name=name, what=shape.what)
    if isinstance(shape, ListOf):
        return _list_problem(name, value, shape)
    return _object_problem(name, value, shape)


def _too_large(config: Any) -> bool:
    try:
        return len(json.dumps(config)) > KEY_WIDGET_CONFIG_CHARS
    except (TypeError, ValueError):
        return True


def refusal(params: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Why a key's call is refused (see the module); None when the handler may set it."""
    key, config = params.get("key"), params.get("config")
    if isinstance(key, str) and key in OWNERS_SETTINGS:
        problem: Optional[str] = OWNERS_SETTING.format(key=key, why=OWNERS_SETTINGS[key])
    elif key not in KEYS_SETTINGS:
        problem = NOT_A_SETTING.format(key=str(key)[:PAGE_TYPE_CHARS])
    elif not isinstance(config, Mapping):
        problem = NOT_AN_OBJECT.format(key=key)
    elif _too_large(config):
        problem = TOO_LARGE.format(limit=KEY_WIDGET_CONFIG_CHARS)
    else:
        problem = _object_problem(key, config, SHAPES[key])
    return {"success": False, "error": problem} if problem else None


def a_keys_widget_change(handler: Handler) -> Handler:
    """Wrap ``platform_update_widget_config``: on a server key's turn the call meets the key's rule (see the module)
    before anything is stored, and a failure reads as ``NOT_SAVED``; every other turn is the handler's."""
    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        from core.security.surface import server_key_turn
        from modules.tools.discovery.widget_key_source import set_where_served

        if not server_key_turn():
            return await handler(db, workspace_id, params)
        refused = refusal(dict(params or {}))
        if refused is not None:
            return refused
        out = await set_where_served(handler, db, workspace_id, params)
        if isinstance(out, dict) and out.get("success") is not True:
            logger.warning("[prd299-widgets] a key's change was not saved: %s", out.get("error"))
            return {"success": False, "error": NOT_SAVED}
        return out
    return wrapped


__all__ = ["CART_IDLE", "KEYS_SETTINGS", "KEY_WIDGET_CONFIG_CHARS", "NOT_AN_OBJECT", "NOT_A_NAME", "NOT_A_SETTING",
           "NOT_A_VALUE", "NOT_SAVED", "OWNERS_SETTING", "OWNERS_SETTINGS", "PROACTIVE", "SHAPES", "TOO_LARGE",
           "a_keys_widget_change", "refusal"]
