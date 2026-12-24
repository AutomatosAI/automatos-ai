"""F264 (night 8): Auto's replies to the owner never carry the platform's names.

F205 (night 6) re-prompts a reply that names the platform's tools or parameters,
once, and only after a call failed. Night 8 still had them in about 60 replies
("You can find a list of social posts using `platform_list_social_posts`", "It
doesn't accept `send_back_reason`", "the `platform_update_task_status` call"), in
answers after calls that worked, in the words Auto says before its calls, and in
re-prompts that kept them. The refusals Auto reads name calls on purpose, so it can
make the right one, and it repeats them.

Now what Auto streams to the owner in a chat turn is read through ``in_owner_words``:
a name of the platform's (an action, or one of its parameters, with or without
"platform_", or an offered tool's) is said as plain words ("list social posts",
"assigned agent name"), unless the owner used it this turn; so is a call or a
parameter Auto made up, written as code ("`send_back_reason`"). The live text and the
saved answer read the same: a word is held back until it is whole, so a name split
across two deltas is still found. Code in a fenced block is left as written. Only
the owner-facing text changes: tool calls, their arguments and results are untouched.

The owner's own identifiers are not the platform's: a snake_case word that stands in what a
tool gave back or in what was said earlier (a column, a file, a key of theirs) is left as it
is, and so is a name inside a link or a path ("?task_id=3"), which plain words would break.

A lean agent's turn (PRD-274) streams as it comes: its reply is a product's, and its
domain ids (``goblin_king``, ``target_id``) are the product's words, not the platform's.
"""
from __future__ import annotations

import dataclasses
import logging
import re
from functools import cached_property, lru_cache
from typing import Any, Awaitable, Callable, Container, Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

from .prompt_cache import text_of
from .screen_watch import watched

logger = logging.getLogger(__name__)

PLATFORM_PREFIX = "platform_"
_SNAKE = re.compile(r"`?\b([a-z][a-z0-9]*(?:_[a-z0-9]+)+)\b`?")
# The end of a delta that may be the start of a name: held back until the next delta.
_OPEN_WORD = re.compile(r"[A-Za-z0-9_`]+$")
# A key of a JSON object: in a platform action's answer it names one of the platform's own fields.
_JSON_KEY = re.compile(r'"[^"\n]*"\s*:')
# What stands right before a name that is part of a link or a path.
_IN_A_LINK = frozenset("?&/=.")
FENCE = "```"
Delta = Callable[[str, str], Awaitable[None]]


def schema_names(name: str, parameters: Any) -> Set[str]:
    """An action's names: its own, without "platform_", and its snake_case parameters."""
    names = {name, name[len(PLATFORM_PREFIX):] if name.startswith(PLATFORM_PREFIX) else name}
    properties = (parameters or {}).get("properties") if isinstance(parameters, dict) else None
    names.update(p for p in (properties or {}) if "_" in p)
    return {n for n in names if "_" in n}


@lru_cache(maxsize=1)
def platform_names() -> FrozenSet[str]:
    """Every registered platform action's names and snake_case parameters."""
    try:
        from modules.tools.discovery.action_registry import get_action_registry

        names: Set[str] = set()
        for action in get_action_registry().get_all():
            names |= schema_names(action.name, action.parameters)
        return frozenset(names)
    except Exception:  # noqa: BLE001 — without the registry, the offered tools still count
        logger.debug("[F205] action registry unreadable", exc_info=True)
        return frozenset()


def offered_names(tools: Optional[Iterable[Dict[str, Any]]]) -> Set[str]:
    """The platform's names plus the offered tools' own names and parameters."""
    names: Set[str] = set(platform_names())
    for tool in tools or ():
        function = (tool or {}).get("function") if isinstance(tool, dict) else None
        if function and function.get("name"):
            names |= schema_names(function["name"], function.get("parameters"))
    return names


def plain(name: str) -> str:
    """``platform_list_social_posts`` said as "list social posts"."""
    return name.removeprefix(PLATFORM_PREFIX).replace("_", " ")


def _swapped(text: str, names: Set[str], owners: Container[str], before: str) -> str:
    """``before``: the character the text comes after, when it is the rest of a longer one."""
    def swap(found: "re.Match[str]") -> str:
        name, whole = found.group(1), found.group(0)
        quoted = whole.startswith("`") and whole.endswith("`") and len(whole) > len(name) + 1
        previous = text[found.start() - 1] if found.start() else before
        if not (quoted or (name in names and previous not in _IN_A_LINK)) or name in owners:
            return whole
        return plain(name) if quoted else whole.replace(name, plain(name))
    return _SNAKE.sub(swap, text)


def plain_words(text: str, names: Set[str], owners: Container[str], in_code: bool = False,
                before: str = "") -> Tuple[str, bool]:
    """``text`` with each platform name the owner did not use said in plain words,
    outside fenced code; and whether it ends inside a fence (``in_code``: it starts in one).
    ``before``: the character it comes after."""
    parts = (text or "").split(FENCE)
    out: List[str] = []
    for index, part in enumerate(parts):
        code = in_code if index % 2 == 0 else not in_code
        out.append(part if code else _swapped(part, names, owners, before if index == 0 else ""))
    return FENCE.join(out), in_code if len(parts) % 2 == 1 else not in_code


def in_plain_words(text: str, names: Set[str], owners: Container[str]) -> str:
    """A whole reply in the owner's words (see ``plain_words``)."""
    return plain_words(text, names, owners)[0]


def _snake_words(text: Any) -> Set[str]:
    return set(_SNAKE.findall(str(text or "").lower()))


def _names_auto_gave(call: Any) -> Set[str]:
    """A tool call's own names: the call's, and its arguments'. Auto may have made them up."""
    function = (call.get("function") if isinstance(call, dict) else None) or {}
    keys = _JSON_KEY.findall(str(function.get("arguments") or ""))
    return _snake_words(function.get("name")) | _snake_words(" ".join(keys))


def _words_of(message: Dict[str, Any]) -> Set[str]:
    """The snake_case words a message holds that can be the owner's: not a system prompt's, and not
    the field names of a platform action's answer."""
    role, text = message.get("role"), text_of(message.get("content"))
    if role == "tool" and str(message.get("name") or "").startswith(PLATFORM_PREFIX):
        text = _JSON_KEY.sub(" ", text)
    return set() if role == "system" else _snake_words(text)


class OwnersNames:
    """The names that are the owner's to read: what they typed this turn, the platform's names too;
    and what tool results and earlier messages hold, but for the platform's names and the ones Auto
    gave its own calls. The messages are read only when a reply holds a name to look up."""

    def __init__(self, typed: Set[str], names: Set[str], messages: Iterable[Dict[str, Any]]) -> None:
        self._typed, self._names, self._messages = typed, names, tuple(messages)

    def __contains__(self, name: object) -> bool:
        return name in self._typed or (name not in self._names and name in self._seen)

    @cached_property
    def _seen(self) -> Set[str]:
        held: Set[str] = set()
        autos: Set[str] = set()
        for message in self._messages:
            held |= _words_of(message)
            for call in message.get("tool_calls") or ():
                autos |= _names_auto_gave(call)
        return held - autos


class OwnerWords:
    """One streamed reply's text, said in the owner's words as it arrives. ``owner_text`` is what the
    owner typed this turn; ``messages`` the conversation the reply is written from."""

    def __init__(self, names: Set[str], owner_text: str, messages: Iterable[Dict[str, Any]] = ()) -> None:
        self.names = names
        self.owners = OwnersNames(_snake_words(owner_text), names, messages)
        self._held = ""
        self._before = ""
        self._in_code = False

    def feed(self, text: str) -> str:
        """What can be shown now: everything but a word that may not be whole yet."""
        pending = self._held + (text or "")
        open_word = _OPEN_WORD.search(pending)
        cut = open_word.start() if open_word else len(pending)
        self._held = pending[cut:]
        return self._shown(pending[:cut])

    def flush(self) -> str:
        """The last word, once the reply has ended."""
        held, self._held = self._held, ""
        return self._shown(held)

    def _shown(self, text: str) -> str:
        shown, self._in_code = plain_words(text, self.names, self.owners, self._in_code, self._before)
        self._before = text[-1:] or self._before
        return shown


def _owner_text(messages: List[Dict[str, Any]]) -> str:
    for message in reversed(messages or []):
        if message.get("role") == "user" and isinstance(message.get("content"), str):
            return message["content"]
    return ""


def _autos_turn() -> bool:
    from core.security.lean_grants import lean_turn

    from .usage_context import LANE_CHAT, current_usage_scope

    return current_usage_scope().get("request_type") == LANE_CHAT and not lean_turn()


@watched  # FX-017: the turn's screen records the exact text each call streamed
async def in_owner_words(stream: Callable[..., Awaitable[Any]], messages: List[Dict[str, Any]],
                         tools: Optional[List[Dict[str, Any]]], on_delta: Delta) -> Any:
    """``stream`` the call, with Auto's text to the owner said in the owner's words
    (live and in the response); lean turns and any other lane's stream are left as they come."""
    if not _autos_turn():
        return await stream(messages, tools, on_delta=on_delta)
    words = OwnerWords(offered_names(tools), _owner_text(messages), messages or ())

    async def said(kind: str, text: str) -> None:
        shown = words.feed(text) if kind == "text" else text
        if shown:
            await on_delta(kind, shown)

    response = await stream(messages, tools, on_delta=said)
    tail = words.flush()
    if tail:
        await on_delta("text", tail)
    content = getattr(response, "content", None)
    if not isinstance(content, str) or not dataclasses.is_dataclass(response):
        return response
    return dataclasses.replace(response, content=in_plain_words(content, words.names, words.owners))


__all__ = ["OwnerWords", "in_owner_words", "in_plain_words", "offered_names", "platform_names", "schema_names"]
