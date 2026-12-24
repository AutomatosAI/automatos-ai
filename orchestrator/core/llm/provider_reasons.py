"""PRD-319 US-203: why an AI provider refused or failed a call, in words one person can act on.

Chat (``consumers.chatbot.turn_errors``) and a ticket or Playbook run (``core.llm.credit.plain_failure``) take the
reason and what to do about it from here. Each ends it in its own way: chat says "ask again", a run "run it
again". No sentence carries the provider's own text; that stays in the server log. Running out of credit is
``core.llm.credit``'s to say.

A shop or a connected app refuses with a 401 too, so the model key is named only when the error, or one it was
raised from, is the model provider's client's (``from_model_provider``).
"""
from __future__ import annotations

import re
from typing import Any, Optional

from core.llm.no_key import provider_label

UNNAMED_PROVIDER = "the AI provider"
ASK_AGAIN = "ask again"
RUN_AGAIN = "run it again"
RATE_LIMITED_STATUS = 429

PROVIDER_SDK_MODULES = ("openai", "anthropic")
# Our own clients' errors, by name: importing the clients here would go round in a circle.
PROVIDER_ERROR_CLASSES = frozenset(
    {"ProviderRateLimitError", "ProviderModelUnavailableError", "OwnServerCallFailed", "AnthropicStreamInterrupted"})
_STATUS_IN_TEXT = re.compile(r"^Error code: (\d{3})\b")
_SERVER_TOOL = re.compile(r'Server tool \\?"[\w.-]+:(?P<tool>[\w.-]+)\\?" failed')
_KEY_REFUSED_STATUSES = (401, 403)
_TOO_SLOW_STATUSES = (408, 504)


def _is_the_sdks(exc: Any) -> bool:
    return type(exc).__module__.split(".")[0] in PROVIDER_SDK_MODULES


def from_model_provider(error: Any) -> bool:
    """True when ``error``, or one it was raised from, is the model provider's client's. A bare string is not."""
    seen: set = set()
    while isinstance(error, BaseException) and id(error) not in seen:
        if _is_the_sdks(error) or type(error).__name__ in PROVIDER_ERROR_CLASSES:
            return True
        seen.add(id(error))
        error = error.__cause__
    return False


def sdk_status(exc: Any) -> Optional[int]:
    """The HTTP status an AI provider answered with, when ``exc`` is its SDK's
    error (``openai.APIStatusError`` and kin); None for anything else."""
    if not _is_the_sdks(exc):
        return None
    status = getattr(exc, "status_code", None)
    if not isinstance(status, int):
        status = getattr(getattr(exc, "response", None), "status_code", None)
    if isinstance(status, int):
        return status
    match = _STATUS_IN_TEXT.match(str(exc) or "")
    return int(match.group(1)) if match else None


def runtime_provider(agent_runtime: Any) -> Optional[Any]:
    """The provider an activated agent calls, or None when nothing says."""
    return getattr(getattr(getattr(agent_runtime, "llm_manager", None), "config", None), "provider", None)


def _name(provider: Any) -> str:
    slug = getattr(provider, "value", provider)
    return provider_label(slug) if isinstance(slug, str) and slug else UNNAMED_PROVIDER


def _failed_tool(text: str) -> Optional[str]:
    """The provider's own tool that failed (F169: ``openrouter:web_search``), in words."""
    found = _SERVER_TOOL.search(text)
    return found.group("tool").replace("_", " ") if found else None


def _may_name_the_key(status: int, known: bool) -> bool:
    """A rate limit, a slow answer and a server fault send nobody to the key, whoever's they were."""
    return known or status in (RATE_LIMITED_STATUS, *_TOO_SLOW_STATUSES) or status >= 500


def provider_reason(status: int, *, provider: Any = None, text: str = "", known: bool = True) -> str:
    """Why the call failed, as a clause: no capital forced on a name, no full stop. ``known``: the status is
    the model provider's for certain."""
    if not _may_name_the_key(status, known):
        return f"{UNNAMED_PROVIDER} refused the request"
    name, tool = _name(provider), _failed_tool(text)
    if tool:
        return f"{name}'s {tool} failed on its side"
    if status in _KEY_REFUSED_STATUSES:
        return f"{name} rejected its API key"
    if status == RATE_LIMITED_STATUS:
        return f"{name} is limiting how many requests it takes right now"
    if status in _TOO_SLOW_STATUSES:
        return f"{name} took too long to answer"
    if status >= 500:
        return f"{name} had a problem on its side"
    return f"{name} refused the request"


def what_to_do(status: int, again: str, *, text: str = "", known: bool = True) -> str:
    """The sentence after the reason; ``again`` is ``ASK_AGAIN`` or ``RUN_AGAIN``."""
    later = f"{again} in a minute."
    if not _may_name_the_key(status, known):
        return f"{again[0].upper()}{again[1:]}; if it keeps happening, check the agent's model in Settings."
    if _failed_tool(text) or status in _TOO_SLOW_STATUSES or status >= 500:
        return f"Nothing needs changing on your side; {later}"
    if status in _KEY_REFUSED_STATUSES:
        return f"Check the provider's key in Settings, then {again}."
    if status == RATE_LIMITED_STATUS:
        return later[0].upper() + later[1:]
    return f"{again[0].upper()}{again[1:]}; if it keeps happening, check the agent's model and the provider's key in Settings."


def rate_limit_run_failure(error: Any) -> Optional[str]:
    """What a ticket or a run says for the rate limit our own client raises (``ProviderRateLimitError``): its
    sentence, as chat shows it, and what to do. None for any other error."""
    if type(error).__name__ != "ProviderRateLimitError":
        return None
    said = str(error).rstrip(". ")
    return f"{said}. {what_to_do(RATE_LIMITED_STATUS, RUN_AGAIN)}"


def run_failure(status: int, *, provider: Any = None, text: str = "", known: bool = True) -> str:
    """What a ticket or a Playbook run says for a call the provider answered with ``status``."""
    reason = provider_reason(status, provider=provider, text=text, known=known)
    if reason.startswith(UNNAMED_PROVIDER):
        reason = "The" + reason[len("the"):]
    return f"{reason} (HTTP {status}), so this stopped. {what_to_do(status, RUN_AGAIN, text=text, known=known)}"
