"""Messages that ask for nothing: a greeting, a thank-you, a goodbye.

A turn that only answers one of these skips the lookups its reply cannot use. "Yes", "no", "ok" and
"sure" are not small talk: they are usually the answer to something Auto asked, and the reply needs
all it can recall. A message that says anything more than the words below is not small talk either.
"""
from __future__ import annotations

import re
from typing import Any

_TO_SOMEONE = r"(?:[ \t]+[^\W\d_]{1,30})?[\s!?.,:]*"   # "hi Auto!", "thanks Sam."
_GREETING = re.compile(
    rf"\s*(?:hi|hello|hey|howdy|hiya|heya|g'day|good[ \t]+(?:morning|afternoon|evening)){_TO_SOMEONE}", re.IGNORECASE)
_THANKS_OR_BYE = re.compile(
    rf"\s*(?:thanks|thank[ \t]+you|thx|cheers|bye|goodbye|good[ \t]*night|see[ \t]+you|see[ \t]+ya|cya){_TO_SOMEONE}",
    re.IGNORECASE)


def only_thanks_or_bye(message: Any) -> bool:
    """A thank-you or a goodbye and nothing else: its reply recalls nothing."""
    return isinstance(message, str) and bool(_THANKS_OR_BYE.fullmatch(message))


def is_small_talk(message: Any) -> bool:
    """A greeting, a thank-you or a goodbye and nothing else: its reply uses no action."""
    return isinstance(message, str) and bool(_GREETING.fullmatch(message)) or only_thanks_or_bye(message)


__all__ = ["is_small_talk", "only_thanks_or_bye"]
