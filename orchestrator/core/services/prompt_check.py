"""A prompt version is checked before it is saved and before it is made live (PRD-294 §4.3).

The check reads the plain ``{identifier}`` tokens in the text (``placeholder_names``, the same rule
``fill_prompt`` fills by) and compares them with the names the prompt's contract declares:

* a version that drops a declared name is refused, naming it: the call site would send the text
  without the value it fills in;
* a version that adds a name the contract does not know is refused, naming it: nothing would fill it,
  and the model would read the braces;
* every other brace (a JSON example, ``{{``, ``{"agent_id": 1}``) is text and never refused;
* a text longer than ``PROMPT_TEXT_MAX_CHARS`` is refused;
* a text that is empty once its whitespace is stripped is refused (``BLANK_TEXT``): many prompts declare
  no names, so the name check alone would let a blank version be saved and made live, and the call site
  would then send an empty prompt (the registry falls back to the default only when no version is live).

Make live runs the same check, so a version saved before a contract changed cannot go live once it no
longer fits.
"""
from __future__ import annotations

from typing import FrozenSet, Optional, Tuple

from core.services.prompt_contracts import CONTRACTS, get_contract, placeholder_names

# A stored prompt may grow to this many times the longest text the code sends today.
PROMPT_TEXT_HEADROOM = 4
LONGEST_DEFAULT_CHARS = max(len(contract.default) for contract in CONTRACTS.values())
PROMPT_TEXT_MAX_CHARS = PROMPT_TEXT_HEADROOM * LONGEST_DEFAULT_CHARS

NOT_READ = "This prompt is not read by the code any more, so it cannot be changed."
BLANK_TEXT = "This version has no text, and a prompt cannot be empty."


def _tokens(names: FrozenSet[str]) -> str:
    return ", ".join("{" + name + "}" for name in sorted(names))


def placeholders_of(slug: str) -> Tuple[str, ...]:
    """The names the code fills into ``slug``, sorted; none for a slug with no contract."""
    contract = CONTRACTS.get(slug)
    return tuple(sorted(contract.placeholders)) if contract else ()


def refusal_for(slug: str, text: str) -> Optional[str]:
    """Why ``text`` cannot be a version of ``slug``, in the words the screen shows; None when it fits."""
    if slug not in CONTRACTS:
        return NOT_READ
    if not text.strip():
        return BLANK_TEXT
    if len(text) > PROMPT_TEXT_MAX_CHARS:
        return f"This version is {len(text):,} characters long; a prompt holds at most {PROMPT_TEXT_MAX_CHARS:,}."
    declared = get_contract(slug).placeholders
    found = placeholder_names(text)
    dropped, added = declared - found, found - declared
    sentences = (
        *([f"This version drops {_tokens(dropped)}. It cannot be made live."] if dropped else []),
        *([f"This version adds {_tokens(added)}, which the code does not fill in."] if added else []),
    )
    return " ".join(sentences) or None


__all__ = ["BLANK_TEXT", "NOT_READ", "PROMPT_TEXT_MAX_CHARS", "placeholders_of", "refusal_for"]
