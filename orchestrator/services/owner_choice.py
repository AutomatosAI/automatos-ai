"""F365 (c) (night 10c): a result that asks the owner to choose gets a card to choose on.

Mission step #2145 (Brand Designer, "Present palette options") ended "a call to
action: the owner replies A, B, C or D, then gets an approval card … Still open: the
owner's choice", and the review it wrote said the same. Nobody was asked: F140's test
for an answer that asks the owner (``playbook_owner_ask.owner_question``, which a
ticket's result (F183) and a mission step's (F163) both go through) looks for a
question on the last line or a request for missing information, and this was neither.
The mission closed, and the owner had nowhere to reply.

A result that asks the owner to pick one of a list of lettered or numbered options
("reply A, B, C or D", "pick 1, 2 or 3", "choose one of A–D") is a question to the
owner, and its options are the card's answers. A report that counts ("customers choose 1 or
2 bags a week") asks nothing. Pure functions only.
"""
from __future__ import annotations

import re
from typing import List, Optional

# A choice the owner is asked to make has a handful of options; more is a list, not a choice.
MAX_CHOICE_OPTIONS = 8
_LETTER, _NUMBER = r"[A-H]", r"[1-8]"
_RANGE_WORDS = r"(?:\s*[–—-]\s*|\s+(?:to|through)\s+)"


def _choices(item: str) -> str:
    """``X, Y or Z`` (or ``X or Y``), or the range ``X–Z``, of one kind of option."""
    return (rf"{item}(?:\s*,\s*{item})*,?\s+or\s+{item}"
            rf"|{item}{_RANGE_WORDS}{item}")


# The verb that hands the choice to the reader, and the words that lead from it to the options right after.
_LEADS_TO_THE_OPTIONS = r"(?i:\s+(?:with|by|either|one\s+of|which\s+of|which|the|option|options))*[\s:,]+"
_CHOOSES = (
    r"(?i:\b(?:reply|replies|replying|answer|answers|choose|chooses|pick|picks|select|selects"
    r"|tell\s+me|let\s+me\s+know)\b)" + _LEADS_TO_THE_OPTIONS
)
# Numbers are counted in ordinary sentences too ("customers choose 1 or 2 bags"), so a choice of
# numbers must be put to the reader: an instruction that opens a sentence, a line or a clause, or one
# said to "you" or "the owner".
_PUT_TO_THE_READER = (
    r"(?i:(?:^|[\n.!?:;,(\u2013\u2014])[\s*_>#\"'(\u2022-]*"
    r"|\b(?:please|kindly|just|(?:you|owner)(?:\s+(?:can|could|may|must|should|need\s+to|have\s+to|to))?)\s+"
    r"|(?=tell\s+me|let\s+me\s+know))"
)
# An instruction joined to an earlier one ("review both and reply 1 or 2", "confirm by replying 1 or 2") opens
# nothing, so there the numbers must stand alone: a count goes on to name what it counts ("1 or 2 bags"), a choice
# ends its clause or goes on to say when or what for ("before Friday", "to choose").
_JOINED = rf"(?:(?i:\b(?:and|then)[\s*]+){_CHOOSES}|(?i:\b(?:reply|by\s+replying)\b){_LEADS_TO_THE_OPTIONS})"
_GOES_ON = r"(?i:(?:and|so|by|before|for|if|today|now|below|here)\b|to\s+[a-z])"
_STANDS_ALONE = rf"(?=[\s*_\"')]*(?:$|[\n!?:;(\u2013\u2014]|[.,](?!\d)|{_GOES_ON}))"
_ASKS_TO_CHOOSE = (
    re.compile(rf"{_CHOOSES}(?P<options>{_choices(_LETTER)})(?![\w])"),
    re.compile(rf"{_PUT_TO_THE_READER}{_CHOOSES}(?P<options>{_choices(_NUMBER)})(?![\w])"),
    re.compile(rf"{_JOINED}(?P<options>{_choices(_NUMBER)}){_STANDS_ALONE}(?![\w])"),
)
_OPTION = re.compile(rf"{_LETTER}|{_NUMBER}")
_IS_RANGE = re.compile(_RANGE_WORDS)


def _expanded(first: str, last: str) -> List[str]:
    """Every option from ``first`` to ``last`` (``A``–``D`` → A, B, C, D); none when backwards."""
    return [chr(code) for code in range(ord(first), ord(last) + 1)]


def choice_options(text: str) -> Optional[List[str]]:
    """The options a result asks the owner to choose between, in order, or ``None``
    when it asks no such choice. ``"the owner replies A, B, C or D"`` → A, B, C, D."""
    said = str(text or "").replace("\u2019", "'")
    found = next((match for asks in _ASKS_TO_CHOOSE if (match := asks.search(said))), None)
    if found is None:
        return None
    named = _OPTION.findall(found.group("options"))
    if _IS_RANGE.search(found.group("options")) and len(named) == 2:
        named = _expanded(named[0], named[1])
    options = list(dict.fromkeys(named))
    return options if 2 <= len(options) <= MAX_CHOICE_OPTIONS else None


__all__ = ["MAX_CHOICE_OPTIONS", "choice_options"]
