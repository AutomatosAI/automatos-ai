"""PRD-300 §5.5 (D6): whether a connected app's action only reads, by its name. Pure.

No stored flag says whether a Composio action changes anything, so core reads the action's name word by word. It
must hold a read word, and none of a closed list of verbs that change or send something. A name that says both,
such as ``HUBSPOT_GET_OR_CREATE_CONTACT``, is refused.

A noun does not refuse a name: ``SHOPIFY_LIST_ORDERS`` and ``STRIPE_LIST_CHARGES`` read. So this rule has its own
list of verbs, and never refuses by the lists core's send rules use (``modules/tools/discovery/send_words.py``),
which hold nouns such as ``orders`` and ``charges`` on purpose. ``download`` is not a read word here: a download
fetches a file, which a tile cannot show. A name is split into words as those rules split it: on anything that is
not a letter or a digit.

The rule reads a name; an action named like a read that changes something would pass. A manager writes every
dashboard, and where the edition asks another manager approves it: those are the other two checks (PRD §10).
"""
from __future__ import annotations

import re
from typing import Optional, Tuple

# §5.5: the words that say an action reads.
READ_WORDS = frozenset({"get", "list", "fetch", "search", "find", "retrieve", "read", "lookup", "count"})
# §5.5: the closed list of verbs that change or send something.
CHANGE_VERBS = frozenset({
    "create", "update", "delete", "remove", "replace", "upsert", "send", "insert", "write", "modify", "edit",
    "patch", "cancel", "archive", "merge", "upload", "invite", "approve", "publish", "purchase", "buy", "pay",
    "add", "set",
})

_NOT_A_WORD = re.compile(r"[^a-z0-9]+")

NO_READ_WORD = ("{action} does not say that it reads: a feed runs only an action whose name holds one of get, "
                "list, fetch, search, find, retrieve, read, lookup or count.")
CHANGES = ("{action} holds the word {word}, so it may change or send something: a feed runs only an action that "
           "reads.")


def name_words(action: str) -> Tuple[str, ...]:
    """The words of an action's name in lower case, in the order it writes them: ``GMAIL_FETCH_EMAILS`` gives
    gmail, fetch, emails."""
    return tuple(word for word in _NOT_A_WORD.split(str(action or "").lower()) if word)


def read_only_problem(action: str) -> Optional[str]:
    """None when the action's name holds a read word and none of the verbs that change or send (§5.5); else the
    sentence that says why not, naming the first such verb in the order the name writes it."""
    text = str(action or "")
    words = name_words(text)
    changing = [word for word in words if word in CHANGE_VERBS]
    if changing:
        return CHANGES.format(action=text.upper(), word=changing[0])
    if not READ_WORDS.intersection(words):
        return NO_READ_WORD.format(action=text.upper())
    return None


__all__ = ["CHANGE_VERBS", "READ_WORDS", "name_words", "read_only_problem"]
