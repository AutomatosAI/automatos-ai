"""PRD-300 §5.5 (D6): whether a connected app's action only reads, by its marks and its name. Pure.

A tool feed runs on a timer with nobody watching, so it may run only an action that reads. Core decides from two
things the action cache holds, both the provider's words: the marks the provider gives each action, and the
action's name. In this order, the first check that fails answers with its sentence:

1. **A change mark.** The provider marks each action with what it does, and the catalogue sync keeps those marks
   in ``composio_actions_cache.tags``. A change mark (``createHint``, ``updateHint``, ``destructiveHint``, read
   without regard to case or surrounding spaces) refuses the action whatever its name or its other marks say.
2. **A change verb in the name.** A word of the name that is a verb of ``CHANGE_VERBS`` refuses it, so a name
   that says both, such as ``ACME_GET_OR_CREATE_CONTACT``, is refused, read mark or not. A verb with a version
   written onto it (``deletev1``) counts as that verb.
3. **The name begins with a read word, or the provider marks it read-only.** After the app's own words
   (``own_words``), the first word is one of ``READ_WORDS`` or ``READ_FORMS``; or the tags hold the provider's
   read mark (``READ_MARK``, ``readOnlyHint``, read as the change marks are). ``read`` and ``list`` are also things
   ("as read", "a list"), so a read word later in the name says nothing on its own about what the action does.

The read mark (14 Dec 2026, the maintainer's decision): until then a mark could only refuse, and many real reads
were refused because their read word is not first (``ACME_EVENTS_LIST``, ``ACME_FREE_BUSY_QUERY``). Now an action
the provider marks read-only counts as a read when it has no change mark and no change verb anywhere in its name;
everything checks 1 and 2 refuse stays refused. A row with no marks is judged by its name alone, as before. Only a
list or tuple of texts is read as tags; anything else holds no mark.

A noun does not refuse a name: ``ACME_LIST_ORDERS`` and ``ACME_LIST_CHARGES`` read. So this rule has its own list
of verbs, and never refuses by the lists core's send rules use (``modules/tools/discovery/send_words.py``), which
hold nouns such as ``orders`` and ``charges`` on purpose. ``download`` is not a read word here: a download fetches a
file, which a tile cannot show. A name is split into words as those rules split it: on anything that is not a
letter or a digit.

Some real reads are still refused by this rule (a change verb used as a thing, a read with neither a read word first
nor the provider's read mark). That is accepted: a feed refuses what it cannot tell is a read. A manager writes
every dashboard, and where the edition asks another manager approves it: those are the other checks (PRD §10).
"""
from __future__ import annotations

import re
from typing import Any, FrozenSet, Optional, Tuple

# §5.5: the words that say an action reads, and the forms of them a name may begin with.
READ_WORDS = frozenset({"get", "list", "fetch", "search", "find", "retrieve", "read", "lookup", "count"})
READ_FORMS = frozenset({"gets", "lists", "fetches", "searches", "finds", "retrieves", "reads", "counts"})
# §5.5: the closed list of verbs that change or send something.
CHANGE_VERBS = frozenset({
    "create", "update", "delete", "remove", "replace", "upsert", "send", "insert", "write", "modify", "edit",
    "patch", "cancel", "archive", "merge", "upload", "invite", "approve", "publish", "purchase", "buy", "pay",
    "add", "set", "mark", "move", "rename",
})
# The provider's change marks, lower-cased, each with what the sentence says the action does. The first found in
# this order answers: a mark that deletes says so even beside one that changes or creates.
CHANGE_MARKS = (("destructivehint", "deletes"), ("updatehint", "changes"), ("createhint", "creates"))
# The provider's read mark, lower-cased (check 3): an action with it, no change mark and no change verb reads.
READ_MARK = "readonlyhint"

_NOT_A_WORD = re.compile(r"[^a-z0-9]+")
_VERSIONED = re.compile(r"([a-z]+)v[0-9]+")
_READ_WORDS_SAID = "get, list, fetch, search, find, retrieve, read, lookup or count"

MARKED = "{action} is marked as an action that {does} something: a feed runs only an action that reads."
CHANGES = ("{action} holds the word {word}, so it may change or send something: a feed runs only an action that "
           "reads.")
NO_READ_WORD = ("{action} does not begin with a word that says it reads, and the provider does not mark it as "
                "read-only either: a feed runs only an action the provider marks as read-only or whose name, after "
                "its app's name, begins with one of " + _READ_WORDS_SAID + ".")


def name_words(action: str) -> Tuple[str, ...]:
    """The words of an action's name in lower case, in the order it writes them: ``GMAIL_FETCH_EMAILS`` gives
    gmail, fetch, emails."""
    return tuple(word for word in _NOT_A_WORD.split(str(action or "").lower()) if word)


def own_words(action: str, app: str) -> Tuple[str, ...]:
    """The words of an action's name after its app's own words (``GOOGLE_ANALYTICS_LIST_ACCOUNTS`` of
    ``GOOGLE_ANALYTICS``: list, accounts). The app's words are taken off once, and only when the name starts with
    all of them; otherwise every word of the name is the action's own. The one way core takes an app off a name."""
    words, app_words = name_words(action), name_words(app)
    if app_words and words[:len(app_words)] == app_words:
        return words[len(app_words):]
    return words


def marks_of(tags: Any) -> FrozenSet[str]:
    """The provider's marks in ``tags``, lower-cased and stripped. Only a list or tuple of texts is read; anything
    else holds no mark, and an item that is not a text is skipped."""
    if not isinstance(tags, (list, tuple)):
        return frozenset()
    return frozenset(tag.strip().lower() for tag in tags if isinstance(tag, str))


def change_mark(tags: Any) -> Optional[str]:
    """What the provider's change mark says the action does (deletes, changes or creates), or None when ``tags``
    holds no change mark (``marks_of``). Every other tag is ignored."""
    marks = marks_of(tags)
    return next((does for mark, does in CHANGE_MARKS if mark in marks), None)


def read_mark(tags: Any) -> bool:
    """Whether ``tags`` hold the provider's read mark (``READ_MARK``), read as the change marks are."""
    return READ_MARK in marks_of(tags)


def change_verb(word: str) -> Optional[str]:
    """The change verb ``word`` is (``delete`` of ``delete`` or of ``deletev1``), or None."""
    if word in CHANGE_VERBS:
        return word
    versioned = _VERSIONED.fullmatch(word)
    if versioned is not None and versioned.group(1) in CHANGE_VERBS:
        return versioned.group(1)
    return None


def read_only_problem(action: str, app: str, tags: Any) -> Optional[str]:
    """None when the action reads by the module docstring's three checks: no change mark in ``tags``, no change
    verb in its name, and its name begins with a read word after ``app``'s own words or ``tags`` hold the
    provider's read mark. Otherwise the sentence of the first check that fails."""
    text = str(action or "").upper()
    does = change_mark(tags)
    if does is not None:
        return MARKED.format(action=text, does=does)
    verbs = [verb for verb in (change_verb(word) for word in name_words(text)) if verb is not None]
    if verbs:
        return CHANGES.format(action=text, word=verbs[0])
    own = own_words(text, app)
    begins_with_a_read_word = bool(own) and own[0] in READ_WORDS | READ_FORMS
    if not begins_with_a_read_word and not read_mark(tags):
        return NO_READ_WORD.format(action=text)
    return None


__all__ = ["CHANGE_MARKS", "CHANGE_VERBS", "READ_FORMS", "READ_MARK", "READ_WORDS", "change_mark", "change_verb",
           "marks_of", "name_words", "own_words", "read_mark", "read_only_problem"]
