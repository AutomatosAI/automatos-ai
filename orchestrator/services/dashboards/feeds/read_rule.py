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
3. **The name begins with a read word; or the provider marks it read-only and its name ends with one.** After the
   app's own words (``own_words``), the first word is one of ``READ_WORDS`` or ``READ_FORMS``. Otherwise the tags
   must hold the provider's read mark (``READ_MARK``, ``readOnlyHint``, read as the change marks are), none of the
   action's own words may be one of ``ACT_WORDS`` (a word with a version written onto it, ``testv2``, counts as the
   word), and the LAST of its own words must be a read word: one of ``READ_WORDS``, ``READ_FORMS`` or
   ``MARK_READ_WORDS`` (``query``, ``report`` and ``reports``, for this path only). In a name whose last word is a
   report, and there alone, ``run`` is no act word: running a report reads figures. ``read`` and ``list`` are also
   things ("as read", "a list"), so a read word in the middle of a name says nothing about what the action does.

The read mark (14 Dec 2026, the maintainer's decision): until then a mark could only refuse, and many real reads
were refused because their read word is not first (``ACME_EVENTS_LIST``, ``ACME_ORDER_GET``,
``ACME_FREE_BUSY_QUERY``). Now such an action counts as a read when the provider marks it read-only, its name ends
with a read word, and it has no change mark, no change verb anywhere in its name and no act word among its own
words; everything checks 1 and 2 refuse stays refused. The mark is the provider's word alone, and closed lists of
verbs leak (a glued ``DELETEUSER``, a ``DELETE1``, a verb on no list such as ``FULFILL``), so the mark's path also
asks for something positive: a read word last. ``CHANGE_VERBS`` was written for names that begin with a read word
and leaves out verbs that do something without changing a record (run, export, sync, test), so on the mark's path
``ACT_WORDS`` refuses a name that says it does something, ``ACME_EXPORT_LIST`` included. Neither the act words nor
the read word last ever apply to a name that begins with a read word: many act words are also things (a post, a
share, a run), and ``ACME_LIST_POSTS`` reads as it always did. A row with no marks is judged by its name alone, as
before. Only a list or tuple of texts is read as tags; anything else holds no mark.

A report (16 Dec 2026, the maintainer's decision): the figures of an analytics app come from actions such as
``ACME_RUN_REPORT`` and ``ACME_BATCH_RUN_REPORTS``, which ask for a report and change nothing. One is a read when the
provider marks it read-only and its last word is ``report`` or ``reports``. Only ``run`` is let through: a report that
is generated, exported or downloaded (``ACT_WORDS``) may leave a file behind each time the timer asks, and is refused;
so is one whose first word says it is made, kept or sent (``REPORT_MAKING_WORDS``: ``ACME_EMAIL_REPORT``).

Named reads (22 Dec 2026, the maintainer's decision): an action this rule would refuse by its name alone, but that
reads, may be named in ``NAMED_READS``. It still passes checks 1 and 2 first, so a change mark or a change verb refuses
it as any other. The first is ``TWITTER_USER_LOOKUP_ME``, the X account's own profile and its figures (followers,
posts): no read word comes first and its last word is ``me``.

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
from typing import Any, Callable, FrozenSet, Optional, Tuple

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
# The provider's read mark, lower-cased (check 3): an action with it, no change mark, no change verb and no act word
# reads.
READ_MARK = "readonlyhint"
# Check 3, the read mark's path only: words a marked name may end with besides the read words (``ACME_FREE_BUSY_QUERY``).
REPORT_WORDS = frozenset({"report", "reports"})
MARK_READ_WORDS = frozenset({"query"}) | REPORT_WORDS
# In a name that ends with one of REPORT_WORDS, the act words that only ask for the report (16 Dec 2026).
REPORT_ACT_WORDS = frozenset({"run"})
# In such a name, the first words that say a report is made, kept or sent, not read. Only the first word is held
# against them: most are also things (``ACME_LIST_ORDERS``), and a report may be of one.
REPORT_MAKING_WORDS = frozenset({
    "save", "email", "mail", "file", "request", "queue", "order", "store", "record", "log", "make", "build", "produce",
    "prepare", "deliver", "draft", "compose", "commission",
})
# Actions that read whose name this rule cannot tell from (22 Dec 2026), as the provider writes them, upper case.
NAMED_READS = frozenset({"TWITTER_USER_LOOKUP_ME"})
# Check 3, the read mark's path only: the closed list of words that say an action does something (14 Dec 2026).
ACT_WORDS = frozenset({
    "execute", "run", "trigger", "post", "reply", "forward", "share", "submit", "start", "stop", "enable", "disable",
    "assign", "schedule", "transfer", "sync", "star", "unstar", "subscribe", "unsubscribe", "watch", "import",
    "export", "download", "clear", "reset", "revoke", "grant", "accept", "decline", "reject", "close", "lock",
    "unlock", "restore", "duplicate", "copy", "clone", "follow", "unfollow", "like", "block", "mute", "pin",
    "complete", "resolve", "apply", "register", "launch", "deploy", "restart", "notify", "book", "reserve", "charge",
    "refund", "generate", "convert", "dispatch", "process", "reschedule", "sign", "verify", "test",
    # added to the base list: more verbs that act without changing a record, none a common thing of a read's name
    "pause", "resume", "invoke", "retry", "ping", "activate", "deactivate", "unarchive", "trash", "untrash", "purge",
    "renew", "upgrade", "downgrade", "snooze", "ban", "unban", "print", "translate", "transcribe", "reboot", "kill",
    "terminate", "wipe", "rollback", "revert", "unpin", "unmute", "unblock", "unlike", "unwatch", "unassign", "void",
    "capture", "authorize",
})

_NOT_A_WORD = re.compile(r"[^a-z0-9]+")
_VERSIONED = re.compile(r"([a-z]+)v[0-9]+")
_NUMBERED = re.compile(r"([a-z]+?)v?[0-9]+")
_READ_WORDS_SAID = "get, list, fetch, search, find, retrieve, read, lookup or count"

MARKED = "{action} is marked as an action that {does} something: a feed runs only an action that reads."
CHANGES = ("{action} holds the word {word}, so it may change or send something: a feed runs only an action that "
           "reads.")
ACTS = ("{action} holds the word {word}, so it may do something: the provider's read-only mark alone lets through "
        "only a name with no such word.")
MARK_NOT_ENOUGH = ("{action} is marked read-only by the provider, but the mark alone is not enough: a feed runs a marked "
                   "action only when its name, after its app's name, begins with one of " + _READ_WORDS_SAID
                   + ", or ends with one of them, query or report.")
NO_READ_WORD = ("{action} does not begin with a word that says it reads, and the provider does not mark it as "
                "read-only either: a feed runs only an action whose name, after its app's name, begins with one of "
                + _READ_WORDS_SAID + ", or one the provider marks as read-only whose name ends with one of them, "
                "query or report.")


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


def _listed(word: str, words: FrozenSet[str]) -> Optional[str]:
    """The word of ``words`` that ``word`` is, as written or with a version written onto it (``deletev1``), or
    None."""
    if word in words:
        return word
    versioned = _VERSIONED.fullmatch(word)
    if versioned is not None and versioned.group(1) in words:
        return versioned.group(1)
    return None


def change_verb(word: str) -> Optional[str]:
    """The change verb ``word`` is (``delete`` of ``delete`` or of ``deletev1``), or None."""
    return _listed(word, CHANGE_VERBS)


def act_word(word: str) -> Optional[str]:
    """The act word ``word`` is (``test`` of ``test`` or of ``testv2``), or None."""
    return _listed(word, ACT_WORDS)


def _first(words: Tuple[str, ...], which: Callable[[str], Optional[str]]) -> Optional[str]:
    """The first of ``words`` that ``which`` names, as it names it, or None."""
    return next((named for named in map(which, words) if named is not None), None)


def _ends_with_a_read_word(own: Tuple[str, ...]) -> bool:
    """Whether the last of the action's own words ``own`` is a read word, ``MARK_READ_WORDS`` included (check 3)."""
    return bool(own) and own[-1] in READ_WORDS | READ_FORMS | MARK_READ_WORDS


def _acts(own: Tuple[str, ...]) -> Optional[str]:
    """The act word among the action's own words ``own``, or None. A report's name is read by ``_report_acts``."""
    return _report_acts(own) if own and own[-1] in REPORT_WORDS else _first(own, act_word)


def _report_acts(own: Tuple[str, ...]) -> Optional[str]:
    """The word of a report's name that says it does more than read: a change verb or an act word (``run`` apart),
    with a number written onto it too (``delete1``), or a first word of ``REPORT_MAKING_WORDS``."""
    plain = tuple(found.group(1) if (found := _NUMBERED.fullmatch(word)) else word for word in own)
    if plain[0] in REPORT_MAKING_WORDS:
        return plain[0]
    return next((word for word in plain if word in CHANGE_VERBS | ACT_WORDS - REPORT_ACT_WORDS), None)


def _marked_read_problem(text: str, own: Tuple[str, ...], tags: Any) -> Optional[str]:
    """Check 3 for a name that does not begin with a read word: refused without the provider's read mark; with it,
    refused for an act word among the action's own words ``own``, then for a last word that is no read word."""
    if not read_mark(tags):
        return NO_READ_WORD.format(action=text)
    word = _acts(own)
    if word is not None:
        return ACTS.format(action=text, word=word)
    return None if _ends_with_a_read_word(own) else MARK_NOT_ENOUGH.format(action=text)


def read_only_problem(action: str, app: str, tags: Any) -> Optional[str]:
    """None when the action reads by the module docstring's three checks: no change mark in ``tags``, no change
    verb in its name, and its name begins with a read word after ``app``'s own words, or ``tags`` hold the
    provider's read mark, no act word is among its own words and the last of them is a read word; or it is one of
    ``NAMED_READS``. Otherwise the
    sentence of the first check that fails."""
    text = str(action or "").upper()
    does = change_mark(tags)
    if does is not None:
        return MARKED.format(action=text, does=does)
    verb = _first(name_words(text), change_verb)
    if verb is not None:
        return CHANGES.format(action=text, word=verb)
    own = own_words(text, app)
    if (own and own[0] in READ_WORDS | READ_FORMS) or text.strip() in NAMED_READS:
        return None
    return _marked_read_problem(text, own, tags)


__all__ = ["ACT_WORDS", "CHANGE_MARKS", "CHANGE_VERBS", "MARK_READ_WORDS", "NAMED_READS", "READ_FORMS", "READ_MARK", "READ_WORDS",
           "REPORT_ACT_WORDS", "REPORT_MAKING_WORDS", "REPORT_WORDS", "act_word", "change_mark", "change_verb", "marks_of", "name_words",
           "own_words", "read_mark", "read_only_problem"]
