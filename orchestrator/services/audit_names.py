"""PRD-313 US-201: whether an audit row's content names somebody.

A row says what happened to a thing, and now and then the thing is a person, or its details hold one: an email
address that was invited, the account number of a member who was removed. ``Named`` knows the ways one person
can be named, and ``is_in`` reads a row for them. An address or a sign-in id is theirs wherever it is found. A
number, a name or a workspace's own id for a customer counts only where one is expected: it may be some other
thing's too, and nobody should be able to empty an agent's rows by asking for a customer called ``Ada``. A name
counts only in the workspaces the person was part of: in another it is somebody else's.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any, FrozenSet, List, Mapping, Optional

# A row's kind of thing whose id is a person's account number, and the one member action that uses it too.
ACCOUNT, MEMBER, MEMBER_BY_ACCOUNT = "user", "member", "member:added_from_waiting"
_PERSON_TYPES = frozenset({"user", "person"})
_SUBJECT_TYPES = frozenset({"subject", "customer", "end_user", "contact", "visitor"})
# The kinds of thing whose own name is a person's.
_NAMED_AFTER_THEM = _PERSON_TYPES | {MEMBER, "invitation"}
_PEOPLE = "user|person|owner|reviewer|assignee|approver|member|author"
_WHICH = r"(?:(?:new|old|previous|current)_)?"
# Keys are read in ``snake_case``. How ``details`` says that a number is an account's: ``removed_user_id``,
# ``newOwnerUserId``, ``created_by``, a plain ``owner``. Never ``max_users``.
_ACCOUNT_KEY = re.compile(rf"(?:\w+_)?(?:{_PEOPLE})_ids?|{_WHICH}(?:{_PEOPLE})s?|\w+_by(?:_ids?)?")
_SUBJECT_KEY = re.compile(r"(?:\w+_)?(?:subject|customer|end_?user|contact|visitor)_ids?|(?:subject|customer|end_?user|contact|visitor)s?")
_NAME_KEY = re.compile(rf"(?:\w+_)?(?:{_PEOPLE})_names?|{_WHICH}(?:{_PEOPLE})s?|\w+_by(?:_names?)?|(?:user|full|display)_?name")
_HUMP = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
# ``dave@x.com`` is in ``CV of dave@x.com.pdf`` and not in ``dave@x.com.au``.
_FILE = "pdf|docx?|xlsx?|pptx?|csv|tsv|txt|md|rtf|html?|json|xml|ya?ml|eml|msg|png|jpe?g|gif|webp|zip"
# A change is written {"owner": {"from": …, "to": …}}: the key above says what the values are.
# The thing whose history somebody read (``audit_state``).
LOOKED_FOR = "thing"
_MEMBERSHIP = "membership_id"
_SIDES = frozenset({"from", "to", "before", "after", "old", "new"})


@dataclass(frozen=True)
class Named:
    """``words`` (lower case) are theirs alone, wherever they are found: an email address, a sign-in id. A
    ``name`` or a username counts only where a name is expected, and an ``account`` or ``subject`` number
    only where an id of that kind is."""

    words: FrozenSet[str] = frozenset()
    names: FrozenSet[str] = frozenset()
    account: Optional[int] = None
    memberships: FrozenSet[str] = frozenset()
    subjects: FrozenSet[str] = frozenset()
    workspaces: FrozenSet[str] = frozenset()  # where ``names`` are theirs
    as_written: FrozenSet[str] = frozenset()  # both, in their own capitals

    @cached_property
    def _theirs(self) -> Optional[re.Pattern[str]]:
        """Their words, and not a longer one that ends the same way (``notdave@x.com``)."""
        said = [*self.words, *([f"user:{self.account}"] if self.account is not None else []),
                *(f"{kind}:{subject}" for subject in self.subjects for kind in _SUBJECT_TYPES)]
        if not said:
            return None
        return re.compile(rf"(?<![\w.+%-])(?:{'|'.join(map(re.escape, said))})"
                          rf"(?![\w-]|\.(?!(?:{_FILE})\b)\w)", re.IGNORECASE)

    @property
    def ids(self) -> List[str]:
        """What a row's ``resource_id`` may be, for the first look in the database."""
        numbers = [str(self.account)] if self.account is not None else []
        return sorted({*self.memberships, *self.subjects, *self.words, *numbers})

    @property
    def said(self) -> List[str]:
        """What its text may hold, for the first look: as it is, and as JSON writes it. In their own capitals too,
        for a database that has no small letter for an ``É``."""
        plain = {*self.words, *self.names, *self.as_written, *(s for s in self.subjects if len(s) > 3)}
        return sorted(plain | {json.dumps(word, ensure_ascii=False)[1:-1] for word in plain})

    @property
    def numbers(self) -> List[str]:
        """Short ids, which the first look finds as whole words only."""
        short = {s for s in self.subjects if len(s) <= 3}
        return sorted({*short, *self.memberships, *([str(self.account)] if self.account is not None else [])})

    def is_in(self, row: Mapping[str, Any]) -> bool:
        kind = row["resource_type"] or ""
        named_here = replace(self, names=frozenset()) if str(row["workspace_id"]) not in self.workspaces and self.names else self
        return named_here._names(row, kind)

    def _names(self, row: Mapping[str, Any], kind: str) -> bool:
        return (self._is_the_thing(row, kind)
                or self._is_said(row["resource_name"], "user_name" if kind in _NAMED_AFTER_THEM else "")
                or self._is_told(row["details"], ""))

    def _is_the_thing(self, row: Mapping[str, Any], kind: str) -> bool:
        thing = row["resource_id"]
        if thing is None:
            return False
        if self._is_said(thing, "") or (thing in self.subjects and kind in _SUBJECT_TYPES):
            return True
        if kind == ACCOUNT or row["action"] == MEMBER_BY_ACCOUNT:
            return self.account is not None and thing == str(self.account)
        return kind == MEMBER and thing in self.memberships

    def _is_said(self, value: str, key: str) -> bool:
        if not isinstance(value, str):
            return False
        if self._theirs is not None and self._theirs.search(value):
            return True
        return _is(_NAME_KEY, key) and value.strip().lower() in self.names

    def _is_told(self, value: Any, key: str) -> bool:
        """Whether ``value``, found under ``key``, names them."""
        if isinstance(value, Mapping):
            return any(self._is_said(k, "") or self._is_told(v, _means(value, k, key)) for k, v in value.items())
        if isinstance(value, (list, tuple)):
            return any(self._is_told(each, key) for each in value)
        if value is None or isinstance(value, bool):
            return False
        if self.account is not None and str(value) == str(self.account) and _is(_ACCOUNT_KEY, key):
            return True
        if key == _MEMBERSHIP:
            return str(value) in self.memberships
        return (str(value) in self.subjects and _is(_SUBJECT_KEY, key)) or self._is_said(value, key)


def _is(kind: re.Pattern[str], key: str) -> bool:
    return kind.fullmatch(_HUMP.sub("_", key).lower()) is not None


def _means(told: Mapping[str, Any], key: str, above: str) -> str:
    """The key to read a value by: ``{"type": "user", "id": 7}`` holds a ``user_id``."""
    if key in _SIDES:
        return above
    if key == "subject_id" and str(told.get("subject_type")) not in {"None", *_SUBJECT_TYPES}:
        return key.removeprefix("subject_")  # an approval's subject is an agent, a task or a mission
    kinds = {str(told.get("type")), str(told.get("kind"))}
    if key == "id" and kinds & _PERSON_TYPES:
        return "user_id"
    if key == "id" and kinds & _SUBJECT_TYPES:
        return "subject_id"
    if key == "id" and MEMBER in kinds:
        return _MEMBERSHIP
    if key == "id" and above == LOOKED_FOR and "type" not in told:  # an id alone: whoever it is, they were looked for
        return "subject_id"
    return key


__all__ = ["LOOKED_FOR", "Named"]
