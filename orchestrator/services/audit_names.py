"""PRD-313 US-201: whether an audit row's content names somebody.

A row says what happened to a thing, and now and then the thing is a person, or its details hold one: an email
address that was invited, the account number of a member who was removed. ``Named`` knows the ways one person
can be named, and ``is_in`` reads a row for them. An address or a sign-in id is theirs wherever it is found. A
number, a name or a workspace's own id for a customer counts only where one is expected: it may be some other
thing's too, and nobody should be able to empty an agent's rows by asking for a customer called ``Ada``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cached_property
from typing import Any, FrozenSet, List, Mapping, Optional

# A row's kind of thing whose id is a person's account number, and the one member action that uses it too.
ACCOUNT, MEMBER, MEMBER_BY_ACCOUNT = "user", "member", "member:added_from_waiting"
_PERSON_TYPES = frozenset({"user", "person"})
_SUBJECT_TYPES = frozenset({"subject", "customer", "end_user", "contact", "visitor", "external"})
# How ``details`` says that a number is an account's: ``removed_user_id``, ``newOwnerUserId``, ``created_by``.
_ACCOUNT_KEY = re.compile(r"(user|person|owner|reviewer|assignee|approver|_by|By)s?(_?ids?|Ids?)?$", re.IGNORECASE)
_SUBJECT_KEY = re.compile(r"(subject|customer|end_?user|contact|visitor|external)s?(_?ids?)?$", re.IGNORECASE)
_NAME_KEY = re.compile(r"(name|user|person|member|owner|reviewer|assignee|approver|author|_by|By)s?$", re.IGNORECASE)
# A change is written {"owner": {"from": …, "to": …}}: the key above says what the values are.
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

    @cached_property
    def _theirs(self) -> Optional[re.Pattern[str]]:
        """Their words, and not a longer one that ends the same way (``notdave@x.com``)."""
        said = [*self.words, *([f"user:{self.account}"] if self.account is not None else []),
                *(f"{kind}:{subject}" for subject in self.subjects for kind in _SUBJECT_TYPES)]
        if not said:
            return None
        return re.compile(rf"(?<![\w.+%-])(?:{'|'.join(map(re.escape, said))})(?![\w-])", re.IGNORECASE)

    @property
    def ids(self) -> List[str]:
        """What a row's ``resource_id`` may be, for the first look in the database."""
        numbers = [str(self.account)] if self.account is not None else []
        return sorted({*self.memberships, *self.subjects, *self.words, *numbers})

    @property
    def said(self) -> List[str]:
        """What its text may hold, for the first look."""
        return sorted({word.lower() for word in (*self.words, *self.names, *(s for s in self.subjects if len(s) > 3))})

    @property
    def numbers(self) -> List[str]:
        """Short ids, which the first look finds as whole words only."""
        short = {s for s in self.subjects if len(s) <= 3}
        return sorted({*short, *([str(self.account)] if self.account is not None else [])})

    def is_in(self, row: Mapping[str, Any]) -> bool:
        return self._is_the_thing(row) or self._is_said(row["resource_name"], "name") or self._is_told(row["details"], "")

    def _is_the_thing(self, row: Mapping[str, Any]) -> bool:
        kind, thing = row["resource_type"] or "", row["resource_id"]
        if thing is None:
            return False
        if self._is_said(thing, "") or (thing in self.subjects and _SUBJECT_KEY.search(kind)):
            return True
        if kind == ACCOUNT or row["action"] == MEMBER_BY_ACCOUNT:
            return self.account is not None and thing == str(self.account)
        return kind == MEMBER and thing in self.memberships

    def _is_said(self, value: str, key: str) -> bool:
        if not isinstance(value, str):
            return False
        if self._theirs is not None and self._theirs.search(value):
            return True
        return bool(_NAME_KEY.search(key)) and value.strip().lower() in self.names

    def _is_told(self, value: Any, key: str) -> bool:
        """Whether ``value``, found under ``key``, names them."""
        if isinstance(value, Mapping):
            return any(self._is_said(k, "") or self._is_told(v, _means(value, k, key)) for k, v in value.items())
        if isinstance(value, (list, tuple)):
            return any(self._is_told(each, key) for each in value)
        if value is None or isinstance(value, bool):
            return False
        if self.account is not None and str(value) == str(self.account) and _ACCOUNT_KEY.search(key):
            return True
        return (str(value) in self.subjects and bool(_SUBJECT_KEY.search(key))) or self._is_said(value, key)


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
    return key


__all__ = ["Named"]
