"""How an operation of a pack is offered to workflows as a check: a fixed call with no model in between (PRD-320 US-303).

The pack says it all, so no vendor needs code of ours: what the call is called, which parts of the answer it gives, and, for a
record whose status can approve something, who set that status. An operation that changes something also says which workspace
permission it needs, and how to ask whether the change is there already.

A path is field names joined by dots. Where a field holds a list, the path goes on in each of its records."""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, Iterator, List, Literal, Mapping, Optional, Tuple, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

FIELD_PATH = re.compile(r"[A-Za-z0-9_-]+(\.[A-Za-z0-9_-]+)*")
PART_NAME = re.compile(r"[a-z][a-z0-9-]{0,62}")
IN_BRACES = re.compile(r"\{([^{}]*)\}")
PERMISSION = r"^[a-z_]+:[a-z_]+$"
Scalar = Union[bool, int, float, str]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


def _plain(*paths: str) -> None:
    bad = [path for path in paths if not FIELD_PATH.fullmatch(path)]
    if bad:
        raise ValueError(f"field paths {bad} must be field names joined by dots")


class Part(Strict):
    """One part of the answer that a workflow can use. ``utc``: a time that is written with no zone is in UTC."""

    kind: Literal["text", "number", "yes/no", "time"] = "text"
    path: str = Field(max_length=200)
    utc: bool = False

    @model_validator(mode="after")
    def _is_plain(self) -> "Part":
        _plain(self.path)
        return self


class Asks(Strict):
    """Another read of the same tool, about the same record. ``inputs`` gives a parameter one of the check's own inputs, and
    ``fields`` gives it a field of the record."""

    operation: str
    inputs: Dict[str, str] = Field(default_factory=dict, max_length=10)
    fields: Dict[str, str] = Field(default_factory=dict, max_length=10)

    @model_validator(mode="after")
    def _are_plain(self) -> "Asks":
        _plain(*self.fields.values())
        return self


class Who(Asks):
    """An account. ``where``: only records with these values count. ``newest_first``: only the first that counts matters, and not
    each of them. ``not_after``: with that, nobody is meant when a newer record has one of these values, because what the account did was
    done before that."""

    path: str = Field(max_length=200)
    where: Dict[str, Scalar] = Field(default_factory=dict, max_length=10)
    newest_first: bool = False
    not_after: Dict[str, Tuple[Scalar, ...]] = Field(default_factory=dict, max_length=5)

    @model_validator(mode="after")
    def _is_plain(self) -> "Who":
        _plain(self.path, *self.where, *self.not_after)
        if self.not_after and not self.newest_first:
            raise ValueError("not_after needs newest_first")
        return self


class TicketRecord(Strict):
    """What makes the record one whose status can approve something: the texts that say what it is about, who set its status, and
    which account the pack itself signs in with. A status that this account set never counts."""

    says: Tuple[str, ...] = Field(min_length=1, max_length=10)
    set_by: Who
    own_account: Who

    @model_validator(mode="after")
    def _are_plain(self) -> "TicketRecord":
        _plain(*self.says)
        return self


class Already(Asks):
    """How to ask whether the change is there. It is when every field in ``when`` has this value, and ``gives`` is then where each
    part of the check's answer is."""

    when: Dict[str, Scalar] = Field(min_length=1, max_length=10)
    gives: Dict[str, str] = Field(max_length=20)

    @model_validator(mode="after")
    def _is_plain(self) -> "Already":
        _plain(*self.when, *self.gives.values())
        return self


class PackCheck(Strict):
    title: str = Field(min_length=1, max_length=120)
    says: str = Field(min_length=1, max_length=300)
    gives: Dict[str, Part] = Field(min_length=1, max_length=20)
    # For each of these inputs, the field of the record that must say the same. Another record is refused, whatever was asked for.
    matches: Dict[str, str] = Field(default_factory=dict, max_length=10)
    ticket: Optional[TicketRecord] = None
    permission: Optional[str] = Field(default=None, pattern=PERMISSION)
    already: Optional[Already] = None

    @model_validator(mode="after")
    def _agrees(self) -> "PackCheck":
        bad = [name for name in self.gives if not PART_NAME.fullmatch(name)]
        if bad:
            raise ValueError(f"names {bad} in gives must be small letters, numbers and dashes")
        _plain(*self.matches.values())
        if self.ticket is not None and not self.matches:
            raise ValueError("a ticket says in matches which field must be the one that was asked for")
        if self.already is not None and set(self.already.gives) != set(self.gives):
            raise ValueError("already.gives must name each part in gives, and nothing else")
        return self


def input_schemas(operation: Any) -> Dict[str, Mapping[str, Any]]:
    """What the check takes: each parameter and each part of the body that the operation has to be given."""
    found: Dict[str, Mapping[str, Any]] = {name: operation.parameters.properties[name].as_json_schema() for name in operation.parameters.required}
    body = operation.body or {}
    return {**found, **{name: body.get("properties", {}).get(name, {}) for name in body.get("required", ())}}


def why_not(operation: Any, others: Mapping[str, Any]) -> Optional[str]:
    """What is wrong with this operation's ``check``, among the ``others`` of its tool."""
    check: PackCheck = operation.check
    takes, reads = input_schemas(operation), operation.method == "GET" and operation.effective_risk == "read"
    shared = set(operation.parameters.required) & set((operation.body or {}).get("required", ()))
    if shared or any(schema.get("type") not in ("string", "integer", "number", "boolean") for schema in takes.values()):
        return "each thing it needs must have a name of its own, and be one plain value"
    unknown = [name for name in (*IN_BRACES.findall(check.says), *check.matches) if name not in takes]
    if unknown:
        return f"says or matches names {unknown}, which it does not take"
    if reads and (check.permission or check.already) or not reads and not (check.permission and check.already):
        return "one that changes something names the permission it needs and how to ask whether it is there already, and one that reads names neither"
    if check.ticket and not reads:
        return "only a read can be a ticket"
    parts = [*(part.path for part in check.gives.values()), *check.matches.values(), *(check.ticket.says if check.ticket else ())]
    dropped = _not_kept(operation, parts)
    if dropped:
        return f"response.keep does not keep {dropped}"
    asked: List[Asks] = [one for one in (check.already, *((check.ticket.set_by, check.ticket.own_account) if check.ticket else ())) if one]
    return next((why for one in asked if (why := _why_it_cannot_ask(one, operation, others, takes))), None)


def _not_kept(operation: Any, paths: Iterable[str]) -> List[str]:
    return [path for path in paths if not any(path == kept or path.startswith(f"{kept}.") for kept in operation.response.keep)]


def _why_it_cannot_ask(one: Asks, operation: Any, others: Mapping[str, Any], takes: Mapping[str, Any]) -> Optional[str]:
    other = others.get(one.operation)
    if other is None or other.method != "GET" or other.effective_risk != "read":
        return f"'{one.operation}' is not a read of the same tool"
    given = [*one.inputs, *one.fields]
    if len(set(given)) != len(given) or not set(other.parameters.required) <= set(given) <= set(other.parameters.properties):
        return f"'{one.operation}' needs {list(other.parameters.required)}, and is given {given}"
    missing = [name for name in one.inputs.values() if name not in takes]
    if missing:
        return f"'{one.operation}' is given {missing}, which the check does not take"
    paths = [one.path, *one.where] if isinstance(one, Who) else [*one.when, *one.gives.values()] if isinstance(one, Already) else []
    dropped = [*_not_kept(operation, one.fields.values()), *_not_kept(other, paths)]
    return f"response.keep does not keep {dropped}" if dropped else None


def values_at(record: Any, path: str) -> Iterator[Any]:
    """Every value at ``path``, going into each record of a list on the way."""
    if isinstance(record, list):
        for one in record:
            yield from values_at(one, path)
        return
    if not path:
        yield record
        return
    first, _, rest = path.partition(".")
    if isinstance(record, Mapping) and first in record:
        yield from values_at(record[first], rest)


def has(record: Any, where: Mapping[str, Scalar]) -> bool:
    return all(any(type(found) is type(value) and found == value for found in values_at(record, path)) for path, value in where.items())


__all__ = ["Already", "Asks", "PackCheck", "Part", "Strict", "TicketRecord", "Who", "has", "input_schemas", "values_at", "why_not"]
