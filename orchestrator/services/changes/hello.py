"""PRD-316 §11.1: what an Executor says it allows (``automatos.executor-hello.v1``).

Template names and limits, so an agent knows what it can ask for; and the ids of the keys it knows, so a card can
say when a person's key is not registered there yet. It never carries a patch, a query or a credential, and nothing
here widens what the Executor allows: it checks every change against its own configuration again.
"""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Mapping, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from services.changes.canonical import domain_hash

SCHEMA = "automatos.executor-hello.v1"
ID_MAX = 256
TEXT_MAX = 512
MAX_ENTRIES = 200
Risk = Literal["low", "medium", "high"]


class _Strict(BaseModel):
    """No field the contract does not name, and no value changed into another kind."""

    model_config = ConfigDict(extra="forbid", strict=True)


class HelloParam(_Strict):
    """One value a template takes, and its limits."""

    name: str = Field(min_length=1, max_length=TEXT_MAX)
    type: Literal["int", "enum", "string"]
    min: Optional[int] = None
    max: Optional[int] = None
    values: Optional[List[str]] = Field(default=None, max_length=MAX_ENTRIES)
    pattern: Optional[str] = Field(default=None, max_length=TEXT_MAX)
    max_length: Optional[int] = None

    @model_validator(mode="after")
    def _says_its_limits(self) -> "HelloParam":
        """Each kind of value names the limits it has, so an asker can be told them."""
        needed = {"int": (self.min, self.max), "enum": (self.values,), "string": (self.pattern, self.max_length)}[self.type]
        if any(limit is None for limit in needed):
            raise ValueError(f"the value {self.name} does not say its limits")
        return self


class HelloPassIf(_Strict):
    """The pass conditions a template allows."""

    ops: List[str] = Field(min_length=1, max_length=8)
    threshold_min: str = Field(max_length=64)
    threshold_max: str = Field(max_length=64)


class HelloWindow(_Strict):
    """How long a template's check may run, in seconds."""

    min: int
    max: int


class HelloTemplate(_Strict):
    """One kind of change the Executor allows."""

    name: str = Field(min_length=1, max_length=TEXT_MAX)
    adapter: str = Field(min_length=1, max_length=TEXT_MAX)
    risk: Risk
    resources: List[str] = Field(min_length=1, max_length=MAX_ENTRIES)
    path_globs: List[str] = Field(min_length=1, max_length=MAX_ENTRIES)
    params: List[HelloParam] = Field(max_length=MAX_ENTRIES)
    pass_if: HelloPassIf
    window_seconds: HelloWindow


class HelloKey(_Strict):
    """A key the Executor knows, whose it is and what it may approve."""

    keyid: str = Field(min_length=1, max_length=ID_MAX)
    subject: str = Field(min_length=1, max_length=ID_MAX)
    max_risk: Risk
    templates: List[str] = Field(min_length=1, max_length=MAX_ENTRIES)


class Hello(_Strict):
    """An Executor's introduction."""

    model_config = ConfigDict(extra="forbid", strict=True, populate_by_name=True)

    kind: Literal["automatos.executor-hello.v1"] = Field(alias="schema")
    executor_id: str = Field(min_length=1, max_length=ID_MAX)
    paused: bool
    max_grant_ttl_seconds: int = Field(ge=1)
    high_risk_approvers: int = Field(ge=1, le=8)
    approver_keys: List[HelloKey] = Field(max_length=MAX_ENTRIES)
    templates: List[HelloTemplate] = Field(max_length=MAX_ENTRIES)


def digest_of(body: Mapping[str, Any]) -> str:
    """The digest the Executor names its hello by, over the body exactly as it was sent."""
    return domain_hash(SCHEMA, dict(body))


def template_named(hello: Optional[Mapping[str, Any]], name: str) -> Optional[Dict[str, Any]]:
    """The template ``name`` in a stored hello, or None."""
    return next((t for t in (hello or {}).get("templates", []) if t["name"] == name), None)


def key_in(hello: Optional[Mapping[str, Any]], keyid: str) -> Optional[Dict[str, Any]]:
    """The key ``keyid`` in a stored hello, or None: the Executor does not know it yet."""
    return next((k for k in (hello or {}).get("approver_keys", []) if k["keyid"] == keyid), None)


def may_approve(key: Mapping[str, Any], template: str, risk: str) -> bool:
    """Whether the Executor would count this key for a change of this kind and risk."""
    ranks = ("low", "medium", "high")
    return ("*" in key["templates"] or template in key["templates"]) and ranks.index(risk) <= ranks.index(key["max_risk"])
