"""The words of the format: which fields a workflow, a step, an approval and a wait may have."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Tuple

MAX_BYTES = 256 * 1024
MAX_NODES = 20_000
MAX_DEPTH = 24
MAX_STEPS = 100
MAX_NAME = 63
MAX_TEXT = 4_000
MAX_GROUP = 255  # characters in the name of one
MAX_PEOPLE = 20
MAX_YESES = 100  # that one approval asks for
MAX_ITEMS = 500  # that one step goes through
AT_ONCE, MOST_AT_ONCE = 5, 20

NAME = re.compile(rf"[a-z][a-z0-9-]{{0,{MAX_NAME - 1}}}")
FIELD_NAME = re.compile(rf"[a-z][a-z0-9_-]{{0,{MAX_NAME - 1}}}")
REF = re.compile(r"\$\{([\w-]+(?:\.[\w-]+)*)\}")
LENGTH = re.compile(r"(\d{1,6})([smhd])")
SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400}

TOP = ("name", "title", "about", "facts", "starts", "steps")
KINDS = ("agent", "people", "check", "approval", "wait", "wait_for_signal", "tell", "transform", "repeat")
COMMON = ("id", "title", "after", "when")
EACH = ("for_each", "at_once")
# Which fields go with which kind of step. Anything else on that step is a mistake, not something to ignore.
GOES_WITH = {"agent": ("does", "gives", "sandbox", "without_approval", *EACH, "may_fail"),
             "people": ("does", "gives", "changes", "without_approval"),
             "check": ("with", "account", "gives", "until", "give_up_after", "expect", "undoes", "may_fail", "without_approval", *EACH),
             "approval": ("valid_for", "sensitivity"),
             "wait": (),
             "wait_for_signal": ("gives", "may_fail"),
             "tell": ("says",),
             "transform": ("gives",),
             "repeat": ("gives", "may_fail")}
SANDBOX = ("app", "branch", "write")
FLAGS = ("changes", "without_approval", "may_fail")
NEEDS = {"agent": ("does",), "people": ("does",), "check": (), "approval": (), "wait": (),
         "wait_for_signal": (), "tell": ("says",), "transform": (), "repeat": ()}
# What one line of an approval can be, and what goes with each.
SOURCES = {"from": ("count", "requester_may_approve"), "one_from_each": ("requester_may_approve",),
           "ticket": ("with", "approved_when", "refused_when"), "standing_rule": ()}
MAX_TICKETS = 10  # and standing rules, that one approval asks
WAIT = ("for", "until", "no_later_than")
ROLES = ("owner", "admin", "editor", "viewer")  # each may do all that the next one may
ITEM = "item"
RESERVED = ("about", ITEM)

# Bounded ``repeat`` loop format constants (PRD-324 US-103); live here in ``format.spec``
# so ``format.shape`` and ``format.meaning`` never import upward from ``services.workflow_engine.repeat``.
REPEAT_MIN_ATTEMPTS = 1
REPEAT_MAX_ATTEMPTS = 10
REPEAT_MAX_BODY_STEPS = 15
REPEAT_ON_EXHAUSTED_FAIL = "fail"
REPEAT_ON_EXHAUSTED_CONTINUE = "continue"
REPEAT_ON_EXHAUSTED = (REPEAT_ON_EXHAUSTED_FAIL, REPEAT_ON_EXHAUSTED_CONTINUE)
REPEAT_LOOP_CONTEXT = ("attempt", "max_attempts", "previous_error")
REPEAT_BUILTIN_GIVES: Mapping[str, Any] = {
    "attempts": "number",
    "succeeded": "yes/no",
    "last_error": "text",
}


@dataclass(frozen=True)
class CheckSpec:
    """What the format has to know of a check: its typed inputs and answer, and what it does to the world.

    ``changes``: it changes something outside this workspace, so an approval has to come before it.
    ``reverses``: the checks whose change this one puts back.
    ``ticket``: the status of what it reads can be an approval.
    ``signed``: people sign the change itself, somewhere else, and nothing else stands in for that. So it needs no approval before it.
    ``optional_takes``: optional typed inputs accepted in addition to required ``takes``.
    """

    takes: Mapping[str, Any]
    gives: Mapping[str, Any]
    changes: bool = False
    reverses: Tuple[str, ...] = ()
    ticket: bool = False
    signed: bool = False
    optional_takes: Mapping[str, Any] = field(default_factory=dict)


Catalogue = Mapping[str, CheckSpec]
Step = Dict[str, Any]
Body = Dict[str, Any]
Steps = Dict[str, Step]


def kind_of(step: Step) -> str:
    return next(kind for kind in KINDS if kind in step)


COMPOSIO_PREFIX = "composio."


def is_composio_check_name(name: str) -> bool:
    return isinstance(name, str) and name.startswith(COMPOSIO_PREFIX)
