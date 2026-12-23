"""Who is behind the request being served, for the audit row it writes (PRD-313 US-102).

Every sign-in lane hands its context to :func:`hold_principal` once the caller is known. It is kept on
the request's own scope, and :func:`release` drops it when the request ends. A context variable of its
own would not do: a task or a scheduler started during a request copies the context it starts in and
keeps it, so a job that runs at night would be recorded as whoever last touched the scheduler. After
the request, nobody is named.

An agent's tool call holds its agent the same way (:func:`acting_for`), and drops it when the call ends.
:func:`acting` answers with the agent first, then the request's caller, then the system.
"""
from __future__ import annotations

import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterator, List, Mapping, MutableMapping, Optional

from core.monitoring.automatos_logging import http_scope_var

ACTOR_PERSON = "user"
ACTOR_AGENT = "agent"
ACTOR_KEY = "api_key"
ACTOR_SYSTEM = "system"
ASKED_BY = "asked_by"
AGENT_ID = "agent_id"
TRACE_ID = "trace_id"
_TRACE = re.compile(r"[A-Za-z0-9_.:/-]{1,200}")

_PRINCIPAL = "automatos.audit_principal"
_USER_AGENT_HEADER = "user-agent"
# A list, emptied when the call ends: a task started inside it keeps the variable, but not the agent.
_AGENT: ContextVar[Optional[List["Actor"]]] = ContextVar("audit_acting_agent", default=None)


@dataclass(frozen=True)
class Actor:
    """An audit row's answer to "who": the person where there is one, their address and browser, and in
    ``details`` the key or agent that acted when no person did."""

    actor_type: str = ACTOR_SYSTEM
    user_id: Optional[int] = None
    ip_address: Optional[str] = None
    user_agent: Optional[str] = None
    details: Mapping[str, Any] = field(default_factory=dict)


def hold_principal(ctx: Any) -> None:
    """Remember the request's signed-in caller. Outside a request there is nothing to remember it on."""
    scope = http_scope_var.get()
    if scope is not None:
        scope[_PRINCIPAL] = {"ctx": ctx}


def release(scope: MutableMapping[str, Any]) -> None:
    """The request has ended: work it left behind is no longer this person's."""
    scope.pop(_PRINCIPAL, None)


def request_actor(db: Any) -> Optional[Actor]:
    """The caller of the request being served, or None outside a signed-in request. ``db`` looks up the
    person's ``users.id``, once it is found; a caller with none is a key, or the system."""
    scope = http_scope_var.get()
    held = scope.get(_PRINCIPAL) if scope is not None else None
    if held is None:
        return None
    if "actor" in held:
        return held["actor"]
    actor = _actor_of(db, held["ctx"], scope)
    if actor.user_id is not None:  # a first sign-in may add their row later in the same request
        held["actor"] = actor
    return actor


def request_workspace() -> Any:
    """The workspace the signed-in request is for, or None."""
    scope = http_scope_var.get()
    held = scope.get(_PRINCIPAL) if scope is not None else None
    return getattr(held["ctx"], "workspace_id", None) if held is not None else None


def trace_name(value: Any) -> Optional[str]:
    """A trace or approval id as a row may hold it. One that holds anything but an id's characters is left
    out: a part of it can come from the outside."""
    said = str(value) if value is not None else ""
    return said if _TRACE.fullmatch(said) else None


@contextmanager
def acting_for(agent_id: int, user_id: Optional[int], trace_id: Optional[str]) -> Iterator[None]:
    """For the length of an agent's tool call: what it changes is the agent's doing, for the person whose
    turn it is (``user_id``, None when it is nobody's)."""
    trace = trace_name(trace_id)
    details = {AGENT_ID: agent_id, **({TRACE_ID: trace} if trace else {})}
    held = [Actor(ACTOR_AGENT, user_id, details=details)]
    token = _AGENT.set(held)
    try:
        yield
    finally:
        held.clear()
        _AGENT.reset(token)


def held_agent() -> Optional[Actor]:
    """The agent whose tool is running, or None."""
    held = _AGENT.get()
    return held[0] if held else None


def acting(db: Any) -> Actor:
    """Who is making the change being saved: an agent's tool call, else the request's caller, else the system.
    An agent answering a person in a request carries that request's address and browser."""
    agent, asked = held_agent(), request_actor(db)
    if agent is None:
        return asked or Actor()
    if asked is None or (asked.actor_type != ACTOR_KEY and (asked.user_id is None or asked.user_id != agent.user_id)):
        return agent
    return replace(agent, ip_address=asked.ip_address, user_agent=asked.user_agent,
                   details={**asked.details, **agent.details})  # a key that asked the agent is named


def _actor_of(db: Any, ctx: Any, scope: MutableMapping[str, Any]) -> Actor:
    from core.auth.principal import resolve_user_pk

    user_id = resolve_user_pk(db, ctx)
    browser = _browser(scope)
    if user_id is not None:
        return Actor(ACTOR_PERSON, user_id, **browser)
    if getattr(ctx, "api_key_id", None):
        return Actor(ACTOR_KEY, None, **browser, details={ASKED_BY: str(ctx.user.id)})
    return Actor(ACTOR_SYSTEM, None, **browser)


def _browser(scope: MutableMapping[str, Any]) -> Dict[str, Optional[str]]:
    """The caller's address and browser, as every other audit row records them."""
    from starlette.requests import Request

    from core.auth.session_audit import browser_fields
    from core.security.client_ip import client_ip

    request = Request(scope)
    address, agent = browser_fields(client_ip(request), request.headers.get(_USER_AGENT_HEADER))
    return {"ip_address": address, "user_agent": agent}


__all__ = ["ACTOR_AGENT", "ACTOR_KEY", "ACTOR_PERSON", "ACTOR_SYSTEM", "AGENT_ID", "ASKED_BY", "Actor", "TRACE_ID",
           "acting", "acting_for", "held_agent", "hold_principal", "release", "request_actor", "request_workspace"]
