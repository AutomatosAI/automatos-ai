"""Who is behind the request being served, for the audit row it writes (PRD-313 US-102).

Every sign-in lane hands its context to :func:`hold_principal` once the caller is known. It is kept on
the request's own scope, and :func:`release` drops it when the request ends. A context variable of its
own would not do: a task or a scheduler started during a request copies the context it starts in and
keeps it, so a job that runs at night would be recorded as whoever last touched the scheduler. After
the request, nobody is named.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, MutableMapping, Optional

from core.monitoring.automatos_logging import http_scope_var

ACTOR_PERSON = "user"
ACTOR_AGENT = "agent"
ACTOR_KEY = "api_key"
ACTOR_SYSTEM = "system"
ASKED_BY = "asked_by"

_PRINCIPAL = "automatos.audit_principal"
_USER_AGENT_HEADER = "user-agent"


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


__all__ = ["ACTOR_AGENT", "ACTOR_KEY", "ACTOR_PERSON", "ACTOR_SYSTEM", "ASKED_BY", "Actor", "hold_principal",
           "release", "request_actor"]
