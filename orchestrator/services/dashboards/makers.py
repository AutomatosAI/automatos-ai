"""PRD-300 §5.4 (the owner's decision of 15 Dec 2026): a dashboard made by a server key or an agent, not a person.

A dashboard used to be a person's alone. A server key holding ``dashboards:write`` and an agent working a ticket, a
schedule, a Mission or a Playbook now make and change them too. This module says who such a caller is and how the
services judge and record it:

* ``MakerCaller`` is a ``PageCaller`` with no person (``user_id`` None), the standing of a workspace manager, and the
  ``Maker`` behind it: the key or the agent, with its name. The services need no second rule: ``access.manages``
  reads the standing, and what decides that a caller has it is the key's scope (the route's gate, the action's scope)
  or the server's mark on an agent's own run (``modules.tools.discovery.dashboard_standing``), never a parameter.
* **The record.** A key or an agent has no ``users`` row, so a dashboard or a version it saves names no person. The
  act's audit row does name it: ``actor_type`` is the maker's kind and ``details.maker`` its id and name
  (``services.dashboards.audit``), from which the history reads who saved what (``services.dashboards.authors``).
* **Approval stays a person's.** Where the edition asks for approval, a maker's version waits like any other
  (``access.check_author_known`` accepts a maker as a known author) and a manager decides it; a maker decides none.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from core.auth.server_key_gate import API_KEY_FILER
from modules.policy.roles import WorkspaceRole
from services.module_host.module_pages import PageCaller

MAKER_AGENT = "agent"
MAKER_KEY = API_KEY_FILER
MAKER_KINDS = (MAKER_AGENT, MAKER_KEY)
MAKER_STANDING = WorkspaceRole.ADMIN.value
MAKER_KEY_IN_DETAILS = "maker"
SHOWN_AS = {MAKER_AGENT: "{name} (agent)", MAKER_KEY: "{name} (server key)"}
UNNAMED = {MAKER_AGENT: "An agent", MAKER_KEY: "A server key"}


@dataclass(frozen=True)
class Maker:
    """A server key or an agent: its kind, its id (``sdk:<key id>`` or the agent's id) and its name, if found."""

    kind: str
    id: str
    name: Optional[str] = None


@dataclass(frozen=True)
class MakerCaller(PageCaller):
    """A caller that is a key or an agent (module docstring): no person, a manager's standing, and its maker."""

    maker: Maker


def maker_caller(workspace_id: Any, maker: Maker) -> MakerCaller:
    """The caller ``maker`` is to the dashboards services, in its own workspace."""
    return MakerCaller(workspace_id=workspace_id, user_id=None, role=MAKER_STANDING, maker=maker)


def maker_of(caller: PageCaller) -> Optional[Maker]:
    """The key or the agent behind ``caller``; None when the caller is a person (or nobody)."""
    return caller.maker if isinstance(caller, MakerCaller) else None


def maker_details(maker: Maker) -> Dict[str, Any]:
    """What an audit row's details keep of a maker, as plain data."""
    return {MAKER_KEY_IN_DETAILS: {"kind": maker.kind, "id": maker.id, "name": maker.name}}


def shown_as(kind: Any, name: Any) -> Optional[str]:
    """How an answer names a maker: its name and what it is, or only what it is when its name is not known."""
    if kind not in SHOWN_AS:
        return None
    return SHOWN_AS[kind].format(name=name) if isinstance(name, str) and name.strip() else UNNAMED[kind]


__all__ = ["MAKER_AGENT", "MAKER_KEY", "MAKER_KEY_IN_DETAILS", "MAKER_KINDS", "MAKER_STANDING", "Maker", "MakerCaller",
           "maker_caller", "maker_details", "maker_of", "shown_as"]
