"""PRD-193 S1/S2: the confirmation gate a platform call clears last, and (P256-FIX-RVW-9)
the ask it raises for an owner-only action.

Moved out of ``PlatformActionExecutor.clear``, the rule unchanged: an action that requires
confirmation, when neither the full-autonomy dial nor the instructing owner's or admin's
own turn skips the card, runs on a grant that said yes to this exact call (a destructive
grant is retired on use, single-use) and otherwise returns the ask with a pending grant
attached. Nothing is asked about a target that is not there (F091). Any error falls
closed to the ask.

The fix-wave review (P256-FIX-RVW-9): an editor's 'delete market' met this gate before
``owner_only.asks_the_owner_first``, so its card carried the raw ``agent_name``, no agent
bound and no question, and the click deleted the first agent whose name contained
'market'. What changed here: an owner-only call in a person's chat is asked about by
``owner_only.platform_ask`` (the agent and the mission bound, FX-008's question on the card,
a name two agents carry, or none, refused before any grant); on every lane, a call that
names its agent by name alone skips the grant consult (``names_the_agent_alone``) and its
plain card binds the agent's id, so the click runs on that id.

PRD-270 US-270-14g: the call this gate cleared then passes ``cloud_install_asks``, so Auto's
install of an Automatos Cloud item runs only on its own card's yes, the card showing what the
item will use, whatever the dial or the owner's turn.

PRD-300 (15 Dec 2026): a server key saves a dashboard with no card (``dashboard_standing.live_on_the_call``); since 23
Dec 2026 an agent's save asks on any work, whatever the dial (``an_agents_save_asks``), and each yes runs it once; a
person who could not make the save is refused before anybody is asked.
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Callable, Dict, NamedTuple, Optional

from modules.tools.discovery.agent_binding import bound_to_the_agent, names_the_agent_alone
from modules.tools.discovery.cloud_install_asks import cloud_install_asks
from modules.tools.discovery.dashboard_standing import an_agents_save_asks, live_on_the_call, refused_before_a_card
from modules.tools.discovery.owner_only import asks_its_person, is_owner_only, platform_ask
from services.rooms.ticket_handoff import is_room_handoff_context, room_ticket_asks

logger = logging.getLogger(__name__)

DESCRIPTION_SHOWN = 100  # characters of the action's description on the plain card


class _Call(NamedTuple):
    """The call at the gate, in this workspace."""

    db: Any
    workspace_id: Any
    action: str
    params: Any
    caller_context: Optional[Dict[str, Any]]


def asks_at_the_confirmation_gate(clear: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap PlatformActionExecutor.clear: after its definition, super-admin and admin
    gates, a call that must be confirmed runs on its grant or returns the ask."""
    @functools.wraps(clear)
    def wrapped(self: Any, action_name: str, params: Any, caller_context: Optional[Dict[str, Any]] = None,
                *, card_subject: str = "") -> Any:
        cleared = clear(self, action_name, params, caller_context, card_subject=card_subject)
        if isinstance(cleared, dict):
            return cleared
        call = _Call(self.db, self.workspace_id, action_name, params, caller_context)
        try:
            refused = refused_before_a_card(self.db, self.workspace_id, action_name, caller_context, params)
            if refused is not None:  # PRD-300: an editor's save of a dashboard, which no yes could make theirs
                return refused
            live = live_on_the_call(self.db, self.workspace_id, action_name, caller_context)
            passed = cleared if live else (
                _the_gate(call, cleared, card_subject) if _the_gate_asks(cleared, caller_context) else cleared)
            passed = _a_keys_call_that_says_so(call, passed, card_subject)  # PRD-299: waits when its call says so
            passed = cloud_install_asks(call, passed)  # PRD-270 US-270-14g: a Cloud item's install asks first
            return room_ticket_asks(call, passed)  # PRD-297 US-401: handing a ticket to a room agent asks first
        except Exception:
            logger.exception("[PlatformExecutor] confirmation gate failed for %s — requiring confirmation",
                             action_name)
            return _could_not_verify(call)
    return wrapped


def _the_gate_asks(cleared: Any, caller_context: Optional[Dict[str, Any]] = None) -> bool:
    """The call must be confirmed: neither the dial nor the instructing admin's turn skips the card.
    PRD-299 US-202: on a server key's turn, an action that asks for confirmation or waits for a person
    always asks, whatever the dial (``key_asks.a_key_must_ask``)."""
    from modules.tools.discovery.platform_executor import _dial_skips_the_card
    from modules.tools.execution.key_asks import a_key_must_ask

    action_def = cleared.action_def
    if a_key_must_ask(action_def):
        return True
    if an_agents_save_asks(getattr(action_def, "name", None), caller_context):  # PRD-300: an agent's save asks
        return True
    dial_skips = (
        not is_room_handoff_context(caller_context)
        and _dial_skips_the_card(action_def, cleared.full_autonomy)
    )
    return bool(action_def and action_def.requires_confirmation and not dial_skips and not cleared.human_directed)


def _a_keys_call_that_says_so(call: _Call, cleared: Any, card_subject: str) -> Any:
    """PRD-299 Wave 3 (section 5.5): on a server key's turn, an action that waits for a person only when its
    call says so (``key_waits.this_call_waits``: a post that goes live, a change to a post already public)
    meets the gate on that call, as an action that always waits does. Every other call passes as it came."""
    from modules.tools.execution.key_waits import this_call_waits

    if isinstance(cleared, dict) or cleared.approved_via_grant_id is not None:
        return cleared
    if not this_call_waits(call.db, call.workspace_id, call.action, call.params):
        return cleared
    return _the_gate(call, cleared, card_subject)


def _the_gate(call: _Call, cleared: Any, card_subject: str) -> Any:
    """Consult first: a grant on this exact call opens the gate (S2). Otherwise the ask,
    with a pending grant to say yes to (S1). A call naming its agent by name alone has
    no click: it is bound and asked about. PRD-299 US-202: a server key's call is opened
    only by the resume of its own granted card, and its yes is single-use. PRD-300 (23 Dec 2026): so is the yes on
    an agent's dashboard save (``an_agents_save_asks``): the same save again asks again."""
    from modules.tools.execution import key_asks, tool_grants

    level = cleared.action_def.permission_level
    grant = None
    if not names_the_agent_alone(call.action, call.params) and key_asks.opens_on_this_call(
            call.db, call.workspace_id, call.action, call.params, call.caller_context):
        one_run = key_asks.a_keys_call() or an_agents_save_asks(call.action, call.caller_context)
        grant = tool_grants.consume_tool_grant(call.db, call.workspace_id, action=call.action,
                                               params=call.params, permission_level=level, single_use=one_run)
    if grant is not None:
        approved_via_grant_id = getattr(grant, "id", None)
        logger.info("[PlatformExecutor] '%s' authorised by approval grant %s — proceeding (workspace=%s)",
                    call.action, approved_via_grant_id, call.workspace_id)
        return cleared._replace(approved_via_grant_id=approved_via_grant_id)
    if isinstance(call.params, dict) and asks_its_person(call.caller_context) and is_owner_only(
            call.action, call.params, db=call.db, workspace_id=call.workspace_id):
        return platform_ask(call.db, call.workspace_id, call.action, call.params, call.caller_context,
                            permission_level=level)
    return _the_cards_ask(call, cleared.action_def, card_subject)


def _the_cards_ask(call: _Call, action_def: Any, card_subject: str) -> Dict[str, Any]:
    """The plain card (F091: never about something that is not there, naming what it acts
    on), its agent bound to the id the click will run on."""
    from modules.tools.execution import tool_grants
    from modules.tools.execution.subject_targets import (missing_targets_error, named_subject,
                                                         resolve_targets, subject_line)

    params, refused = bound_to_the_agent(call.db, call.workspace_id, call.action, call.params)
    if refused:
        return refused
    found, missing = resolve_targets(call.db, call.workspace_id, params, call.action)
    if missing:
        return missing_targets_error(call.action, missing)
    subject = card_subject or named_subject(found) or subject_line(params)
    level = action_def.permission_level
    message = (f"This action ({level}) requires confirmation. Action: {call.action}{subject} — "
               f"{action_def.description[:DESCRIPTION_SHOWN]}")
    ask = {"success": False, "requires_confirmation": True, "action": call.action,
           "permission_level": level, "message": message, "params": params}
    return tool_grants.attach_ask_grant(call.db, call.workspace_id, action=call.action, params=params, ask=ask,
                                        permission_level=level, description=action_def.description,
                                        caller_context=call.caller_context, subject=subject)


def _could_not_verify(call: _Call) -> Dict[str, Any]:
    """Fail closed: the ask, with the grant loop, and nothing consumed."""
    from modules.tools.execution import tool_grants

    ask = {"success": False, "requires_confirmation": True, "action": call.action, "permission_level": "unknown",
           "message": f"Could not verify permissions for '{call.action}'. Confirmation required for safety.",
           "params": call.params}
    return tool_grants.attach_ask_grant(call.db, call.workspace_id, action=call.action, params=call.params,
                                        ask=ask, permission_level=None, description=None,
                                        caller_context=call.caller_context)


__all__ = ["asks_at_the_confirmation_gate"]
