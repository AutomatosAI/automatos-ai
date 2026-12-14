"""PRD-299 US-102, US-104: how a server key's call on POST /api/v1/mcp runs.

This is the one place a server key's turn is entered (``turn_surface(SERVER_KEY, scopes, key=...)``, the
key's scopes as stored and its own name). Every call takes one of ``MCP_SERVER_CONCURRENCY`` slots first, of which one key
holds a share at most (``services/session_tool_slots.py``), then, on the key's turn:

- an offered action called as its own tool, and ``run_action``, run through the tool executor's
  ``platform_execute`` dispatcher (``UnifiedToolExecutor.execute_tool``), as an agent's call does:
  its gate refuses on the resolved action what the key's scopes do not open
  (``SERVER_KEY_REFUSAL``), and every other rule of the executor holds. There is no second path;
- ``find_action`` runs ``platform_find_tools``' own search over what the key's scopes open
  (``handlers_capabilities.find_among``), never ``platform_find_tools`` itself, and answers each match's
  parameters whole (``_for_the_key``), in an answer the route can write whole (``_fitted``);
- every answer is one the route can write whole: one that is too long has its lists shortened, and says
  so (``answer_fit``), where the route's own bound would cut its JSON part-way;
- one of the route's scoped tools (``route_tools``, PRD-299 Wave 2) runs its own function, and only for
  a key whose scopes hold the tool's scope: any other key is refused in the executor's words.

US-104: a key's call is the key's. It is made by no agent (``agent_id`` 0, so no actor is stamped on
the action) and for no person: its caller context holds no user, no driving user, no conversation and
no words, only what the tool log keeps of it (``_log_context``). Its row in ``tool_execution_logs``
names no user and records nothing as directed by a person; it names the key and the action it ran
(``router_decision``), under a source of its own (``KEY_CALL_SOURCE``), so the reads that learn from
or measure the agents' calls leave it out: they read production rows
(``core/services/edge_builder_logs.py``, ``services/harness_metrics.py``). The key is named on the
call's trace too (``mcp:sdk:<key id>:<action>``, or ``cli:sdk:<key id>:<action>`` when the request carries
a validated ``X-Automatos-Client: cli/<version>`` header), in the backend log.

A key's read may only read. An action the registry labels ``read`` runs as a check-in's call does
(``core/read_only_call.py``): the records a read keeps of its own as it reads (a spreadsheet's copy in
the workspace's files, a document's last-accessed stamp) are skipped, so a key holding a read scope
leaves nothing behind but its row in the tool log.

PRD-299 US-202: a call that waits for a person (an action that asks for confirmation, or one on
``WAITS_FOR_A_PERSON``) raises its approval at the executor's gate and is answered as waiting on a person
(``approvals``). When a person grants it, the call runs on the key's turn again (``resume_for_key``), entered
here as every key's turn is. PRD-299 Wave 3: a read may wait for a person too (``READS_THAT_WAIT``, the
workspace's volume and its sandboxes). Such a read's call keeps its approval and nothing else; granted, it
runs as a read.
"""
from __future__ import annotations

import asyncio
import json
import logging
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List

from services.mcp_server.caller import KeyCaller, KeyTool
from services.mcp_server.catalogue import FIND_ACTION, READ_LEVEL, RUN_ACTION, action_tool

logger = logging.getLogger(__name__)

PLATFORM_DISPATCHER = "platform_execute"
NO_AGENT = 0
TRACE = "{client}:{principal}:{name}"
KEY_CALL_SOURCE = "server_key"  # tool_execution_logs.telemetry_source of a key's call
WAITING_ON_A_PERSON = "waiting_on_a_person"  # the answer of a call whose approval was raised (approvals.py)
FIND_NOTE = "Run a match with run_action and its name. Nothing relevant? Rephrase the query."
FIND_LEFT_OUT = "{left} more matched and did not fit this answer: narrow the query, or ask for fewer."
# The route writes at most services/session_tools.MAX_TOOL_RESULT_CHARS of a text. find_action's answer keeps
# this many characters under that, for what the route's own rendering may add; any other answer of a key's
# that is too long is fitted by answer_fit.
FIND_ANSWER_ROOM = 2_000


@contextmanager
def on_the_keys_turn(caller: KeyCaller) -> Iterator[None]:
    """The block runs on the server key's turn, under the key's scopes as stored, and names the key
    (``core.security.surface.server_key_principal``), so what the turn makes is recorded as the key's."""
    from core.security.surface import SERVER_KEY, turn_surface

    with turn_surface(SERVER_KEY, caller.scopes, key=caller.principal):
        yield


async def run_tool(tool: KeyTool, arguments: Dict[str, Any], caller: KeyCaller) -> Dict[str, Any]:
    """One tools/call (``services/session_tools_rpc.py``'s ``call``), answered as the route can write it
    whole (``answer_fit``). The fit writes the answer out to measure it, so it runs off the event loop:
    the loop renders an answer once, as it did."""
    from services.mcp_server.answer_fit import fitted

    return await asyncio.to_thread(fitted, await _run_on_the_keys_turn(tool, arguments, caller))


async def _run_on_the_keys_turn(tool: KeyTool, arguments: Dict[str, Any], caller: KeyCaller) -> Dict[str, Any]:
    """The call itself, in a slot, on the key's turn."""
    from services.mcp_server.route_tools import route_tool
    from services.session_tool_slots import mcp_server_slot

    async with mcp_server_slot(caller.principal):
        with on_the_keys_turn(caller):
            scoped = route_tool(tool.name)
            if scoped is not None:
                return await _run_scoped(scoped, arguments, caller)
            if tool.name == FIND_ACTION:
                return await _find(arguments, caller)
            if tool.name == RUN_ACTION:
                return await _execute(arguments["action"], arguments["params"], caller)
            return await _execute(tool.name, arguments, caller)


async def _run_scoped(scoped: Any, arguments: Dict[str, Any], caller: KeyCaller) -> Dict[str, Any]:
    """One of the route's scoped tools, for a key whose scopes hold its scope; refused to any other."""
    from core.security.server_key_scopes import SERVER_KEY_REFUSAL

    if scoped.scope not in caller.scopes:
        logger.warning("[mcp-server] %s refused '%s': its scopes do not hold %s", caller.label(), scoped.name,
                       scoped.scope)
        return {"success": False, "permission_denied": True, "error": SERVER_KEY_REFUSAL, "tool": scoped.name}
    return await scoped.run(arguments, caller)


async def _execute(action: str, params: Dict[str, Any], caller: KeyCaller) -> Dict[str, Any]:
    """The action through the executor's dispatcher, on a session of its own, closed off the loop. A call
    that waits for a person answers so (``approvals.waiting_on_a_person``). What a call that may change
    something did is committed when it succeeded or raised its approval; anything else is rolled back
    when the session closes. A read commits nothing but the approval it raised, when it is one that waits."""
    from core.database.database import SessionLocal
    from services.mcp_server.approvals import waiting_on_a_person

    db = SessionLocal()
    try:
        with _as_a_read_unless_it_writes(action):
            result = await _dispatch(db, action, params, caller, _log_context(caller, action))
        answer = waiting_on_a_person(result, action)
        if _keeps_its_work(action, answer):
            await asyncio.to_thread(db.commit)
        return answer
    finally:
        # Shielded: a request cancelled here still gives its connection back.
        await asyncio.shield(asyncio.to_thread(db.close))


async def resume_for_key(db: Any, grant_id: int, caller: KeyCaller, action: str,
                         params: Dict[str, Any]) -> Dict[str, Any]:
    """PRD-299 US-202: a person's yes to a key's ask runs the call on that key's turn, under its scopes as
    they stand now (``caller``, read fresh from the key's row by ``approvals``), through the dispatcher as
    the key's own call ran, on the approval route's session (which commits it). Its caller context names
    the grant it runs on (``click_resume.RESUMED_GRANT``), so the executor's gate finds that grant under
    the key's card and consumes it; the tool log records the run as the key's."""
    from modules.tools.discovery.click_resume import RESUMED_GRANT

    with on_the_keys_turn(caller), _as_a_read_unless_it_writes(action):
        return await _dispatch(db, action, params, caller,
                               {**_log_context(caller, action), RESUMED_GRANT: grant_id})


async def _dispatch(db: Any, action: str, params: Dict[str, Any], caller: KeyCaller,
                    caller_context: Dict[str, Any]) -> Dict[str, Any]:
    """One action through the executor's ``platform_execute`` dispatcher, for no agent, on ``db``."""
    from modules.tools.execution.unified_executor import UnifiedToolExecutor

    return await UnifiedToolExecutor(db).execute_tool(
        tool_name=PLATFORM_DISPATCHER,
        parameters={"action": action, "params": dict(params)},
        agent_id=NO_AGENT,
        workspace_id=caller.workspace_id,
        trace_id=TRACE.format(client=caller.client_kind, principal=caller.principal, name=action),
        caller_context=caller_context,
    )


def _keeps_its_work(action: str, answer: Any) -> bool:
    """Whether a key's call is committed: one the registry labels as other than a read, that succeeded or
    waits for a person (its approval is kept); and a read that waits for a person, whose approval is all
    its call wrote (it ran under ``reading_only``, and its handler has not run)."""
    from modules.tools.discovery.action_registry import get_action_registry

    if not (isinstance(answer, dict) and answer.get("success") is True):
        return False
    if answer.get(WAITING_ON_A_PERSON) is True:
        return True
    definition = get_action_registry().get(action)
    return definition is not None and definition.permission_level != READ_LEVEL


@contextmanager
def _as_a_read_unless_it_writes(action: str) -> Iterator[None]:
    """The block may only read (``core.read_only_call.reading_only``), unless the registry labels
    ``action`` as something other than a read. A name the registry does not hold runs nothing, and is
    held to reading all the same."""
    from core.read_only_call import reading_only
    from modules.tools.discovery.action_registry import get_action_registry

    definition = get_action_registry().get(action)
    if definition is not None and definition.permission_level != READ_LEVEL:
        yield
        return
    with reading_only():
        yield


def _log_context(caller: KeyCaller, action: str) -> Dict[str, str]:
    """What the tool log keeps of a key's call, and all its caller context holds: the source of its own,
    the key and the action. No person is in it."""
    from modules.tools.execution.telemetry import SERVER_KEY_ACTION_CONTEXT, SERVER_KEY_CONTEXT

    return {"telemetry_source": KEY_CALL_SOURCE, SERVER_KEY_CONTEXT: caller.principal,
            SERVER_KEY_ACTION_CONTEXT: action}


async def _find(arguments: Dict[str, Any], caller: KeyCaller) -> Dict[str, Any]:
    """find_action: the catalogue search over what the key's scopes open, less the categories its
    workspace is not shown, each row as a key is answered it (``_for_the_key``)."""
    from core.security.server_key_scopes import allowed_actions
    from modules.tools.discovery.handlers_capabilities import find_among

    found = await find_among(arguments, allowed_actions(caller.scopes), caller.hidden)
    if not found.get("success"):
        return found
    return _fitted(found, [_for_the_key(row) for row in found.get("matches") or []])


def _fitted(found: Dict[str, Any], rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """find_action's answer with as many of ``rows`` as the route can write whole. A text past the route's
    bound is cut wherever that falls, which leaves JSON no client can read. The rows are ranked, so the
    last ones are left out and the note says how many; the first is always answered."""
    from services.session_tools import MAX_TOOL_RESULT_CHARS

    for kept in range(len(rows), 1, -1):
        answer = _answer(found, rows, kept)
        if len(json.dumps(answer, indent=2, default=str)) <= MAX_TOOL_RESULT_CHARS - FIND_ANSWER_ROOM:
            return answer
    return _answer(found, rows, min(len(rows), 1))


def _answer(found: Dict[str, Any], rows: List[Dict[str, Any]], kept: int) -> Dict[str, Any]:
    """The search's answer with the first ``kept`` of ``rows``, and how many more matched in its note."""
    left = len(rows) - kept
    note = f"{FIND_NOTE} {FIND_LEFT_OUT.format(left=left)}" if left else FIND_NOTE
    return {**found, "matches": rows[:kept], "note": note}


def _for_the_key(row: Dict[str, Any]) -> Dict[str, Any]:
    """One match as a key is answered it: told to call run_action, not the agents' dispatcher, and its
    parameters the schema ``?tools=all`` lists for the action. The search's own rows hold a short form
    (each parameter's type and description). Most of what a key may call is not in its tool list, so this
    answer is where its client reads a parameter's allowed values, an array's items and an object's fields."""
    from modules.tools.discovery.action_registry import get_action_registry

    action = get_action_registry().get(row["action"])
    whole = {"params": action_tool(action)["inputSchema"]} if action is not None and "params" in row else {}
    return {**row, **whole, "call_with": f"{RUN_ACTION}(action='{row['action']}', params={{...}})"}


__all__ = ["KEY_CALL_SOURCE", "NO_AGENT", "PLATFORM_DISPATCHER", "on_the_keys_turn", "resume_for_key", "run_tool"]
