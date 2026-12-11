"""PRD-299 Wave 3 (US-301): the workspace lane on a server key's turn (``exec_workspace``).

Every call a key makes on the workspace's volume waits for a person (``WAITS_FOR_A_PERSON``), the reads too.
On a key's turn, and only there, the lane:

- puts the call to its rule first (``refused_before_the_gate``: ``key_pre_ask.refused_before_the_ask``, whose
  rule for the volume is ``workspace_key_rules.key_rule``), so a call that cannot run is refused in a plain
  sentence and nobody is asked about it; the same rule holds again on the run after the yes;
- runs the granted call as the key's (``as_the_key_runs``): for no agent, and what it registers as a Deliverable
  (a written file, a drawn picture) has the key as its source: ``source_type`` is ``api_key``
  (``core.auth.server_key_gate.API_KEY_FILER``) and ``source_id`` the key's ``sdk:<key id>``, server-set;
- answers a search without its matches in files the worker keeps to itself (``as_the_key_reads``);
- never gives the person's yes back after its run (``give_back_unless_a_keys``): a key's yes is single use,
  whatever the run answered (a command that exited non-zero may still have changed something).

Every other turn (an agent's, a person's, a widget's, a room's) passes through each of these untouched.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

SOURCE_TYPE, SOURCE_ID = "source_type", "source_id"  # the caller-context keys exec_workspace._derive_source reads
GREP = "workspace_grep"


async def refused_before_the_gate(db: Any, workspace_id: Any, tool_name: str,
                                  parameters: Any) -> Optional[Dict[str, Any]]:
    """On a server key's turn, the refusal of a call its rule refuses, before any approval is raised; None when
    it goes on to the gate, and on every other turn."""
    from core.security.surface import server_key_turn

    if not server_key_turn():
        return None
    if not isinstance(parameters, dict):
        from modules.tools.execution.workspace_key_rules import NOT_AN_OBJECT

        return {"success": False, "error": NOT_AN_OBJECT, "tool": tool_name}
    from modules.tools.execution.key_pre_ask import refused_before_the_ask

    return await refused_before_the_ask(db, workspace_id, tool_name, parameters)


def as_the_key_runs(agent_id: Optional[int],
                    caller_context: Optional[Dict[str, Any]]) -> Tuple[Optional[int], Optional[Dict[str, Any]]]:
    """The agent and caller context a call runs with: on a server key's turn no agent (the runner's 0 names
    none, and a Deliverable names no agent of it) and a context whose source is the key; on any other turn as
    they came."""
    from core.security.surface import server_key_principal, server_key_turn

    if not server_key_turn():
        return agent_id, caller_context
    from core.auth.server_key_gate import API_KEY_FILER

    return None, {**(caller_context or {}), SOURCE_TYPE: API_KEY_FILER, SOURCE_ID: server_key_principal()}


def as_the_key_reads(tool_name: str, result: Any) -> Any:
    """A search's answer on a server key's turn, less its matches in files the worker keeps to itself; any
    other answer, and every other turn's, as it is."""
    from core.security.surface import server_key_turn

    if tool_name != GREP or not server_key_turn():
        return result
    from modules.tools.execution.workspace_key_rules import without_hidden_files

    return without_hidden_files(result)


def give_back_unless_a_keys(db: Any, grant_id: Any, result: Any) -> bool:
    """After a granted run: on a server key's turn the yes is kept as used (False, nothing given back); on
    every other turn ``tool_grants.give_back_unused`` as before (a yes whose call did nothing is given back)."""
    from core.security.surface import server_key_turn

    if server_key_turn():
        return False
    from modules.tools.execution.tool_grants import give_back_unused

    return give_back_unused(db, grant_id, result)


__all__ = ["as_the_key_reads", "as_the_key_runs", "give_back_unless_a_keys", "refused_before_the_gate"]
