"""PRD-299 US-204 (section 5.8): each scope a server key may be given, in words, for the key screen.

``core/auth/scopes.py`` names the scopes (``VALID_PERMISSIONS``); this file says what each one lets a
key do, as data: its label, a one-line description and whether it changes anything. The key screen
reads them through ``GET /api/api-keys/scopes`` (``services/key_scope_choices.py``), so the screen
keeps no list of its own.

Every scope of ``VALID_PERMISSIONS`` has an entry here or is in ``NOT_ON_THE_KEY_SCREEN``, and no
entry names a scope that does not exist (orchestrator/tests/test_prd299_w2_key_scopes_route.py).

Pure data: this file imports only the scope names.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import FrozenSet, Mapping

from core.auth.scopes import (
    AGENTS_CHAT,
    AGENTS_EXECUTE,
    AGENTS_READ,
    AGENTS_WRITE,
    APPROVALS_READ,
    DELIVERABLES_READ,
    DOCUMENTS_READ,
    DOCUMENTS_WRITE,
    MCP_CONNECT,
    MEMORY_READ,
    MEMORY_WRITE,
    MISSIONS_READ,
    MISSIONS_WRITE,
    PLAYBOOKS_EXECUTE,
    PLAYBOOKS_READ,
    PLAYBOOKS_WRITE,
    RECORDS_READ,
    RECORDS_WRITE,
    REPORTS_WRITE,
    TASKS_READ,
    TASKS_WRITE,
)

# Scopes core accepts on a key that the key screen does not offer: records:read and records:write
# reach only the records of the module a key was minted for (PRD-288 D44), so only a module's own
# key holds them; "blog" is accepted, and no route or action checks it for a key.
BLOG = "blog"
NOT_ON_THE_KEY_SCREEN: FrozenSet[str] = frozenset({RECORDS_READ, RECORDS_WRITE, BLOG})

NOT_CHECKED_FOR_A_KEY = "Accepted on a key; no route checks it for a key today."


@dataclass(frozen=True)
class ScopeWords:
    """One scope in words: its label ("Tasks: Read"), what it lets a key do, and whether it changes
    anything (a read, and mcp:connect, change nothing)."""

    label: str
    description: str
    writes: bool


SCOPE_WORDS: Mapping[str, ScopeWords] = MappingProxyType({
    "chat": ScopeWords("Chat", "Chat with the workspace's agents through the widget's chat.", True),
    DOCUMENTS_READ: ScopeWords(
        "Documents: Read",
        "List, read and search knowledge documents no team limits and no person keeps, and read templates.",
        False),
    DOCUMENTS_WRITE: ScopeWords(
        "Documents: Write", "Upload, change and delete knowledge documents and templates, and write a Deliverable.",
        True),
    "data:query": ScopeWords("Data: Query", "Query the workspace's connected databases.", False),
    "data:execute": ScopeWords("Data: Execute", NOT_CHECKED_FOR_A_KEY, True),
    AGENTS_READ: ScopeWords(
        "Agents: Read", "Read the workspace's agents and their heartbeats, and ask which agent suits a piece of work.",
        False),
    AGENTS_EXECUTE: ScopeWords("Agents: Execute", "Start an agent's run.", True),
    MISSIONS_READ: ScopeWords("Missions: Read", "Read the workspace's Missions: their plans, steps and results.", False),
    "missions:execute": ScopeWords("Missions: Execute", NOT_CHECKED_FOR_A_KEY, True),
    PLAYBOOKS_READ: ScopeWords("Playbooks: Read", "Read the workspace's Playbooks and their runs' results.", False),
    PLAYBOOKS_EXECUTE: ScopeWords("Playbooks: Execute", "Start a Playbook's run.", True),
    TASKS_READ: ScopeWords(
        "Tasks: Read", "Read the board's Tasks, what each one cost, and the fleet's live state.", False),
    TASKS_WRITE: ScopeWords(
        "Tasks: Write", "File, change and assign Tasks, including one assigned to an agent with a prompt.", True),
    MEMORY_READ: ScopeWords("Memory: Read", "Read and search memory: the workspace's, and any end user's.", False),
    MEMORY_WRITE: ScopeWords(
        "Memory: Write",
        "Store and delete memory. Also erases an end user entirely: their memories, conversations and consent record.",
        True),
    AGENTS_CHAT: ScopeWords(
        "Agents: Chat", "Chat with an agent as the key's own service user. This workspace pays for each turn.", True),
    REPORTS_WRITE: ScopeWords(
        "Reports: Write", "Report an agent's reply in the key's own chats, for the end user who read it.", True),
    MCP_CONNECT: ScopeWords(
        "MCP: Connect", "Connect an AI client over MCP. What the client may call there is the key's other scopes.",
        False),
    DELIVERABLES_READ: ScopeWords("Deliverables: Read", "Read the workspace's Deliverables.", False),
    AGENTS_WRITE: ScopeWords(
        "Agents: Write", "Make, change and delete agents, set a heartbeat, and give or take a skill.", True),
    PLAYBOOKS_WRITE: ScopeWords(
        "Playbooks: Write", "Make, change, schedule and delete Playbooks and their steps.", True),
    MISSIONS_WRITE: ScopeWords(
        "Missions: Write", "Start, change, pause, resume, replan and cancel Missions.", True),
    APPROVALS_READ: ScopeWords(
        "Approvals: Read",
        "List the workspace's approvals and read one's state; what was asked only when this key asked. It decides none.",
        False),
})


__all__ = ["NOT_CHECKED_FOR_A_KEY", "NOT_ON_THE_KEY_SCREEN", "SCOPE_WORDS", "ScopeWords"]
