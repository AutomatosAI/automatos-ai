"""PRD-293 §4.8 and D30: the install-wide settings about how Auto works, in Auto's folded Advanced card.

None has a screen of its own today. The operator changes them for the whole install; Auto's own
workspace settings are in ``workspace.py``. ``proactive.mode`` is Proactive Auto's platform mode
(US-413): seeded empty, so ``PROACTIVE_MODE_DEFAULT`` decides until an operator sets it, as an
install with no row did (``services/proactive/switches.py``). ``memory.relevance_floor`` was read
before any seed wrote it (US-413): seeded empty, so its reader goes on as it did with no row, to
``MEMORY_RELEVANCE_FLOOR`` and then 0.3 (a stored value, even 0.3, would win over the environment).
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

from core.settings_register.entry import OPERATOR, SettingEntry, seed_fields

SECTION = "auto"

_CONFIG = "orchestrator/config.py"


def _advanced(
    category: str, key: str, label: str, readers: tuple[str, ...], default: str, value_type: str,
    description: str, *, help: str, required: bool = False, rules: Optional[Mapping[str, Any]] = None,
    env: Optional[str] = None,
) -> SettingEntry:
    return SettingEntry(
        category=category, key=key, section=SECTION, label=label, changed_by=OPERATOR, readers=readers,
        default=default, env=env, advanced=True, help=help,
        seed=seed_fields(value_type, description, required=required, rules=rules),
    )


_MISSIONS_AND_MEMORY = (
    _advanced(
        "general", "coordinator_consistency_check_enabled", "Check a Mission's tasks against each other",
        (_CONFIG,), "true", "boolean",
        "Run cross-task consistency verification after each mission task. "
        "Catches contradictions between sibling tasks. Adds a small LLM "
        "call per task.",
        help="Checks the results of a Mission's tasks against each other for contradictions, at the cost of "
             "extra model calls.",
        rules={"options": ["true", "false"]},
    ),
    _advanced(
        "general", "memory_store_max_chars", "Longest message kept in memory",
        ("orchestrator/consumers/chatbot/smart_memory.py",), "6000", "number",
        "Max characters per message stored in long-term memory. Higher = "
        "richer recall but more storage and cost per save.",
        help="The longest text, in characters, kept for one memory; a longer one is cut to this length.",
        rules={"min": 500, "max": 20000, "step": 500},
    ),
    _advanced(
        "memory", "relevance_floor", "Least similarity for a memory to be used", (_CONFIG,), "", "number",
        "Similarity floor for recalling long-term memories: a memory scored below it is never put in "
        "Auto's context. Empty: MEMORY_RELEVANCE_FLOOR, else 0.3.",
        help="A memory scored below this similarity is never put in Auto's context; empty uses "
             "MEMORY_RELEVANCE_FLOOR, else 0.3.",
        rules={"min": 0, "max": 1, "step": 0.05},
    ),
)

_CHAT_TURN = (
    _advanced(
        "chatbot", "max_tool_iterations", "Tool turns per message", (_CONFIG,), "40", "number",
        "How many tool-call turns Auto gets per user message before it "
        "is forced to wrap up. 40 since 2026-09-16: a build-out turn "
        "creates agents, sweeps the marketplace and configures them, and "
        "PRD-223's 8 cut it off mid-job. The per-turn cost governor "
        "(model_policy.turn_cost_ceiling_usd) is the governing limit; "
        "a mission task uses its power mode's budget instead. "
        "Per-agent override: set agent.configuration.max_iterations.",
        help="How many tool turns Auto may take for one message before it must answer with what it has.",
        required=True, rules={"min": 5, "max": 100},
    ),
    _advanced(
        "chatbot", "release_db_between_model_calls", "Free the database while the model thinks", (_CONFIG,),
        "true", "boolean",
        "Before each model call, a chat turn whose database transaction "
        "has only read ends it, so the turn holds no pool connection while "
        "the model thinks (F105, night 3: turns held connections through "
        "their whole tool loop and the pool ran dry). A transaction that "
        "wrote is never touched. Set false to hold connections as before.",
        help="Before each model call, a chat turn that has only read the database gives its connection back.",
    ),
    _advanced(
        "chatbot", "knowledge_prefetch", "Search the documents before answering", (_CONFIG,), "true", "boolean",
        "When the workspace has documents and the owner asks a question, "
        "search them before Auto's first model call and put the passages "
        "that clear the relevance floor in its prompt, cited by file (F085, "
        "night 3: Auto searched the product's own manual once in 40 "
        "questions). One embedding and one search per question turn. Set "
        "false to answer as before.",
        help="When the workspace has documents, Auto searches them before answering a question and puts the "
             "passages it finds in its prompt.",
    ),
    _advanced(
        "chatbot", "action_retry_budget", "Retries after an unknown action", (_CONFIG,), "1", "number",
        "How many times the chatbot retries a tool call that returned "
        '"action not mapped" before giving up on that path. Low = fail '
        "fast on bad routing; higher = patience for transient mapping "
        "issues.",
        help="How many times Auto retries a tool call that named an action the platform does not know.",
        required=True, rules={"min": 0, "max": 5},
    ),
    _advanced(
        "chatbot", "param_retry_budget", "Retries after invalid parameters", (_CONFIG,), "1", "number",
        "How many times the chatbot retries a tool call that returned "
        '"invalid parameters" before giving up. The LLM sees the error '
        "and corrects the next attempt — usually 1 retry is enough.",
        help="How many times Auto retries a tool call that was refused for invalid parameters.",
        required=True, rules={"min": 0, "max": 5},
    ),
)

_HEARTBEAT_AND_PROACTIVE = (
    _advanced(
        "agent_heartbeat", "max_tool_iterations", "Tool turns per heartbeat", (_CONFIG,), "5", "number",
        "How many tool-call turns the heartbeat orchestrator agent gets "
        "per scheduled tick. Heartbeats are short — 5 is usually enough.",
        help="How many tool turns Auto's heartbeat gets each time it runs.",
        required=True, rules={"min": 1, "max": 20},
    ),
    _advanced(
        "proactive", "mode", "Proactive Auto on this install",
        ("orchestrator/services/proactive/switches.py",), "", "string",
        "Proactive Auto for the whole install: off; shadow, where check-ins run beside the "
        "heartbeats and deliver nothing; or live. Empty: PROACTIVE_MODE_DEFAULT decides, off "
        "unless it is set. A workspace's check-ins also need its own switch on. Any other "
        "value, or a read that fails, is off.",
        help="Proactive Auto for the whole install: off, shadow (check-ins run and deliver nothing) or live; "
             "a workspace also needs its own switch on.",
        rules={"options": ["off", "shadow", "live"]},
        env="PROACTIVE_MODE_DEFAULT",
    ),
)

AUTO_ENTRIES: tuple[SettingEntry, ...] = (*_MISSIONS_AND_MEMORY, *_CHAT_TURN, *_HEARTBEAT_AND_PROACTIVE)

__all__ = ["AUTO_ENTRIES"]
