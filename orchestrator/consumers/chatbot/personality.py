"""
Automatos Personality System (PRD-55)
======================================

Generates personality-aware system prompts for the Automatos AI assistant.

Supports workspace-level configuration via orchestrator settings:
- personality_mode: friendly | professional | technical | custom
- communication_style: concise | balanced | detailed

Auto's soul is not a setting: it is the Auto agent row's ``custom_persona_prompt``, the one
Settings → Orchestrator edits, and the identity section passes it in as ``soul`` (7 Nov 2026:
a second copy in ``settings.orchestrator.custom_soul`` drifted from the row).
"""

import logging
import time
from typing import Any, Dict, List, Optional

from consumers.chatbot.owner_is_you import owner_is_you
from core.services.prompt_contracts import fill_prompt, get_contract
from services.brief_facts import AUTO_OWNER_RULES

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Workspace settings loader with TTL cache
# ---------------------------------------------------------------------------

_orch_cache: Dict[str, Any] = {}  # workspace_id -> (timestamp, settings)
_CACHE_TTL_SECONDS = 120  # 2 minutes

_ORCHESTRATOR_DEFAULTS: Dict[str, Any] = {
    "personality_mode": "friendly",
    "communication_style": "balanced",
    "proactive_level": "notify",
    "thinking_level": "medium",
}


def load_orchestrator_settings(workspace_id: str) -> Dict[str, Any]:
    """
    Load orchestrator personality settings for a workspace.

    Uses a simple TTL cache so we don't hit the DB on every message.
    Returns defaults if the workspace has no orchestrator config.
    """
    now = time.time()
    cached = _orch_cache.get(workspace_id)
    if cached and (now - cached[0]) < _CACHE_TTL_SECONDS:
        return cached[1]

    settings = dict(_ORCHESTRATOR_DEFAULTS)
    try:
        from core.database.database import SessionLocal
        from core.models.workspaces import Workspace

        db = SessionLocal()
        try:
            workspace = db.query(Workspace).get(workspace_id)
            if workspace and workspace.settings:
                orch = workspace.settings.get("orchestrator", {})
                for key in _ORCHESTRATOR_DEFAULTS:
                    if key in orch:
                        settings[key] = orch[key]
        finally:
            db.close()
        # Only cache on successful DB load
        _orch_cache[workspace_id] = (now, settings)
    except Exception as e:
        logger.warning("Failed to load orchestrator settings for workspace %s: %s", workspace_id, e)

    return settings


# ---------------------------------------------------------------------------
# Personality presets and the sections of Auto's prompt: the stored prompts' defaults
# (core/services/prompt_contracts, PRD-294 §4.2)
# ---------------------------------------------------------------------------

_FRIENDLY_PERSONALITY = get_contract("chatbot-friendly").default
_PROFESSIONAL_PERSONALITY = get_contract("chatbot-professional").default
_TECHNICAL_PERSONALITY = get_contract("chatbot-technical").default
_BASE_PROMPT = get_contract("auto-base").default
_TOOLS_PROMPT = get_contract("auto-tools").default
_PLATFORM_SKILL = get_contract("auto-platform-skill").default
_MEMORY_RULES = get_contract("auto-memory-rules").default
_WHAT_I_AVOID = get_contract("auto-what-i-avoid").default
_HOW_I_RESPOND = get_contract("auto-how-i-respond").default

_PERSONALITY_MAP = {
    "friendly": _FRIENDLY_PERSONALITY,
    "professional": _PROFESSIONAL_PERSONALITY,
    "technical": _TECHNICAL_PERSONALITY,
}

_COMMUNICATION_SUFFIX = {
    "concise": "\n\n**Communication style:** Keep responses short and direct. Skip preambles.",
    "balanced": "",  # default — no extra instruction needed
    "detailed": "\n\n**Communication style:** Provide thorough explanations with examples and context.",
}


class AutomatosPersonality:
    """
    Manages the personality and system prompts for the Automatos assistant.

    Reads workspace-level orchestrator settings to customize tone and behavior.
    """

    @staticmethod
    def get_base_system_prompt(
        user_name: Optional[str] = None,
        agent_name: Optional[str] = None,
        orchestrator_settings: Optional[Dict[str, Any]] = None,
        soul: Optional[str] = None,
    ) -> str:
        """
        Build the base system prompt that defines the assistant's identity, selected personality, communication style, memory note, and core response rules.

        Parameters:
            user_name (Optional[str]): The user's name if known; used to personalize the greeting.
            agent_name (Optional[str]): Custom agent name to present instead of the default "Automatos".
            orchestrator_settings (Optional[Dict[str, Any]]): Workspace orchestrator configuration that may override defaults.
                Recognized keys: `personality_mode`, `communication_style`.
            soul (Optional[str]): Auto's soul, its agent row's custom_persona_prompt. When it has text it is the
                personality block, once; otherwise the block is the preset ``personality_mode`` names.

        Returns:
            base_system_prompt (str): A multi-section system prompt string that includes identity, the personality
            block, a memory/context note, concise guidance on how the assistant works, and explicit response rules.
            Nothing in it changes from one turn to the next: it leads the cached prompt prefix.
        """
        settings = orchestrator_settings or _ORCHESTRATOR_DEFAULTS
        personality_mode = settings.get("personality_mode", "friendly")
        communication_style = settings.get("communication_style", "balanced")

        assistant_name = agent_name or "Automatos"
        # F460 (night 18): the person the documents and cards name is the one Auto talks to.
        greeting = f"talking to {user_name}. {owner_is_you(user_name)}" if user_name else "ready to help."

        personality_block = (soul or "").strip() or _PERSONALITY_MAP.get(personality_mode, _FRIENDLY_PERSONALITY)

        comm_suffix = _COMMUNICATION_SUFFIX.get(communication_style, "")

        return fill_prompt("auto-base", _BASE_PROMPT, assistant_name=assistant_name, greeting=greeting,
                           personality_block=personality_block, comm_suffix=comm_suffix)

    @staticmethod
    def get_memory_context_prompt(memories: List[str]) -> str:
        """
        Format memory context with personality.

        Args:
            memories: List of memory strings
        """
        if not memories:
            return """
## What I Remember About You

We haven't chatted before or I don't have specific memories yet. Tell me a bit about yourself - I'll remember for next time!
"""

        memory_text = "\n".join(f"- {m}" for m in memories[:10])

        return f"""
## What I Remember About You

Here's what I know from our conversations:

{memory_text}

I'll use this context naturally in our chat. If anything's outdated or wrong, just let me know and I'll update my understanding!
"""

    @staticmethod
    def get_tool_guidance_prompt(has_tools: bool = True, tool_names: Optional[List[str]] = None) -> str:
        """
        Return a short prose section that primes the assistant on when and how to use tools.

        Parameters:
            has_tools (bool): Whether the assistant currently has tools available.
            tool_names (Optional[List[str]]): Optional list of tool names (ignored in output; present for context).

        Returns:
            str: A brief "Tools" guidance block instructing the assistant to use tools only when helpful and to present results without technical detail.
        """
        if not has_tools:
            return """
## Tools

I'm in conversation mode — no special tools attached. I can still help with explanations, brainstorming, and general questions!
"""

        return _TOOLS_PROMPT

    @staticmethod
    def get_platform_skill() -> str:
        """
        Auto's core platform knowledge — goal-oriented capability map.

        Organized by what users want to *accomplish*, not what APIs exist.
        ~600 tokens.  Detailed knowledge lives in RAG docs.
        """
        return _PLATFORM_SKILL

    @staticmethod
    def get_self_learning_instruction() -> str:
        """
        Memory Decision Framework — teaches the LLM *what* to store
        and *when* via platform_store_memory.  ~800 tokens.
        """
        return _MEMORY_RULES

    @staticmethod
    def get_anti_patterns() -> str:
        """
        Explicit anti-patterns — what Auto should NOT do.
        Business-focused, not coding-focused.  ~300 tokens.

        F322 and F327 (night 9b): the owner's facts are checked before Auto agrees,
        and what Auto can look up is never asked of the owner (services/brief_facts).
        """
        return fill_prompt("auto-what-i-avoid", _WHAT_I_AVOID, owner_rules=AUTO_OWNER_RULES)

    @staticmethod
    def get_action_response_style() -> str:
        """
        Get the preferred response style for action requests.
        """
        return _HOW_I_RESPOND
