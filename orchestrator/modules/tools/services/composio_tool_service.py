"""
Composio Tool Service — Per-Action OpenAI Function-Calling Tools
================================================================

Resolves Composio actions into per-action OpenAI function-calling tool schemas.
Each action becomes its own top-level function with correct param names baked in
(e.g. ``JIRA_GET_ISSUE(issue_id_or_key="PILOT-123")``).

Strategy:
  1. Extract explicit action names from the prompt (e.g. GITHUB_CREATE_A_REFERENCE)
     → fetch exact schemas from per-app cache.
  2. No explicit names → SDK semantic search (tools.get with search=).
  3. SDK search returns 0 → load from SDK cache, sort by relevance, cap at limit.

The SDK cache is populated via ``toolset.tools.get(toolkits=[app])`` which
fetches all actions for a toolkit. Semantic search uses the same SDK endpoint
with the ``search=`` parameter.

Consumers:
  - Recipe executor (Phase 1)
  - Chatbot / external API (Phase 2 — PRD-50)
"""

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set
from uuid import UUID

from sqlalchemy.orm import Session

from core.composio.client import get_composio_client
from core.composio.entity_manager import EntityManager
from core.composio.off_loop import note_apps
from core.models.composio_cache import AgentAppAssignment
from core.models.core import Agent

logger = logging.getLogger(__name__)

# Max tools to return — keeps tool input under ~18K tokens (30 × ~600 each).
_MAX_TOOLS = 30


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class ComposioToolResult:
    """Result from ComposioToolService.get_tools_for_step()."""
    tools: List[Dict[str, Any]] = field(default_factory=list)
    action_set: Set[str] = field(default_factory=set)
    entity_id: str = ""
    app_names: List[str] = field(default_factory=list)
    strategy: str = "none"  # "exact_lookup" | "sdk_search" | "cache_ranked" | "none"
    search_ms: int = 0


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------

class ComposioToolService:
    """
    Resolves Composio actions into OpenAI function-calling tools.

    Uses the Composio SDK to fetch per-app action schemas and presents
    them as individual tools to the LLM. Reusable across all consumers
    (recipe executor, chatbot, external API — PRD-50 alignment).
    """

    def __init__(self, db: Session):
        self.db = db

    # Regex to extract explicit Composio action names from prompts.
    _ACTION_NAME_RE = re.compile(r"\b([A-Z][A-Z0-9]+(?:_[A-Z0-9]+){2,})\b")

    # PRD-68: Map AutoBrain tool_hints to Composio app names.
    # AutoBrain returns LLM-curated domain keywords; we scope the SDK search.
    _HINT_TO_APPS: Dict[str, List[str]] = {
        "email": ["gmail"], "emails": ["gmail"], "inbox": ["gmail"],
        "mail": ["gmail"], "gmail": ["gmail"],
        "slack": ["slack"], "message": ["slack", "telegram"],
        "channel": ["slack"], "chat": ["slack", "discordbot", "telegram"],
        "calendar": ["googlecalendar"], "event": ["googlecalendar"],
        "meeting": ["googlecalendar"], "schedule": ["googlecalendar"],
        "drive": ["googledrive"], "file": ["googledrive", "dropbox"],
        "sheet": ["googlesheets"], "spreadsheet": ["googlesheets"],
        "jira": ["jira"], "ticket": ["jira"], "issue": ["jira"],
        "github": ["github"], "repo": ["github"], "code": ["github"],
        "pull": ["github"], "pr": ["github"],
        "telegram": ["telegram"], "discord": ["discordbot"],
        "doc": ["googledocs"], "document": ["googledocs"],
        "dropbox": ["dropbox"], "search": ["composio_search", "tavily"],
    }

    def get_tools_for_step(
        self,
        agent_id: int,
        workspace_id: UUID,
        task_prompt: str,
        limit: int = _MAX_TOOLS,
        tool_hints: Optional[List[str]] = None,
    ) -> ComposioToolResult:
        """
        Resolve Composio tools for a step.

        Strategy:
          1. Explicit action names in prompt → exact schema lookup.
          2. PRD-68: If tool_hints provided, scope SDK search to hinted apps.
          3. SDK semantic search (tools.get with search=query).
          4. SDK search returns 0 → broadened SDK search (all allowed apps).
        """
        result = ComposioToolResult()

        try:
            # 1. Resolve allowed apps for this agent
            allowed_apps = self._resolve_allowed_apps(agent_id, workspace_id)
            if not allowed_apps:
                logger.info(
                    "[ComposioToolService] No allowed apps for agent=%s workspace=%s",
                    agent_id, workspace_id,
                )
                return result
            result.app_names = allowed_apps
            app_prefixes = {a.upper() for a in allowed_apps}

            # PRD-318 US-101: load workspace switched-off actions (fail-closed if unreadable).
            from core.composio.workspace_action_switches import disabled_actions_by_app

            disabled_by_app = disabled_actions_by_app(self.db, workspace_id, allowed_apps)

            # 2. Resolve entity_id for this workspace
            entity_id = self._resolve_entity_id(workspace_id)
            if not entity_id:
                logger.warning(
                    "[ComposioToolService] No Composio entity for workspace=%s",
                    workspace_id,
                )
                return result
            result.entity_id = entity_id

            client = get_composio_client()
            t0 = time.monotonic()

            # 3. Try explicit action names first
            explicit_names = self._extract_action_names(task_prompt, app_prefixes)

            if explicit_names:
                note_apps(allowed_apps)  # F105: named if the lookup times out
                lookup_results = client.get_action_schemas_by_name(
                    action_names=list(explicit_names),
                    entity_id=entity_id,
                    app_names=[a.lower() for a in allowed_apps],
                )
                self._collect_enabled_tools(lookup_results, disabled_by_app, result)

                if result.tools:
                    result.search_ms = int((time.monotonic() - t0) * 1000)
                    result.strategy = "exact_lookup"
                    logger.info(
                        "[ComposioToolService] Exact lookup: agent=%s "
                        "requested=%d resolved=%d actions=%s (%dms)",
                        agent_id, len(explicit_names), len(result.tools),
                        sorted(result.action_set), result.search_ms,
                    )
                    return result

            # 4. PRD-68: Scope SDK search using tool_hints from AutoBrain
            #    "email" → search only ["gmail"] instead of all 15 apps
            allowed_set = {a.lower() for a in allowed_apps}
            search_apps = [a.lower() for a in allowed_apps]  # default: all

            if tool_hints:
                hinted_apps: set = set()
                for hint in tool_hints:
                    for app in self._HINT_TO_APPS.get(hint.lower(), []):
                        if app in allowed_set:
                            hinted_apps.add(app)
                if hinted_apps:
                    search_apps = list(hinted_apps)
                    logger.info(
                        "[ComposioToolService] PRD-68 hint scope: %s → apps=%s",
                        tool_hints, search_apps,
                    )

            # 5. SDK semantic search — scoped to hinted apps (or all if no hints)
            note_apps(search_apps)
            search_results = client.search_actions_for_step(
                search_query=task_prompt[:200],
                app_names=search_apps,
                entity_id=entity_id,
                limit=limit,
            )
            self._collect_enabled_tools(search_results, disabled_by_app, result)

            if result.tools:
                result.search_ms = int((time.monotonic() - t0) * 1000)
                result.strategy = "sdk_search"
                logger.info(
                    "[ComposioToolService] SDK search: agent=%s apps=%s "
                    "actions=%d (%dms) → %s",
                    agent_id, search_apps, len(result.tools), result.search_ms,
                    sorted(result.action_set),
                )
                return result

            # 6. SDK search returned 0 — broaden to all allowed apps if we
            #    were scoped by hints, then retry
            if search_apps != [a.lower() for a in allowed_apps]:
                logger.info(
                    "[ComposioToolService] Hint-scoped search returned 0 — "
                    "broadening to all %d apps for agent=%s",
                    len(allowed_apps), agent_id,
                )
                note_apps(allowed_apps)
                search_results = client.search_actions_for_step(
                    search_query=task_prompt[:200],
                    app_names=[a.lower() for a in allowed_apps],
                    entity_id=entity_id,
                    limit=limit,
                )
                self._collect_enabled_tools(search_results, disabled_by_app, result)

            result.search_ms = int((time.monotonic() - t0) * 1000)

            if result.tools:
                result.strategy = "cache_ranked"
                logger.info(
                    "[ComposioToolService] Cache ranked: agent=%s apps=%s "
                    "actions=%d/%d (%dms) → %s",
                    agent_id, allowed_apps, len(result.tools), limit,
                    result.search_ms, sorted(result.action_set)[:10],
                )
            else:
                logger.warning(
                    "[ComposioToolService] No tools resolved for agent=%s "
                    "apps=%s prompt=%r (%dms)",
                    agent_id, allowed_apps, task_prompt[:80], result.search_ms,
                )

        except Exception as exc:
            logger.warning(
                "[ComposioToolService] Failed for agent=%s: %s",
                agent_id, exc, exc_info=True,
            )

        return result

    def execute_action(
        self,
        action_name: str,
        params: dict,
        entity_id: str,
    ) -> Dict[str, Any]:
        """
        Execute a Composio action directly.

        Returns:
            Dict with ``success``, ``data``, and ``error`` keys.
        """
        client = get_composio_client()
        return client.execute_action(
            action=action_name,
            params=params,
            entity_id=entity_id,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _collect_enabled_tools(
        items: List[Dict[str, Any]],
        disabled_by_app: Dict[str, Set[str]],
        result: ComposioToolResult,
    ) -> None:
        from core.composio.workspace_action_switches import is_action_disabled

        for item in items:
            action_name = item.get("action_name", "")
            schema = item.get("schema")
            if not action_name or not schema or action_name in result.action_set:
                continue
            explicit_app = str(item.get("app_name") or "").strip().upper()
            if explicit_app and explicit_app in disabled_by_app:
                if is_action_disabled(disabled_by_app[explicit_app], explicit_app, action_name):
                    continue
            elif any(
                is_action_disabled(disabled, app_key, action_name)
                for app_key, disabled in disabled_by_app.items()
            ):
                continue
            result.tools.append(schema)
            result.action_set.add(action_name)

    @classmethod
    def _extract_action_names(cls, prompt: str, app_prefixes: Set[str]) -> Set[str]:
        """
        Extract explicit Composio action names from a prompt.

        Matches uppercase patterns like GITHUB_CREATE_A_REFERENCE and filters
        to only those whose prefix (e.g. GITHUB) is in the allowed app set.
        """
        candidates = cls._ACTION_NAME_RE.findall(prompt)
        return {
            name for name in candidates
            if name.split("_", 1)[0] in app_prefixes
        }

    def _resolve_allowed_apps(self, agent_id: int, workspace_id: UUID) -> List[str]:
        """
        Query AgentAppAssignment for EXTERNAL active apps, intersect with
        workspace connections.
        """
        assigned = (
            self.db.query(AgentAppAssignment)
            .filter(
                AgentAppAssignment.agent_id == agent_id,
                AgentAppAssignment.is_active.is_(True),
                AgentAppAssignment.app_type == "EXTERNAL",
            )
            .all()
        )
        assigned_apps = [(a.app_name or "").upper() for a in assigned if a.app_name]

        # Cross-reference with connected apps
        connected_apps: List[str] = []
        try:
            manager = EntityManager(self.db)
            entity = manager.get_entity_by_workspace(workspace_id)
            if entity:
                connected_apps = [
                    (c.get("app_name") or "").upper()
                    for c in manager.get_entity_connections(str(entity["id"]))
                    if c.get("status") == "active"  # PRD-286 R7: connected only
                ]
        except Exception as conn_err:
            logger.warning("[ComposioToolService] Connection check failed: %s", conn_err)

        # Auto-inherit: no assignments at all → use all workspace-connected apps
        # (F040 — an agent whose apps are all switched off inherits nothing)
        from core.composio.agent_apps import inherits_workspace_apps

        if not assigned_apps:
            if connected_apps and inherits_workspace_apps(self.db, agent_id):
                logger.info(
                    "[ComposioToolService] Agent %s has no app assignments — "
                    "inheriting %d workspace apps", agent_id, len(connected_apps)
                )
                return connected_apps
            return []

        if connected_apps:
            allowed = [a for a in assigned_apps if a in set(connected_apps)]
            return allowed if allowed else assigned_apps

        return assigned_apps

    def _resolve_entity_id(self, workspace_id: UUID) -> Optional[str]:
        """Get the Composio entity_id (string) for this workspace."""
        try:
            manager = EntityManager(self.db)
            entity = manager.get_entity_by_workspace(workspace_id)
            if entity:
                return entity.get("composio_entity_id", "")
        except Exception as exc:
            logger.warning("[ComposioToolService] Entity lookup failed: %s", exc)
        return None
