"""Stdlib-only declarative registry of curated CLI verbs (PRD-302 US-302-10).

Loaded directly by ``orchestrator/tests/test_prd302_cli_verb_parity.py`` via
``importlib.util.spec_from_file_location`` so backend PRs verify both action names
and parameter names against the live ``ActionRegistry`` with zero extra dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class VerbSpec:
    """Mapping from one curated CLI subcommand to its underlying PRD-299 action or route tool."""

    command: str
    action: str
    required_params: Tuple[str, ...] = ()
    optional_params: Tuple[str, ...] = ()
    is_route_tool: bool = False

    @property
    def all_params(self) -> Tuple[str, ...]:
        return self.required_params + self.optional_params


CURATED_VERBS: Tuple[VerbSpec, ...] = (
    # Tasks / Board
    VerbSpec("tasks snapshot", "platform_board_snapshot", (), ("limit",)),
    VerbSpec(
        "tasks list", "platform_list_tasks", (),
        ("status", "priority", "assigned_agent_name", "search", "limit", "offset"),
    ),
    VerbSpec("tasks get", "platform_get_task", ("task_id",)),
    VerbSpec(
        "tasks create", "platform_create_task", ("title", "description"),
        ("priority", "assigned_agent_name", "agent_id", "tags", "status"),
    ),
    VerbSpec(
        "tasks update", "platform_update_task", ("task_id",),
        ("title", "description", "priority", "status", "note", "tags", "blocked_reason", "agent_name", "agent_id"),
    ),
    VerbSpec("tasks move", "platform_update_task_status", ("status",), ("task_id", "blocked_reason", "note")),
    VerbSpec("tasks assign", "platform_assign_task", ("task_id",), ("agent_name", "agent_id")),
    # Approvals (route tools)
    VerbSpec("approvals list", "list_approvals", (), ("status", "limit", "mine"), is_route_tool=True),
    VerbSpec("approvals get", "get_approval", ("approval_id",), (), is_route_tool=True),
    VerbSpec("approvals wait", "get_approval", ("approval_id",), (), is_route_tool=True),
    # Agents
    VerbSpec("agents list", "platform_list_agents", (), ("status_filter", "model_state")),
    VerbSpec("agents get", "platform_get_agent", (), ("agent_name", "agent_id", "include")),
    VerbSpec("agents status", "platform_fleet_status"),
    # Chat (route tool)
    VerbSpec(
        "chat", "chat_with_agent", ("agent_id", "message"),
        ("chat_id", "model", "end_user_id", "idempotency_key"), is_route_tool=True,
    ),
    # Playbooks
    VerbSpec("playbooks list", "platform_list_playbooks", (), ("status_filter", "search", "limit", "offset")),
    VerbSpec("playbooks get", "platform_get_playbook", (), ("playbook_id", "playbook_name")),
    VerbSpec("playbooks run", "platform_execute_playbook", (), ("playbook_id", "playbook_name", "input_data")),
    # Missions
    VerbSpec("missions list", "platform_list_missions", (), ("state", "limit")),
    VerbSpec("missions get", "platform_get_mission", ("mission_id",), ("include_cost",)),
    VerbSpec("missions create", "platform_create_mission", ("goal",), ("tags",)),
    # Documents
    VerbSpec("docs list", "platform_list_documents", (), ("limit", "search", "offset")),
    VerbSpec("docs search", "platform_search_documents", ("query",), ("limit", "team", "scope")),
    VerbSpec("docs read", "platform_read_document", (), ("document_id", "filename", "page", "offset")),
    # Deliverables
    VerbSpec("deliverables list", "platform_list_deliverables", (), ("artifact_type", "search", "agent_id", "limit")),
    VerbSpec("deliverables get", "platform_get_deliverable", ("deliverable_id",), ("include_content",)),
    # Memory
    VerbSpec("memory search", "platform_search_memory", ("query",), ("limit",)),
    VerbSpec("memory store", "platform_store_memory", ("content",), ("type", "importance", "scope", "pinned")),
    VerbSpec("memory profiles", "platform_list_memory_profiles"),
)

__all__ = ["CURATED_VERBS", "VerbSpec"]
