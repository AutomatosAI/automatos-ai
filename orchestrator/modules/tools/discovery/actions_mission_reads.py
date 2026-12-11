"""PRD-299 wave 4: Mission reads as actions (``handlers_mission_reads``).

The Missions archive (``GET /api/missions/archive``, ``GET /api/missions/archive/{archive_id}``), the Mission
numbers (``GET /api/missions/stats``) and one Mission's events (``GET /api/missions/{mission_id}/events``).
"""

from .action_registry import ActionDefinition, ActionRegistry
from .actions_missions import MISSION_REF_TEXT

_TEXT, _NUMBER = "string", "integer"
OFFSET_PARAM = {"type": _NUMBER, "minimum": 0, "maximum": 10000, "description": "How many to skip (default 0)."}


def register_mission_read_actions(registry: ActionRegistry) -> None:
    """Register the archive list and read, the Mission numbers and a Mission's events."""
    _register_archive_reads(registry)
    _register_mission_stats(registry)
    _register_mission_events(registry)


def _register_archive_reads(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_list_archived_missions",
        description=(
            "List archived Missions (finished Missions moved out of the live list after the retention period), "
            "newest first, with search over the goal and a filter by final state. For one archived Mission "
            "whole, use platform_get_archived_mission."
        ),
        category="missions",
        parameters={"type": "object", "properties": {
            "search": {"type": _TEXT, "maxLength": 200, "description": "Words to find in the goal."},
            "state": {"type": _TEXT, "enum": ["completed", "failed", "cancelled"]},
            "limit": {"type": _NUMBER, "minimum": 1, "maximum": 100, "description": "Default 20."},
            "offset": OFFSET_PARAM,
        }, "required": []},
        permission_level="read",
        tags=["missions", "read", "archive", "history"],
        examples=["find the archived mission about the spring menu", "list old missions that failed"],
    ))
    registry.register(ActionDefinition(
        name="platform_get_archived_mission",
        description=(
            "Read one archived Mission by its archive_id (platform_list_archived_missions gives them): its goal, "
            "final state, plan, each step's title, agent role, state, result and error, its events, and its "
            "dates."
        ),
        category="missions",
        parameters={"type": "object", "properties": {
            "archive_id": {"type": _TEXT, "format": "uuid", "maxLength": 36},
        }, "required": ["archive_id"]},
        permission_level="read",
        tags=["missions", "read", "archive", "details"],
        examples=["show that archived mission", "what did the archived mission do"],
    ))


def _register_mission_stats(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_get_mission_stats",
        description=(
            "Mission numbers for a period (7d, 30d, 90d or all): how many Missions, the success rate, average "
            "duration in minutes, average tokens and steps per Mission, the agents that finished the most steps, "
            "and the most common failure reasons."
        ),
        category="missions",
        parameters={"type": "object", "properties": {
            "period": {"type": _TEXT, "enum": ["7d", "30d", "90d", "all"], "description": "Default 30d."},
        }, "required": []},
        permission_level="read",
        tags=["missions", "read", "stats", "analytics"],
        examples=["how are missions going", "mission success rate this quarter"],
    ))


def _register_mission_events(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_list_mission_events",
        description=(
            "The event history of one Mission, newest first: each event's type (for example task_started, "
            "task_verification_failed, run_paused), the kind of actor, the state it moved from and to, the step "
            "it concerns, and when. Filter by event_type and page with limit and offset."
        ),
        category="missions",
        parameters={"type": "object", "properties": {
            "mission_id": {"type": _TEXT, "maxLength": 200, "description": MISSION_REF_TEXT},
            "event_type": {"type": _TEXT, "maxLength": 64,
                           "description": "One of the Mission event types; left out, every type."},
            "limit": {"type": _NUMBER, "minimum": 1, "maximum": 200, "description": "Default 50."},
            "offset": OFFSET_PARAM,
        }, "required": ["mission_id"]},
        permission_level="read",
        tags=["missions", "read", "events", "history"],
        examples=["why did that mission pause", "show the mission's event history"],
    ))
