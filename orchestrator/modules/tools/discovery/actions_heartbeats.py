"""PRD-299 wave 4: an agent's heartbeat runs, the workspace's heartbeats, and a heartbeat run now, as platform
actions (``handlers_heartbeats``).

They do what ``GET /api/heartbeat/agents/{id}/history``, ``GET /api/heartbeat/{id}/executions``,
``GET /api/heartbeat/workspace`` and ``POST /api/heartbeat/agents/{id}/run`` do. Two are reads; the run is a
write: it spends the workspace's model tokens now.
"""
from .action_registry import ActionDefinition, ActionRegistry

_AGENT_ID = {"type": "integer", "minimum": 1, "description": "The agent's id, as platform_list_agents gives it."}


def _register_history(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_get_agent_heartbeat_history",
        description=(
            "List one agent's latest heartbeat runs, newest first: each run's status, what it found, the actions "
            "it took, how many checks it made, the tokens and cost it used, the error of a failed run and when it "
            "ran. "
            "Use when asked what an agent's heartbeat did or why it failed. For its settings use "
            "platform_get_agent_heartbeat."
        ),
        category="agents",
        parameters={
            "type": "object",
            "properties": {
                "agent_id": _AGENT_ID,
                "limit": {"type": "integer", "minimum": 1, "maximum": 100,
                          "description": "How many runs (default 20)."},
            },
            "required": ["agent_id"],
        },
        permission_level="read",
        requires_confirmation=False,
        tags=["agents", "heartbeat", "history", "runs", "executions"],
        examples=["what did the monitor agent's heartbeat find?", "show agent 4's last heartbeat runs"],
    ))


def _register_list(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_list_agent_heartbeats",
        description=(
            "List every agent of the workspace that has a heartbeat: whether it is on, how often it runs, what it "
            "checks, whether it acts on what it finds, its active hours, its last run and its next run. total "
            "counts every agent with a heartbeat and more says the list was cut at limit. Use when asked which "
            "agents run on their own or when they next run."
        ),
        category="agents",
        parameters={
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 200,
                          "description": "How many heartbeats (default 100)."},
            },
            "required": [],
        },
        permission_level="read",
        requires_confirmation=False,
        tags=["agents", "heartbeat", "schedule", "list"],
        examples=["which agents have a heartbeat?", "when does each heartbeat run next?"],
    ))


def _register_run(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_run_agent_heartbeat",
        description=(
            "Run one agent's heartbeat now, outside its active hours, and answer what it found and did. The agent "
            "must have a heartbeat configured (platform_configure_agent_heartbeat). It spends the workspace's "
            "model tokens, and a heartbeat set to act on what it finds acts. A workspace may run heartbeats now "
            "a few times every five minutes."
        ),
        category="agents",
        parameters={"type": "object", "properties": {"agent_id": _AGENT_ID}, "required": ["agent_id"]},
        permission_level="write",
        requires_confirmation=False,
        tags=["agents", "heartbeat", "run now", "trigger"],
        examples=["run the monitor agent's heartbeat now", "trigger agent 4's heartbeat"],
    ))


def register_heartbeat_actions(registry: ActionRegistry) -> None:
    """Register an agent's heartbeat runs, the workspace's heartbeats and a heartbeat run now."""
    _register_history(registry)
    _register_list(registry)
    _register_run(registry)
