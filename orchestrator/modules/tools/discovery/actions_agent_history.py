"""PRD-299 wave 4: the agents' org chart, an agent's Mission history and an agent's usage, as platform actions.

Each reads what its REST route reads (``handlers_agent_history``): ``GET /api/agents/org-chart``,
``GET /api/agents/{id}/mission-history``, and ``GET /api/agents/{id}/model-usage`` with
``GET /api/agents/{id}/performance``. All three are reads.
"""
from .action_registry import ActionDefinition, ActionRegistry

_AGENT_ID = {"type": "integer", "minimum": 1, "description": "The agent's id, as platform_list_agents gives it."}


def _register_org_chart(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_get_agent_org_chart",
        description=(
            "Get the workspace's active agents as an org chart: each agent with its job title, team, model, "
            "skills, tool count, who it reports to and how many report to it (an agent with no manager sits "
            "under the workspace's system agent), the reporting lines as edges, and the workspace's teams. Use "
            "when asked who reports to whom or how the team is organised."
        ),
        category="agents",
        parameters={"type": "object", "properties": {}, "required": []},
        permission_level="read",
        requires_confirmation=False,
        tags=["agents", "org chart", "hierarchy", "reports to", "teams"],
        examples=["who reports to whom?", "show the org chart", "how are the agents organised?"],
    ))


def _register_mission_history(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_get_agent_mission_history",
        description=(
            "How one agent has done on Missions: the Mission steps it completed, its failure rate, the average "
            "tokens per completed step, and its latest steps with each Mission's goal and state. Use when asked "
            "how an agent performs on Missions. For the Missions themselves use platform_list_missions and "
            "platform_get_mission."
        ),
        category="missions",
        parameters={
            "type": "object",
            "properties": {
                "agent_id": _AGENT_ID,
                "limit": {"type": "integer", "minimum": 1, "maximum": 10,
                          "description": "How many recent steps (default 10)."},
            },
            "required": ["agent_id"],
        },
        permission_level="read",
        requires_confirmation=False,
        tags=["agents", "missions", "history", "failure rate", "performance"],
        examples=["how has the researcher done on missions?", "what missions did agent 12 work on?"],
    ))


def _register_usage(registry: ActionRegistry) -> None:
    registry.register(ActionDefinition(
        name="platform_get_agent_usage",
        description=(
            "One agent's stored usage and performance: total tokens, cost and model requests, average tokens per "
            "request, when it last used a model, its success rate, average response time and task counts. Use "
            "when asked what one agent costs or how it performs. For the whole workspace use "
            "platform_get_llm_usage or platform_get_cost_breakdown."
        ),
        category="analytics",
        parameters={"type": "object", "properties": {"agent_id": _AGENT_ID}, "required": ["agent_id"]},
        permission_level="read",
        requires_confirmation=False,
        tags=["agents", "usage", "tokens", "cost", "performance", "success rate"],
        examples=["how much has the writer agent cost?", "what is agent 7's success rate?"],
    ))


def register_agent_history_actions(registry: ActionRegistry) -> None:
    """Register the org chart, an agent's Mission history and an agent's usage."""
    _register_org_chart(registry)
    _register_mission_history(registry)
    _register_usage(registry)
