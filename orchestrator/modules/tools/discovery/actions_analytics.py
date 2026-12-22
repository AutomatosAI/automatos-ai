"""Analytics/usage ActionDefinitions (LLM usage, costs, workspace stats, activity feed, NL2SQL)."""

from .action_registry import ActionDefinition, ActionRegistry
from .actions_data_routes import register_query_data_action, registers_with
from .read_bounds import LOOK_BACK_DAYS_DEFAULT, LOOK_BACK_DAYS_MAX

# PRD-299 wave 4: the periods and groupings GET /api/analytics/llm/usage takes (services.llm_usage.reads).
LLM_USAGE_PARAMETERS = {
    "type": "object",
    "properties": {
        "period": {
            "type": "string",
            "enum": ["1h", "24h", "7d", "30d", "90d"],
            "description": "How far back to look. Defaults to 7d.",
        },
        "group_by": {
            "type": "string",
            "enum": ["model", "route", "provider", "agent", "tier", "is_byok", "request_type", "execution"],
            "description": "How to group the calls. Defaults to route: one row per model and serving provider.",
        },
    },
    "required": [],
}


@registers_with(after=[register_query_data_action])  # F301/F302: the data route moved there
def register_analytics_actions(registry: ActionRegistry) -> None:
    """Register analytics and usage platform actions."""

    registry.register(ActionDefinition(
        name="platform_get_llm_usage",
        description=(
            "Get the workspace's model usage over a period, grouped by route (model and the provider that "
            "served it), model, provider, agent, tier, own key or not, request type, or the work that spent "
            "(execution). Each group gives its calls, input, output and total tokens, cost, cache read and write "
            "tokens, errors and average latency, costliest first, with the totals."
        ),
        category="analytics",
        parameters=LLM_USAGE_PARAMETERS,
        permission_level="read",
        tags=["analytics", "usage", "tokens", "llm"],
        examples=[
            "what's my token usage?",
            "how many API calls this month?",
            "show LLM usage stats",
        ],
        accepts=("days",),  # the older look-back in days, read when no period is named (_usage_window)
    ))

    registry.register(ActionDefinition(
        name="platform_get_cost_breakdown",
        description=(
            "Get cost breakdown by model, agent, day, or work (what the spend paid for). For raw token counts, "
            "use platform_get_llm_usage instead. For a quick composite score, "
            "use platform_get_efficiency_score."
        ),
        category="analytics",
        parameters={
            "type": "object",
            "properties": {
                "days": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": LOOK_BACK_DAYS_MAX,
                    "description": (
                        f"Number of days to look back, 1 to {LOOK_BACK_DAYS_MAX}: a larger number reads as "
                        f"{LOOK_BACK_DAYS_MAX}. Defaults to {LOOK_BACK_DAYS_DEFAULT}."
                    ),
                },
                "group_by": {
                    "type": "string",
                    "enum": ["model", "agent", "day", "day_and_route", "work"],
                    "description": (
                        "How to group the cost breakdown. Defaults to 'model'. 'day_and_route' gives the cost "
                        "per day of each route (model and serving provider): the routes, and a series of days. "
                        "'work' gives the cost of one finished task, Mission and Playbook run (failed and "
                        "cancelled ones included), each Playbook's runs and cost, and the spend by outcome: "
                        "finished, failed, stopped, open, other. A missing average means no figure, not $0."
                    ),
                },
            },
            "required": [],
        },
        permission_level="read",
        tags=["analytics", "costs", "spending", "budget"],
        examples=[
            "what are my costs?",
            "how much am I spending on LLM?",
            "cost breakdown by agent",
            "what did my playbooks cost?",
        ],
    ))

    registry.register(ActionDefinition(
        name="platform_workspace_stats",
        description=(
            "Get a dashboard overview — LLM usage, top models, top agents, "
            "routing distribution, resource counts. Use for a quick summary. "
            "For deep-dive into specific metrics, use the specialized analytics tools."
        ),
        category="analytics",
        parameters={
            "type": "object",
            "properties": {
                "period": {
                    "type": "string",
                    "enum": ["today", "7d", "30d"],
                    "description": "Time period for stats. Defaults to '7d'.",
                },
            },
            "required": [],
        },
        permission_level="read",
        tags=["stats", "analytics", "usage", "dashboard"],
        examples=[
            "show workspace stats",
            "platform usage summary",
            "what's been happening this week?",
            "show me agent activity",
        ],
    ))

    registry.register(ActionDefinition(
        name="platform_get_activity_feed",
        description=(
            "Get a unified activity feed — recent chats, recipe runs, and routines. "
            "Shows what's been happening in the workspace; its chats are the user's own "
            "and the workspace's visitor conversations. Use when the user asks "
            "about recent activity, what's been running, or wants an activity log."
        ),
        category="analytics",
        parameters={
            "type": "object",
            "properties": {
                "period": {
                    "type": "string",
                    "enum": ["1d", "7d", "30d", "90d"],
                    "description": "Time period to look back. Defaults to '7d'.",
                },
                "type": {
                    "type": "string",
                    "description": "Comma-separated activity types: 'chat', 'recipe', 'routine'. Defaults to all.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of items to return. Defaults to 20, max 50.",
                },
            },
            "required": [],
        },
        permission_level="read",
        promoted=True,
        tags=["activity", "feed", "analytics", "history"],
        examples=[
            "what's been happening?",
            "show recent activity",
            "activity feed for the last week",
            "what has been running?",
        ],
    ))
