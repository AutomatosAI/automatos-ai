"""PRD-299 wave 4 (analytics): the model-spend reads of the LLM analytics routes, as platform actions.

Each is a read of the workspace's per-call model usage (``handlers_llm_spend``), offered to Auto, every agent and
a server key holding ``analytics:read``:

- ``platform_get_llm_summary``: GET /api/analytics/llm/summary;
- ``platform_get_model_comparison``: GET /api/analytics/llm/comparison;
- ``platform_get_cost_projections``: GET /api/analytics/llm/projections;
- ``platform_get_cost_recommendations``: GET /api/analytics/llm/recommendations.
"""

from .action_registry import ActionDefinition, ActionRegistry

SUMMARY_PARAMETERS = {
    "type": "object",
    "properties": {
        "period": {
            "type": "string",
            "enum": ["1h", "24h", "7d", "30d", "90d"],
            "description": "How far back to look. Defaults to 7d.",
        },
    },
    "required": [],
}
COMPARISON_PARAMETERS = {
    "type": "object",
    "properties": {
        "model_ids": {
            "type": "array",
            "items": {"type": "string", "maxLength": 255},
            "minItems": 1,
            "maxItems": 4,
            "description": "Model ids, or route keys model@provider.",
        },
        "period": {"type": "string", "enum": ["7d", "30d", "90d"], "description": "Defaults to 30d."},
    },
    "required": ["model_ids"],
}
PROJECTION_PARAMETERS = {
    "type": "object",
    "properties": {
        "period": {
            "type": "string",
            "enum": ["7d", "30d", "90d"],
            "description": "The usage the projection is drawn from. Defaults to 30d.",
        },
    },
    "required": [],
}
NO_PARAMETERS = {"type": "object", "properties": {}, "required": []}


def register_llm_spend_actions(registry: ActionRegistry) -> None:
    """Register the model-usage summary and the model comparison."""
    registry.register(ActionDefinition(
        name="platform_get_llm_summary",
        description=(
            "Get the workspace's model-usage summary for a period: total calls, tokens and cost, average "
            "latency, error rate, cache read and write tokens, the five costliest routes (model x serving "
            "provider), the split by provider with errors, and the cost per day. For one grouping in detail use "
            "platform_get_llm_usage; for cost by model, agent or day use platform_get_cost_breakdown."
        ),
        category="analytics",
        parameters=SUMMARY_PARAMETERS,
        permission_level="read",
        tags=["analytics", "usage", "llm", "summary", "latency", "errors"],
        examples=["summarise my model usage this week", "what's my model error rate?"],
    ))
    registry.register(ActionDefinition(
        name="platform_get_model_comparison",
        description=(
            "Compare up to four models side by side: for each, its catalogue price per 1k input and output tokens "
            "and its context window, and over the period its calls, tokens, cost, average latency, error rate "
            "and success rate. Name a model by its id (the route that served most of its calls is compared) or "
            "pin a serving provider with model@provider."
        ),
        category="analytics",
        parameters=COMPARISON_PARAMETERS,
        permission_level="read",
        tags=["analytics", "models", "comparison", "llm", "cost"],
        examples=["compare these two models", "which model is cheaper for us?"],
    ))


def register_llm_forecast_actions(registry: ActionRegistry) -> None:
    """Register the cost projections and the cost-saving suggestions."""
    registry.register(ActionDefinition(
        name="platform_get_cost_projections",
        description=(
            "Project the workspace's monthly model spend from the period's usage: the period's cost, the average "
            "day's cost (over days that had calls), the projected month, the change against the period before, "
            "and the projection per route (model x provider) and per provider."
        ),
        category="analytics",
        parameters=PROJECTION_PARAMETERS,
        permission_level="read",
        tags=["analytics", "costs", "projection", "forecast", "budget"],
        examples=["what will we spend on models this month?", "project my monthly LLM cost"],
    ))
    registry.register(ActionDefinition(
        name="platform_get_cost_recommendations",
        description=(
            "Get cost-saving suggestions from the last 30 days of model usage: an agent that sent at least 10 "
            "calls to a premium model with short answers is named by id, with the model, the call count, the "
            "budget models to consider and the estimated saving. Says so when there is nothing to suggest. It "
            "changes nothing: changing an agent's model is platform_update_agent."
        ),
        category="analytics",
        parameters=NO_PARAMETERS,
        permission_level="read",
        tags=["analytics", "costs", "savings", "recommendations", "models"],
        examples=["how can I cut my model costs?", "any cost saving suggestions?"],
    ))
