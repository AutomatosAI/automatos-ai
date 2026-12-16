"""Tool and LLM listing/discovery ActionDefinitions."""

from .action_registry import ActionDefinition, ActionRegistry


def register_tools_llms_actions(registry: ActionRegistry) -> None:
    """Register tool listing, LLM listing, and datasource discovery actions."""

    registry.register(ActionDefinition(
        name="platform_list_tools",
        description=(
            "List all available tools — platform actions, Composio integrations, "
            "and internal tools. Grouped by category with descriptions and connection "
            "status. Use when the user asks what tools are available, what can be done, "
            "or when Auto needs to discover capabilities for workflow design."
        ),
        category="discovery",
        parameters={
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "enum": ["platform", "composio", "all"],
                    "description": "Filter by tool type. Defaults to 'all'.",
                },
                "search": {
                    "type": "string",
                    "description": "Fuzzy search across tool names and descriptions.",
                },
                "connected_only": {
                    "type": "boolean",
                    "description": "Only show tools with active connections. Defaults to false.",
                },
            },
            "required": [],
        },
        permission_level="read",
        tags=["tools", "discovery", "capabilities", "integrations"],
        examples=[
            "what tools can I use?",
            "list my tools",
            "what integrations are available?",
            "show connected tools",
            "search tools for github",
        ],
    ))

    registry.register(ActionDefinition(
        name="platform_list_llms",
        description=(
            "List the models this workspace can use now, as the model picker lists them: each with who pays "
            "(your key, credits, the install's key, free, your server), its price, context window and what it "
            "can do. Under the owner's limit it lists only the models on the workspace's list. Filter by "
            "capability, price tier, provider, who pays or a search word; the answer says when more models "
            "match. Ask what_a_key_would_add to also list the providers a key would open, and how many "
            "models each would add. Ask show_limit for the owner's limit: whether it is on, the models on "
            "the list (callable or not) and the workspace's default. Use it before naming a model for an "
            "agent or for Auto, and when the person asks which models they have or what they cost. Nothing "
            "is installed: a model the workspace can call is ready to choose."
        ),
        category="discovery",
        parameters={
            "type": "object",
            "properties": {
                "purpose": {
                    "type": "string",
                    "enum": ["agent", "auto"],
                    "description": "What the model is for: an agent (default) or Auto itself.",
                },
                "capability": {
                    "type": "string",
                    "enum": ["tools", "vision", "json", "reasoning"],
                    "description": "Only models that can do this.",
                },
                "tier": {
                    "type": "string",
                    "enum": ["free", "budget", "mid", "premium"],
                    "description": "Only models in this price tier.",
                },
                "who_pays": {
                    "type": "string",
                    "enum": ["own_key", "credits", "install_key", "free", "own_server"],
                    "description": "Only models paid this way.",
                },
                "provider": {
                    "type": "string",
                    "description": "Only models served by this provider (openai, anthropic, openrouter…).",
                },
                "search": {
                    "type": "string",
                    "description": "A word in the model's name, id or description.",
                },
                "sort_by": {
                    "type": "string",
                    "enum": ["suggested", "cost", "context", "name"],
                    "description": "Order: each provider's suggested model first (default), cheapest, "
                                   "largest context window, or by name.",
                },
                "limit": {
                    "type": "integer",
                    "description": "How many models to list. Defaults to 20, at most 50.",
                },
                "what_a_key_would_add": {
                    "type": "boolean",
                    "description": "Also list the providers a key would open, and how many models each adds.",
                },
                "show_limit": {
                    "type": "boolean",
                    "description": "Also give the owner's limit as it stands (model_limit): whether the "
                                   "workspace is limited to chosen models, every model on its list (callable "
                                   "or not) and the workspace's default model with whether the list holds it.",
                },
            },
            "required": [],
        },
        permission_level="read",
        tags=["models", "llm", "discovery", "pricing", "keys"],
        examples=[
            "what models are available?",
            "list LLMs",
            "cheapest model with tool support",
            "show models with vision capability",
            "which models can I use?",
            "what would an OpenAI key add?",
            "is this workspace limited to chosen models?",
        ],
    ))

    registry.register(ActionDefinition(
        name="platform_list_datasources",
        description=(
            "List all data sources — document collections (RAG knowledge base), "
            "database connections (NL2SQL), and live telemetry datasources (Prometheus/AMP, Loki). "
            "Shows document counts, chunk totals, file types, database connection details, "
            "and enabled workspace telemetry datasources (scoped to the calling agent). Use when "
            "the user asks about their data, documents, databases, Prometheus/Loki, or cluster telemetry."
        ),
        category="discovery",
        parameters={
            "type": "object",
            "properties": {
                "type": {
                    "type": "string",
                    "enum": ["documents", "databases", "telemetry", "all"],
                    "description": "Filter by data source type. Defaults to 'all'.",
                },
            },
            "required": [],
        },
        permission_level="read",
        tags=["data", "documents", "databases", "rag", "nl2sql", "telemetry", "prometheus", "loki", "observability", "discovery"],
        examples=[
            "what data sources do I have?",
            "show my databases",
            "what documents are indexed?",
            "what Prometheus or Loki datasources are connected?",
            "list datasources",
        ],
    ))
