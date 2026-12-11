"""Workspace info, memory, integrations, and system health ActionDefinitions."""

from .action_registry import ActionDefinition, ActionRegistry


def register_workspace_actions_defs(registry: ActionRegistry) -> None:
    """Register workspace info, memory, integrations, and system health actions.

    Note: Named register_workspace_actions_defs to avoid collision with
    workspace_actions.register_workspace_actions (file I/O tools).
    """

    # ── Workspace Info ───────────────────────────────────────────────

    registry.register(ActionDefinition(
        name="platform_get_workspace_info",
        description=(
            "Get workspace metadata — name, plan, whether it is personal, agent and "
            "document counts, creation date. Use when the user asks about their workspace or account. "
            "For agent details, use platform_list_agents instead."
        ),
        category="workspace",
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
        },
        permission_level="read",
        tags=["workspace", "account", "info"],
        examples=[
            "what workspace am I in?",
            "show workspace info",
        ],
    ))

    # ── Memory ───────────────────────────────────────────────────────

    registry.register(ActionDefinition(
        name="platform_get_memory_stats",
        description=(
            "Get memory system statistics — total memories, types, storage usage. "
            "Use when the user asks about memory stats or what the system remembers. "
            "For searching specific memories, use platform_search_memory instead."
        ),
        category="memory",
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
        },
        permission_level="read",
        tags=["memory", "context", "storage"],
        examples=[
            "how many memories do you have?",
            "what do you remember?",
            "memory stats",
        ],
    ))

    registry.register(ActionDefinition(
        name="platform_resume_context",
        description=(
            "Answer 'where did we leave off?' — the user's recent threads "
            "with their checkpoint summaries, recent decisions, open loops "
            "and suggested next steps. Use whenever the user asks what they "
            "were working on, wants to pick something back up, or returns "
            "after a gap. Read-only."
        ),
        category="memory",
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
        },
        permission_level="read",
        promoted=True,
        tags=["memory", "resume", "continuity", "threads"],
        examples=[
            "where did we leave off?",
            "what were we working on yesterday?",
            "pick up where we left off",
            "what's still open?",
        ],
    ))

    registry.register(ActionDefinition(
        name="platform_checkpoint_thread",
        description=(
            "Checkpoint the current conversation into thread memory: a "
            "summary of where things got to, plus any decisions and open "
            "loops, so 'where did we leave off?' works later. Use when the "
            "user asks to save progress / remember where we are. Runs on the "
            "CURRENT conversation unless a chat_id is given."
        ),
        category="memory",
        parameters={
            "type": "object",
            "properties": {
                "chat_id": {
                    "type": "string",
                    "description": (
                        "Optional chat to checkpoint; defaults to the current "
                        "conversation."
                    ),
                },
            },
            "required": [],
        },
        permission_level="write",
        requires_confirmation=False,
        tags=["memory", "thread", "checkpoint", "continuity"],
        examples=[
            "save where we are",
            "checkpoint this conversation",
            "remember where we left off here",
        ],
    ))

    # ── Integrations ─────────────────────────────────────────────────

    registry.register(ActionDefinition(
        name="platform_list_connected_apps",
        description=(
            "List external apps connected to the workspace via Composio (Slack, "
            "Gmail, GitHub, etc.), and the apps the workspace's agents need that "
            "are not connected yet, with the agents that need each. Use to check "
            "what integrations are available before using Composio tools, and before "
            "saying an app is connected after a sign-in. To connect one, "
            "platform_connect_app with its app_name; to disconnect one, "
            "platform_disconnect_app with its app_name (the person approves first)."
        ),
        category="integrations",
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
        },
        permission_level="read",
        tags=["integrations", "apps", "composio", "connections"],
        examples=[
            "what apps are connected?",
            "list my integrations",
            "show connected services",
        ],
    ))

    # ── System Health ────────────────────────────────────────────────

    registry.register(ActionDefinition(
        name="platform_get_system_health",
        description=(
            "Check platform health — database, Redis, API, RAG pipeline, CPU, "
            "memory, disk. Use for quick system status checks or when something "
            "seems broken."
        ),
        category="infrastructure",
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
        },
        permission_level="read",
        super_admin_only=True,
        promoted=True,
        tags=["health", "status", "infrastructure", "monitoring"],
        examples=[
            "is the system healthy?",
            "check system health",
            "is everything working?",
            "platform health check",
        ],
    ))

    # ── PRD-143 S11: administration surface — workspace + system settings ──
    # The workspace-settings tool is fail-closed on a key whitelist
    # (handlers_workspace.OPERATOR_WORKSPACE_SETTINGS_KEYS) and, since F147,
    # admin_only: a workspace owner/admin drives it. System settings are
    # platform-wide (every tenant's), so since F147 they are super_admin_only,
    # and still confirmed.

    registry.register(ActionDefinition(
        name="platform_update_workspace_settings",
        description=(
            "Update a workspace setting. Supported keys: 'byok_overrides' "
            "(per-provider bring-your-own-key toggles, e.g. {\"openai\": true}) "
            "and 'default_notification_channel' (in_app, webhook, telegram or "
            "slack). Other settings have dedicated tools (power mode, widget "
            "config, autonomy) — this tool refuses keys outside its whitelist."
        ),
        category="settings",
        parameters={
            "type": "object",
            "properties": {
                "key": {
                    "type": "string",
                    "enum": ["byok_overrides", "default_notification_channel"],
                    "description": "Which workspace setting to update.",
                },
                "value": {
                    "description": (
                        "For byok_overrides: an object of provider -> boolean. "
                        "For default_notification_channel: the channel name."
                    ),
                },
            },
            "required": ["key", "value"],
        },
        permission_level="write",
        requires_confirmation=False,
        admin_only=True,  # F147
        tags=["settings", "workspace", "byok", "notifications", "configuration"],
        examples=[
            "use my own OpenAI key for this workspace",
            "turn off BYOK for anthropic",
            "set the default notification channel to telegram",
        ],
    ))

    registry.register(ActionDefinition(
        name="platform_list_system_settings",
        description=(
            "List platform system settings (optionally filtered by category). "
            "Only the platform super admin lists them: they are the install's "
            "own configuration, not a workspace's. They are the database-backed "
            "configuration that replaces .env. Sensitive values are always masked. Each setting says where its value comes "
            "from (source: 'here' when set in Settings or by you, 'environment', "
            "or 'default') and whether it is locked (only the environment can "
            "change it). Use before updating a setting or when the user asks "
            "how the platform is configured."
        ),
        category="settings",
        parameters={
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "description": "Optional category filter (e.g. 'llm', 'email').",
                },
            },
        },
        permission_level="read",
        requires_confirmation=False,
        super_admin_only=True,  # the install's own settings: the same tier as platform_update_system_setting
        tags=["settings", "system", "configuration", "platform"],
        examples=[
            "list the system settings",
            "show the llm configuration settings",
            "what platform settings exist?",
        ],
    ))

    registry.register(ActionDefinition(
        name="platform_update_system_setting",
        description=(
            "Update one platform system setting by category + key. This is "
            "PLATFORM-WIDE — it changes behaviour for every workspace, which "
            "is why it always asks for confirmation first. Use "
            "platform_list_system_settings to find the category and key. A "
            "value saved here wins over the environment's. A locked setting "
            "cannot be changed here: it is refused, and the person changes it "
            "in the install's environment."
        ),
        category="settings",
        parameters={
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "description": "The setting's category (e.g. 'llm').",
                },
                "key": {
                    "type": "string",
                    "description": "The setting's key within the category.",
                },
                "value": {
                    "type": "string",
                    "description": "The new value (stored as a string).",
                },
            },
            "required": ["category", "key", "value"],
        },
        permission_level="write",
        requires_confirmation=True,
        super_admin_only=True,  # F147: platform-wide, every tenant's
        tags=["settings", "system", "configuration", "platform"],
        examples=[
            "change the default LLM model setting",
            "update the email sender system setting",
        ],
    ))
