/**
 * PRD-293 §4.8, US-306, US-413 — the settings register, as the browser needs it: each setting's category and key,
 * its section, its label, and whether it sits in its section's folded Advanced card (D30).
 *
 * A copy of `orchestrator/reports/settings-register.json` (written by `orchestrator/scripts/dump_settings_register.py`
 * from `orchestrator/core/settings_register/`), field for field and in its order, for two readers: "Search
 * settings", which finds a setting by its label, and the Advanced card, which draws the rows marked advanced (a row
 * the system-settings read answers carries its section, label and help, but not whether it is advanced). The
 * frontend is built without the backend tree, so the dump cannot be read at runtime; `__tests__/settings-register.test.ts`
 * fails whenever this list and the dump differ. After the register changes and the dump is written again, change
 * this list to match it.
 */
import type { SettingsSectionId } from '@/lib/settings/sections'

export interface RegisterSetting {
  /** The system-settings category; `workspace` for a workspace setting. */
  readonly category: string
  /** The system-settings key; for a workspace setting, its settings path. */
  readonly key: string
  readonly section: SettingsSectionId
  /** The words a person reads. */
  readonly label: string
  /** Drawn in the section's folded Advanced card (D30). */
  readonly advanced: boolean
}

/** The category of a workspace setting: not a system-settings row. */
export const WORKSPACE_CATEGORY = 'workspace'

/** The element id a setting's row carries, so an address's hash can open the section at it. */
export function settingAnchor(category: string, key: string): string {
  return `setting-${category}.${key}`
}

export const SETTINGS_REGISTER: readonly RegisterSetting[] = Object.freeze([
  { category: "agent_heartbeat", key: "max_tool_iterations", section: "auto", label: "Tool turns per heartbeat", advanced: true },
  { category: "agent_runs", key: "input_max_chars", section: "limits", label: "Longest input for one agent run", advanced: true },
  { category: "api_rate_limiting", key: "requests_per_minute", section: "limits", label: "Requests a minute", advanced: false },
  { category: "api_rate_limiting", key: "server_key_requests_per_minute", section: "limits", label: "Requests a minute for one server key", advanced: false },
  { category: "chatbot", key: "action_retry_budget", section: "auto", label: "Retries after an unknown action", advanced: true },
  { category: "chatbot", key: "knowledge_prefetch", section: "auto", label: "Search the documents before answering", advanced: true },
  { category: "chatbot", key: "max_tool_iterations", section: "auto", label: "Tool turns per message", advanced: true },
  { category: "chatbot", key: "param_retry_budget", section: "auto", label: "Retries after invalid parameters", advanced: true },
  { category: "chatbot", key: "release_db_between_model_calls", section: "auto", label: "Free the database while the model thinks", advanced: true },
  { category: "composio", key: "denied_actions", section: "blocked-actions", label: "Blocked actions", advanced: false },
  { category: "content_creation", key: "blog_cover_model", section: "models", label: "Model for blog cover images", advanced: true },
  { category: "content_creation", key: "blog_cover_provider", section: "models", label: "Provider for blog cover images", advanced: true },
  { category: "coordination", key: "verifier_fallback_model", section: "models", label: "Model that checks a task no mapping covers", advanced: true },
  { category: "coordination", key: "verifier_model_mapping", section: "models", label: "Which model checks a Mission task", advanced: true },
  { category: "decision_engine", key: "classifier_mode", section: "models", label: "Decision engine: Classifier", advanced: true },
  { category: "decision_engine", key: "hold_risk_mode", section: "models", label: "Decision engine: Hold risk", advanced: true },
  { category: "decision_engine", key: "min_confidence", section: "models", label: "Decision engine: Confidence needed", advanced: true },
  { category: "decision_engine", key: "model", section: "models", label: "Decision engine: Model", advanced: true },
  { category: "decision_engine", key: "provider", section: "models", label: "Decision engine: Route", advanced: true },
  { category: "decision_engine", key: "report_triage_mode", section: "models", label: "Decision engine: Report triage", advanced: true },
  { category: "decision_engine", key: "rerank_candidates", section: "models", label: "Decision engine: Rerank candidates", advanced: true },
  { category: "decision_engine", key: "rerank_min_keep", section: "models", label: "Decision engine: Rerank minimum kept", advanced: true },
  { category: "decision_engine", key: "rerank_min_probability", section: "models", label: "Decision engine: Rerank keep threshold", advanced: true },
  { category: "decision_engine", key: "session_end_mode", section: "models", label: "Decision engine: Session end", advanced: true },
  { category: "decision_engine", key: "ticket_assign_mode", section: "models", label: "Decision engine: Ticket assignment", advanced: true },
  { category: "decision_engine", key: "timeout_seconds", section: "models", label: "Decision engine: Time limit (seconds)", advanced: true },
  { category: "decision_engine", key: "tool_rerank_mode", section: "models", label: "Decision engine: Tool rerank", advanced: true },
  { category: "embeddings", key: "cache_dir", section: "models", label: "Embeddings: Model cache folder", advanced: false },
  { category: "embeddings", key: "chunk_size", section: "models", label: "Embeddings: Chunk size", advanced: false },
  { category: "embeddings", key: "dimensions", section: "models", label: "Embeddings: Vector size", advanced: false },
  { category: "embeddings", key: "model", section: "models", label: "Embeddings: Model", advanced: false },
  { category: "embeddings", key: "provider", section: "models", label: "Embeddings: Provider", advanced: false },
  { category: "embeddings", key: "rag_recency_prior", section: "models", label: "Lift for the newest document", advanced: true },
  { category: "embeddings", key: "rag_upload_prior", section: "models", label: "Lift for the owner's own documents", advanced: true },
  { category: "embeddings", key: "rerank_enabled", section: "models", label: "Reranking", advanced: false },
  { category: "embeddings", key: "rerank_model", section: "models", label: "Reranking model", advanced: false },
  { category: "general", key: "coordinator_consistency_check_enabled", section: "auto", label: "Check a Mission's tasks against each other", advanced: true },
  { category: "general", key: "memory_store_max_chars", section: "auto", label: "Longest message kept in memory", advanced: true },
  { category: "llm_cost_audit", key: "mission_budget_alert_usd", section: "limits", label: "Warn when one Mission spends more than", advanced: true },
  { category: "llm_cost_audit", key: "spend_ceiling_usd", section: "limits", label: "Daily spend limit", advanced: false },
  { category: "memory", key: "distill_model", section: "models", label: "Model that writes memories", advanced: true },
  { category: "memory", key: "distill_provider", section: "models", label: "Provider for the memory model", advanced: true },
  { category: "memory", key: "relevance_floor", section: "auto", label: "Least similarity for a memory to be used", advanced: true },
  { category: "model_policy", key: "orchestrator_allowlist", section: "models", label: "The only models Auto may use", advanced: true },
  { category: "model_policy", key: "orchestrator_quarantine", section: "models", label: "Models Auto may never use", advanced: true },
  { category: "model_policy", key: "turn_cost_ceiling_usd", section: "limits", label: "Spend for one chat turn", advanced: true },
  { category: "orchestrator_llm", key: "credential_name_anthropic", section: "models", label: "Credential name for Anthropic", advanced: true },
  { category: "orchestrator_llm", key: "credential_name_azure", section: "models", label: "Credential name for Azure", advanced: true },
  { category: "orchestrator_llm", key: "credential_name_google", section: "models", label: "Credential name for Google", advanced: true },
  { category: "orchestrator_llm", key: "credential_name_huggingface", section: "models", label: "Credential name for Hugging Face", advanced: true },
  { category: "orchestrator_llm", key: "credential_name_openai", section: "models", label: "Credential name for OpenAI", advanced: true },
  { category: "orchestrator_llm", key: "max_tokens", section: "models", label: "Auto's default: Longest reply", advanced: false },
  { category: "orchestrator_llm", key: "model", section: "models", label: "Auto's default: Model", advanced: false },
  { category: "orchestrator_llm", key: "provider", section: "models", label: "Auto's default: Provider", advanced: false },
  { category: "orchestrator_llm", key: "temperature", section: "models", label: "Auto's default: Temperature", advanced: false },
  { category: "proactive", key: "mode", section: "auto", label: "Proactive Auto on this install", advanced: true },
  { category: "rag", key: "contextual_annotation_model", section: "models", label: "Model that writes those notes", advanced: true },
  { category: "rag", key: "contextual_annotations_enabled", section: "models", label: "Note where each piece of a document sits", advanced: true },
  { category: "rag", key: "hybrid_enabled", section: "models", label: "Search by words as well as meaning", advanced: true },
  { category: "rag", key: "query_enhancement_enabled", section: "models", label: "Rewrite the question before searching", advanced: true },
  { category: "recipe", key: "default_max_iterations", section: "limits", label: "Tool turns per Playbook step", advanced: true },
  { category: "recipe", key: "empty_completion_fallback_model", section: "models", label: "Model for a last try after empty answers", advanced: true },
  { category: "recipe", key: "empty_completion_retry_budget", section: "models", label: "Retries after an empty answer", advanced: true },
  { category: "socials", key: "enabled", section: "socials", label: "Socials on this install", advanced: false },
  { category: "socials", key: "media_actions", section: "socials", label: "Media actions Socials may call", advanced: true },
  { category: "socials", key: "post_actions", section: "socials", label: "Actions that publish a post", advanced: true },
  { category: "system_llm", key: "max_tokens", section: "models", label: "System model: Longest reply", advanced: false },
  { category: "system_llm", key: "model", section: "models", label: "System model: Model", advanced: false },
  { category: "system_llm", key: "provider", section: "models", label: "System model: Provider", advanced: false },
  { category: "system_llm", key: "temperature", section: "models", label: "System model: Temperature", advanced: false },
  { category: "system_logging", key: "log_format", section: "logging", label: "Log format", advanced: false },
  { category: "system_logging", key: "log_level", section: "logging", label: "Log level", advanced: false },
  { category: "voice", key: "live_enabled", section: "voice", label: "Auto Live on this install", advanced: false },
  { category: "voice", key: "retell_agent_id", section: "voice", label: "Voice provider's agent id", advanced: false },
  { category: "voice", key: "retell_api_key", section: "voice", label: "Voice provider's key", advanced: false },
  { category: "voice", key: "retell_webhook_secret", section: "voice", label: "Voice provider's webhook secret", advanced: false },
  { category: "workspace", key: "orchestrator.communication_style", section: "auto", label: "How much Auto writes", advanced: false },
  { category: "workspace", key: "orchestrator.harness.mode", section: "auto", label: "Weekly review", advanced: false },
  { category: "workspace", key: "orchestrator.heartbeat.active_hours_end", section: "auto", label: "Heartbeat: active until", advanced: false },
  { category: "workspace", key: "orchestrator.heartbeat.active_hours_start", section: "auto", label: "Heartbeat: active from", advanced: false },
  { category: "workspace", key: "orchestrator.heartbeat.checklist", section: "auto", label: "Heartbeat: what to check", advanced: false },
  { category: "workspace", key: "orchestrator.heartbeat.enabled", section: "auto", label: "Heartbeat", advanced: false },
  { category: "workspace", key: "orchestrator.heartbeat.interval_minutes", section: "auto", label: "Heartbeat: how often (minutes)", advanced: false },
  { category: "workspace", key: "orchestrator.heartbeat.timezone", section: "auto", label: "Heartbeat: time zone", advanced: false },
  { category: "workspace", key: "orchestrator.personality_mode", section: "auto", label: "Personality", advanced: false },
  { category: "workspace", key: "orchestrator.preferred_channel", section: "auto", label: "Where Auto asks its questions", advanced: false },
  { category: "workspace", key: "orchestrator.proactive_level", section: "auto", label: "What Auto does with what it finds", advanced: false },
  { category: "workspace", key: "orchestrator.thinking_level", section: "auto", label: "Thinking", advanced: false },
  { category: "workspace", key: "proactive.caps.max_interval_minutes", section: "auto", label: "Longest time between check-ins (minutes)", advanced: false },
  { category: "workspace", key: "proactive.caps.max_model_runs_per_day", section: "auto", label: "Check-ins a day", advanced: false },
  { category: "workspace", key: "proactive.caps.max_new_per_person_per_day", section: "auto", label: "New suggestions per person a day", advanced: false },
  { category: "workspace", key: "proactive.caps.max_open_per_agent", section: "auto", label: "Open suggestions per agent", advanced: false },
  { category: "workspace", key: "proactive.caps.max_open_per_person", section: "auto", label: "Open suggestions per person", advanced: false },
  { category: "workspace", key: "proactive.caps.max_suggestions_per_run", section: "auto", label: "Suggestions per check-in", advanced: false },
  { category: "workspace", key: "proactive.caps.min_interval_minutes", section: "auto", label: "Shortest time between check-ins (minutes)", advanced: false },
  { category: "workspace", key: "proactive.enabled", section: "auto", label: "Acting on its own", advanced: false },
  { category: "workspace", key: "socials.enabled", section: "socials", label: "Socials in this workspace", advanced: false },
  { category: "workspace", key: "socials.media_monthly_cap_usd", section: "socials", label: "Media spend a month (USD)", advanced: false },
  { category: "workspace", key: "socials.series_approval", section: "socials", label: "Series approval", advanced: false },
  { category: "workspace", key: "voice_live.enabled", section: "voice", label: "Auto Live in this workspace", advanced: false },
  { category: "workspace", key: "voice_live.monthly_cap_minutes", section: "voice", label: "Minutes a month", advanced: false },
  { category: "workspace", key: "voice_live.retell_voice_id", section: "voice", label: "Voice", advanced: false },
] satisfies readonly RegisterSetting[])

/**
 * The settings no page draws, by anchor: only the API reads and writes them, so a search does not offer them
 * (PRD-315 1.11). One that gets a row must leave this list (`__tests__/setting-anchors.test.tsx`).
 */
export const SETTINGS_WITH_NO_ROW: readonly string[] = Object.freeze([
  settingAnchor(WORKSPACE_CATEGORY, 'socials.media_monthly_cap_usd'),
  settingAnchor(WORKSPACE_CATEGORY, 'socials.series_approval'),
])

/** The settings a search finds: each has a name, and a row to land on. */
export function searchedSettings(): readonly RegisterSetting[] {
  return SETTINGS_REGISTER.filter(({ category, key, label }) => (
    label.trim() !== '' && !SETTINGS_WITH_NO_ROW.includes(settingAnchor(category, key))
  ))
}

/** The system-settings rows the register puts in a section's Advanced card. */
export function advancedSettingsOf(section: SettingsSectionId): readonly RegisterSetting[] {
  return SETTINGS_REGISTER.filter((entry) => entry.section === section && entry.advanced && entry.category !== WORKSPACE_CATEGORY)
}
