"""PRD-293 US-306: seeding from the register writes the rows the seed list wrote, field by field.

``BEFORE`` is every row ``seed_system_settings`` wrote before the register, written out as data. Each
row the register seeds under the same category and key is equal to it: default, type, description,
whether required, validation (present or not) and whether sensitive.

These rows changed on purpose, and only these:

* ``api_rate_limiting.requests_per_window`` and ``window_seconds`` are replaced by the two limits
  under the names of what they limit (US-202): ``requests_per_minute`` and
  ``server_key_requests_per_minute``.
* ``system_logging.log_format`` now says what logging accepts: ``text`` (the default) or ``json``.
* ``top_p``, ``frequency_penalty`` and ``presence_penalty`` of ``orchestrator_llm`` and ``system_llm``
  are no longer seeded (US-117, D18): no request read them, so each model uses its provider's own
  defaults for the three.
* ``embeddings.rerank_enabled`` is the one reranking switch, on by default (US-111), and
  ``backend_api_keys.cohere_api_key`` is no longer seeded: the key is kept in the install key store.

``proactive.mode`` is new (US-413), seeded empty so ``PROACTIVE_MODE_DEFAULT`` still decides. So are the
settings their readers read with no row (US-413, ``READ_WITHOUT_A_ROW``), each seeded with the value its
reader used with none, so no install changes what it does. ``agent_runs.input_max_chars`` is new (PRD-274
§8-8), seeded with 20,000, the cap ``POST /api/agents/{id}/execute`` had in code.

PURE: no database.
"""
from __future__ import annotations

from core.llm.defaults import DEFAULT_LLM_MODEL, DEFAULT_LLM_PROVIDER
from core.seeds.seed_system_settings import seed_rows

_ON_OFF = {"options": ["true", "false"]}
_OFF_SHADOW_LIVE = {"options": ["off", "shadow", "live"]}
_OFF_SHADOW = {"options": ["off", "shadow"]}
_TIER_PROVIDERS = {
    "options": ["openrouter", "openai", "anthropic", "google", "azure", "bedrock", "own_server", "huggingface"],
}


def _row(category, key, default, value_type, description, required=False, rules=None, sensitive=False):
    row = {"category": category, "key": key, "default_value": default, "value_type": value_type,
           "description": description, "is_required": required}
    if rules is not None:
        row["validation_rules"] = rules
    if sensitive:
        row["is_sensitive"] = True
    return row


def _tier(category, temperature):
    return [
        _row(category, "provider", DEFAULT_LLM_PROVIDER, "string",
             "Which LLM provider serves this tier. OpenRouter is recommended — one credential covers 400+ models "
             "across vendors. Direct keys for OpenAI, Anthropic, Google and others work too.",
             True, _TIER_PROVIDERS),
        _row(category, "model", DEFAULT_LLM_MODEL, "string",
             "Which model handles requests for this tier. Use the OpenRouter format `provider/model` (e.g. "
             "`google/gemini-2.5-flash`). Auto = premium model for the brain. System = cheap-fast model for the "
             "dozens of internal calls per request.",
             True),
        _row(category, "temperature", temperature, "number",
             "How creative the LLM is. 0 = deterministic and factual. 1 = playful and varied. 0.7 is the sweet "
             "spot for chat; lower for internal tools.",
             False, {"min": 0.0, "max": 2.0, "step": 0.1}),
        _row(category, "max_tokens", "8000", "number",
             "The longest reply this LLM is allowed to write. Higher = more detail but slower and more expensive. "
             "8000 is comfortable for most tasks. The LLM stops earlier if it finishes naturally — this is a "
             "ceiling, not a target.",
             False, {"min": 256, "max": 32000}),
        _row(category, "top_p", "1.0", "number",
             "Nucleus sampling — narrows the LLM's word choices to the top fraction of the probability mass. "
             "1.0 = no narrowing. Most users leave this at 1.0.",
             False, {"min": 0.0, "max": 1.0, "step": 0.05}),
        _row(category, "frequency_penalty", "0.0", "number",
             "Discourages the LLM from repeating the same words. Positive values reduce repetition; 0 is neutral. "
             "Most users leave at 0.",
             False, {"min": -2.0, "max": 2.0, "step": 0.1}),
        _row(category, "presence_penalty", "0.0", "number",
             "Encourages the LLM to bring up new topics. Positive values push for novelty; 0 is neutral. Most "
             "users leave at 0.",
             False, {"min": -2.0, "max": 2.0, "step": 0.1}),
    ]


_GENERAL = [
    _row("general", "coordinator_consistency_check_enabled", "true", "boolean",
         "Run cross-task consistency verification after each mission task. Catches contradictions between "
         "sibling tasks. Adds a small LLM call per task.",
         False, _ON_OFF),
    _row("general", "memory_store_max_chars", "6000", "number",
         "Max characters per message stored in long-term memory. Higher = richer recall but more storage and "
         "cost per save.",
         False, {"min": 500, "max": 20000, "step": 500}),
]

_CREDENTIAL_NAMES = [
    _row("orchestrator_llm", f"credential_name_{provider}", "", "string",
         f"Explicit credential name for {title} (e.g. `development_{provider}`). Leave empty to auto-resolve.")
    for provider, title in (("openai", "Openai"), ("anthropic", "Anthropic"), ("google", "Google"),
                            ("azure", "Azure"), ("huggingface", "Huggingface"))
]

_EMBEDDINGS = [
    _row("embeddings", "provider", "openrouter", "string",
         "Which provider serves embeddings. OpenRouter routes to Qwen/Cohere/OpenAI; `own_server` is your own "
         "model server, at the address OWN_MODEL_EMBEDDING_BASE_URL (else OWN_MODEL_BASE_URL) with the size "
         "OWN_MODEL_EMBEDDING_DIMENSION; pick `disabled` to turn off RAG entirely.",
         True, {"options": ["openrouter", "openai", "google", "cohere", "bedrock", "own_server", "huggingface_local",
                            "huggingface_api", "disabled"]}),
    _row("embeddings", "model", "qwen/qwen3-embedding-8b", "string",
         "Which embedding model converts text to vectors. The default (Qwen3-8B) is multilingual and supports "
         "Matryoshka truncation.",
         True),
    _row("embeddings", "dimensions", "2048", "number",
         "Vector size. Qwen3-8B supports Matryoshka truncation to 2048 (default) or smaller. Must match the "
         "vector store's index dim.",
         False, {"min": 128, "max": 4096}),
    _row("embeddings", "chunk_size", "512", "number", "Document chunk size (characters) for embedding ingestion.",
         False, {"min": 64, "max": 4096}),
    _row("embeddings", "cache_dir", "./model_cache", "string", "Directory for cached embedding model weights."),
    _row("embeddings", "rerank_enabled", "false", "boolean",
         "Re-rank vector search hits with Cohere for 15-30% precision lift. Requires a Cohere API key in Backend "
         "API Keys.",
         False, _ON_OFF),
    _row("embeddings", "rerank_model", "rerank-v3.5", "string", "Cohere rerank model.",
         False, {"options": ["rerank-v3.5", "rerank-english-v3.0", "rerank-multilingual-v3.0"]}),
    _row("embeddings", "rag_upload_prior", "0.05", "number",
         "Retrieval: the lift the owner's own documents get over agents' reports (0.05 = 5%), so an upload wins "
         "a near tie (F088). Only near-equal scores change order. 0 disables.",
         False, {"min": 0, "max": 0.5}),
    _row("embeddings", "rag_recency_prior", "0.02", "number",
         "Retrieval: the lift the newest document among the hits gets over the oldest (0.02 = 2%, scaled in "
         "between), so the newer copy wins a near tie (F088). 0 disables.",
         False, {"min": 0, "max": 0.5}),
]

_OPERATIONAL = [
    _row("system_logging", "log_level", "INFO", "string", "System logging level.",
         False, {"options": ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]}),
    _row("system_logging", "log_format", "json", "string", "Log format.",
         False, {"options": ["json", "text", "structured"]}),
    _row("api_rate_limiting", "requests_per_window", "100", "number", "Maximum requests per time window.",
         False, {"min": 1, "max": 10000}),
    _row("api_rate_limiting", "window_seconds", "60", "number", "Rate limiting time window (seconds).",
         False, {"min": 1, "max": 3600}),
    _row("backend_api_keys", "cohere_api_key", "", "string",
         "Cohere API key for reranking. Get one at dashboard.cohere.com.", sensitive=True),
    _row("llm_cost_audit", "mission_budget_alert_usd", "2.00", "number",
         "Log a WARNING when a single mission's LLM spend exceeds this (USD).",
         False, {"min": 0.10, "max": 100.00, "step": 0.50}),
    _row("llm_cost_audit", "spend_ceiling_usd", "", "number",
         "Daily spend limit (USD) for each workspace, counted over the spend day (SPEND_DAY_START_HOUR in "
         "SPEND_TIMEZONE). Empty: none set here, and SPEND_CEILING_USD applies (0 or unset is no limit). 0: no "
         "limit. Once a workspace's spend reaches it, new board tickets, Missions that would start without a "
         "person's approval, and Proactive Auto's check-ins and Starts wait until the next spend day; running "
         "work and chat are not stopped.",
         False, {"min": 0, "step": 1.00}),
]

_CHATBOT = [
    _row("chatbot", "max_tool_iterations", "40", "number",
         "How many tool-call turns Auto gets per user message before it is forced to wrap up. 40 since "
         "2026-09-16: a build-out turn creates agents, sweeps the marketplace and configures them, and PRD-223's "
         "8 cut it off mid-job. The per-turn cost governor (model_policy.turn_cost_ceiling_usd) is the governing "
         "limit; a mission task uses its power mode's budget instead. Per-agent override: set "
         "agent.configuration.max_iterations.",
         True, {"min": 5, "max": 100}),
    _row("chatbot", "release_db_between_model_calls", "true", "boolean",
         "Before each model call, a chat turn whose database transaction has only read ends it, so the turn "
         "holds no pool connection while the model thinks (F105, night 3: turns held connections through their "
         "whole tool loop and the pool ran dry). A transaction that wrote is never touched. Set false to hold "
         "connections as before."),
    _row("chatbot", "knowledge_prefetch", "true", "boolean",
         "When the workspace has documents and the owner asks a question, search them before Auto's first model "
         "call and put the passages that clear the relevance floor in its prompt, cited by file (F085, night 3: "
         "Auto searched the product's own manual once in 40 questions). One embedding and one search per "
         "question turn. Set false to answer as before."),
    _row("chatbot", "action_retry_budget", "1", "number",
         'How many times the chatbot retries a tool call that returned "action not mapped" before giving up on '
         "that path. Low = fail fast on bad routing; higher = patience for transient mapping issues.",
         True, {"min": 0, "max": 5}),
    _row("chatbot", "param_retry_budget", "1", "number",
         'How many times the chatbot retries a tool call that returned "invalid parameters" before giving up. '
         "The LLM sees the error and corrects the next attempt — usually 1 retry is enough.",
         True, {"min": 0, "max": 5}),
]

_POLICY_AND_RUNS = [
    _row("model_policy", "orchestrator_quarantine", '["openai/gpt-5.6-sol-pro"]', "string",
         "JSON list of model ids BLOCKED from the orchestrator (Auto) seat. A quarantined model is rejected at "
         "the settings route and, fail-closed, at agent activation (falls back to the orchestrator default). "
         "Seeded with the model from the 2026-07-31 incident (PRD-223 D2)."),
    _row("model_policy", "orchestrator_allowlist", "[]", "string",
         "JSON list of model ids permitted in the orchestrator (Auto) seat. Empty = quarantine-only mode (any "
         "non-quarantined model passes). Non-empty = strict mode: ONLY listed models pass. Populate this to "
         "hard-lock Auto's chair (PRD-223)."),
    _row("model_policy", "turn_cost_ceiling_usd", "1.50", "number",
         "Estimated USD spend allowed for a single chat turn's LLM calls before the tool loop is forced to "
         "synthesize an answer with what it has. 0 disables the governor. Estimates use the cost-audit price "
         "map — same numbers as the LLM_CALL log lines (PRD-223).",
         True, {"min": 0, "max": 25}),
    _row("recipe", "default_max_iterations", "25", "number",
         "Default tool-call turns per recipe step. Recipe steps tend to do more work than conversational "
         "replies, so this is higher than the chatbot equivalent. Per-step override: step.max_iterations; "
         "per-agent: agent.configuration.max_iterations.",
         True, {"min": 5, "max": 100}),
    _row("recipe", "empty_completion_retry_budget", "4", "number",
         "How many times to retry an LLM call that returns an empty completion (no content AND no tool_calls — "
         "typically an OpenRouter empty-choices event). Without this, the recipe tool loop treats empty as 'LLM "
         "done' and the step finishes without ever calling its final tool (e.g. platform_submit_report). Retries "
         "use exponential backoff (0.5s, 1s, 2s, 4s).",
         True, {"min": 0, "max": 8}),
    _row("recipe", "empty_completion_fallback_model", "anthropic/claude-sonnet-4.6", "string",
         "If all empty_completion_retry_budget retries against the agent's primary model still return empty, do "
         "one final attempt with this fallback model. Lets a step survive sustained provider degradation on a "
         "specific model (e.g. Gemini 2.5 Pro empty-choices windows) so the step still emits its final tool "
         "call. Set to empty string to disable model fallback.",
         False, {}),
    _row("agent_heartbeat", "max_tool_iterations", "5", "number",
         "How many tool-call turns the heartbeat orchestrator agent gets per scheduled tick. Heartbeats are "
         "short — 5 is usually enough.",
         True, {"min": 1, "max": 20}),
]

_DECISION_ENGINE = [
    _row("decision_engine", "classifier_mode", "off", "string",
         "Auto's complexity classifier and the decision engine. off = today's tiers only. shadow = the engine "
         "runs beside every classified turn and logs agreement to DECISION_SHADOW_LOG_PATH without changing the "
         "verdict. live = a decision above min_confidence replaces the Tier-3 LLM call; below it Tier 3 runs as "
         "before.",
         False, _OFF_SHADOW_LIVE),
    _row("decision_engine", "tool_rerank_mode", "off", "string",
         "The tool-surface rerank (PRD-248 S4). off = the embedding top-K as today. shadow = the engine judges a "
         "wider candidate list beside every narrowed turn and logs its cut (DECISION_SHADOW_LOG_PATH) without "
         "changing the surface. live = the reranked cut replaces the embedding top-K; any miss keeps the "
         "embedding cut.",
         False, _OFF_SHADOW_LIVE),
    _row("decision_engine", "rerank_candidates", "30", "number",
         "How many embedding candidates the rerank judges per turn (one yes/no question each, one call). Wider "
         "finds more, costs tokens.",
         False, {"min": 5, "max": 120}),
    _row("decision_engine", "rerank_min_probability", "0.5", "number",
         "An action stays in the surface when the engine's probability that it helps is at least this. Below it "
         "for every candidate = the 'nothing fits' signal in the shadow log.",
         False, {"min": 0, "max": 1}),
    _row("decision_engine", "rerank_min_keep", "5", "number",
         "The minimum number of actions the rerank keeps (topped up by probability) so an unsure turn never "
         "strips the surface.",
         False, {"min": 0, "max": 40}),
    _row("decision_engine", "ticket_assign_mode", "off", "string",
         "PRD-248 S5, shadow only: when the matcher ranks agents for a mission task, the engine picks from the "
         "same roster beside it and logs whether it agreed and where its pick sat in the platform's ranking. "
         "Never changes the assignment.",
         False, _OFF_SHADOW),
    _row("decision_engine", "session_end_mode", "off", "string",
         "PRD-248 S5, shadow only: when a Claude Code session posts its result, the engine judges from the final "
         "message whether the work is complete, whether nothing was done, and whether the owner is needed; "
         "logged beside what the board did with the ticket.",
         False, _OFF_SHADOW),
    _row("decision_engine", "hold_risk_mode", "off", "string",
         "PRD-248 S5, shadow only: when a question or approval is raised (a held command, an ask), the engine "
         "scores its blast radius on five levels, names the intent, and says whether a non-technical owner could "
         "judge it; logged with the grant id so the human's eventual answer can be joined. Never grants or "
         "denies.",
         False, _OFF_SHADOW),
    _row("decision_engine", "report_triage_mode", "off", "string",
         "PRD-248 S5, shadow only: when a report lands or a heartbeat finishes, the engine says whether the "
         "owner should act on it today and how severe it is; logged beside where the platform sent it. Never "
         "changes a notification.",
         False, _OFF_SHADOW),
    _row("decision_engine", "provider", "openrouter", "string",
         "Which route answers decisions. openrouter = TypeSafe Jev through the platform's OpenRouter key (beta "
         "endpoint, nothing new to set). typesafe = direct, needs TYPESAFE_API_KEY. llm = the system_llm tier "
         "through a JSON adapter — the no-cloud-key baseline.",
         False, {"options": ["openrouter", "typesafe", "llm", "bedrock", "own_server"]}),
    _row("decision_engine", "model", "", "string",
         "Model id override for the route. Empty = the pinned default (typesafe/jev-1.13 via OpenRouter, "
         "jev-1.13.0 direct). Pin a version whenever thresholds are tuned against it.",
         False, {}),
    _row("decision_engine", "timeout_seconds", "2.5", "number",
         "Hard wall per decision call: one attempt, then fail-open to today's path. Measured from Europe: p50 "
         "about 0.35 s, p95 above 1 s.",
         False, {"min": 0.2, "max": 30}),
    _row("decision_engine", "min_confidence", "0.7", "number",
         "Live mode only: the confidence a decision must clear to replace the LLM classifier; below it Tier 3 "
         "runs. Tune it from the shadow scorer's agreement-by-confidence table.",
         False, {"min": 0, "max": 1}),
]

BEFORE = [
    *_GENERAL, *_tier("orchestrator_llm", "0.7"), *_CREDENTIAL_NAMES, *_tier("system_llm", "0.3"),
    *_EMBEDDINGS, *_OPERATIONAL, *_CHATBOT, *_POLICY_AND_RUNS, *_DECISION_ENGINE,
]

RENAMED = {("api_rate_limiting", "requests_per_window"), ("api_rate_limiting", "window_seconds")}
# US-117 (D18): nothing read them; a request uses the provider's own defaults for the three. US-111: the
# reranking key is kept in the install key store, not as a setting.
REMOVED = {
    *((tier, key)
      for tier in ("orchestrator_llm", "system_llm")
      for key in ("top_p", "frequency_penalty", "presence_penalty")),
    ("backend_api_keys", "cohere_api_key"),
}
CORRECTED = {("system_logging", "log_format"), ("embeddings", "rerank_enabled"), ("embeddings", "provider")}
# US-413: settings their readers read with no row; each is seeded with the value that reader used with none.
# Empty is "fall back as before" (the environment variable, then the reader's own default).
READ_WITHOUT_A_ROW = {
    ("memory", "relevance_floor"): "",
    ("memory", "distill_provider"): "",
    ("memory", "distill_model"): "",
    ("content_creation", "blog_cover_provider"): "",
    ("content_creation", "blog_cover_model"): "",
    ("coordination", "verifier_model_mapping"): "",
    ("coordination", "verifier_fallback_model"): "",
    ("rag", "hybrid_enabled"): "true",
    ("rag", "query_enhancement_enabled"): "false",
    ("rag", "contextual_annotations_enabled"): "false",
    ("rag", "contextual_annotation_model"): "claude-haiku-4-5",
}
ADDED = {
    ("api_rate_limiting", "requests_per_minute"),
    ("api_rate_limiting", "server_key_requests_per_minute"),
    ("proactive", "mode"),
    ("agent_runs", "input_max_chars"),  # PRD-274 §8-8: the cap on a run's input, a setting since it left the code
    *READ_WITHOUT_A_ROW,
}


def _by_place(rows):
    return {(row["category"], row["key"]): row for row in rows}


def test_before_holds_the_sixty_two_rows_the_seed_list_wrote():
    assert len(BEFORE) == len(_by_place(BEFORE)) == 62


def test_the_register_seeds_the_same_places_but_the_named_changes():
    seeded = set(_by_place(seed_rows()))
    assert REMOVED <= set(_by_place(BEFORE))
    assert seeded == (set(_by_place(BEFORE)) - RENAMED - REMOVED) | ADDED
    assert len(seed_rows()) == len(seeded)


def test_every_unchanged_row_is_seeded_field_by_field_as_before():
    after = _by_place(seed_rows())
    for place, row in _by_place(BEFORE).items():
        if place in RENAMED | CORRECTED | REMOVED:
            continue
        assert after[place] == row, place


def test_the_log_format_row_offers_what_logging_accepts():
    row = _by_place(seed_rows())[("system_logging", "log_format")]
    assert row["default_value"] == "text"
    assert row["validation_rules"] == {"options": ["text", "json"]}
    assert row["value_type"] == "string" and row["is_required"] is False


def test_the_embeddings_provider_row_adds_azure():
    row = _by_place(seed_rows())[("embeddings", "provider")]
    assert row["default_value"] == "openrouter"
    assert "`azure` uses Microsoft Foundry over v1" in row["description"]
    assert row["validation_rules"] == {
        "options": ["openrouter", "openai", "azure", "google", "cohere", "bedrock", "own_server", "huggingface_local",
                    "huggingface_api", "disabled"],
    }
    assert row["value_type"] == "string" and row["is_required"] is True


def test_the_reranking_switch_is_on_by_default_and_names_the_install_key():
    row = _by_place(seed_rows())[("embeddings", "rerank_enabled")]
    assert row["default_value"] == "true" and row["validation_rules"] == _ON_OFF
    assert row["description"] == (
        "Re-rank vector search hits with Cohere. Uses the install's Cohere key (Settings → Models).")
    assert row["value_type"] == "boolean" and row["is_required"] is False


def test_the_request_limits_default_to_the_environments_defaults():
    after = _by_place(seed_rows())
    assert after[("api_rate_limiting", "requests_per_minute")]["default_value"] == "60"
    assert after[("api_rate_limiting", "server_key_requests_per_minute")]["default_value"] == "600"


def test_proactive_mode_is_seeded_empty():
    row = _by_place(seed_rows())[("proactive", "mode")]
    assert row["default_value"] == "" and row["validation_rules"] == _OFF_SHADOW_LIVE
    assert "is_sensitive" not in row


def test_a_setting_read_without_a_row_is_seeded_with_the_value_its_reader_used():
    after = _by_place(seed_rows())
    assert {place: after[place]["default_value"] for place in READ_WITHOUT_A_ROW} == READ_WITHOUT_A_ROW
    assert all("is_sensitive" not in after[place] for place in READ_WITHOUT_A_ROW)


def test_a_seed_row_is_a_copy_the_register_keeps_unchanged():
    first = _by_place(seed_rows())[("decision_engine", "classifier_mode")]
    first["validation_rules"]["options"].append("changed")
    again = _by_place(seed_rows())[("decision_engine", "classifier_mode")]
    assert again["validation_rules"] == _OFF_SHADOW_LIVE
