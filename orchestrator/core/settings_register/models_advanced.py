"""PRD-293 §4.8 and D30: live install-wide model settings with no screen of their own.

Each sits in Models' folded Advanced card: which models may hold Auto's seat (PRD-223), the
decision engine's dials (PRD-248) and what a Playbook step does with an empty answer.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

from core.settings_register.entry import OPERATOR, SettingEntry, seed_fields

SECTION = "models"
DECISION_ENGINE = "decision_engine"

_ENGINE = "orchestrator/core/llm/decisions/engine.py"
_MODEL_POLICY = "orchestrator/core/llm/model_policy.py"
_CONFIG = "orchestrator/config.py"

_OFF_SHADOW_LIVE = {"options": ["off", "shadow", "live"]}
_OFF_SHADOW = {"options": ["off", "shadow"]}


def _advanced(
    category: str, key: str, label: str, readers: tuple[str, ...], default: str, value_type: str,
    description: str, *, help: str, required: bool = False, rules: Optional[Mapping[str, Any]] = None,
) -> SettingEntry:
    return SettingEntry(
        category=category, key=key, section=SECTION, label=label, changed_by=OPERATOR, readers=readers,
        default=default, advanced=True, help=help,
        seed=seed_fields(value_type, description, required=required, rules=rules),
    )


def _engine(
    key: str, label: str, default: str, value_type: str, description: str, rules: Mapping[str, Any], *,
    help: str,
) -> SettingEntry:
    return _advanced(DECISION_ENGINE, key, f"Decision engine: {label}", (_ENGINE,), default, value_type,
                     description, help=help, rules=rules)


_MODEL_POLICY_ENTRIES = (
    _advanced(
        "model_policy", "orchestrator_quarantine", "Models Auto may never use", (_MODEL_POLICY,),
        '["openai/gpt-5.6-sol-pro"]', "string",
        "JSON list of model ids BLOCKED from the orchestrator (Auto) "
        "seat. A quarantined model is rejected at the settings route "
        "and, fail-closed, at agent activation (falls back to the "
        "orchestrator default). Seeded with the model from the "
        "2026-07-31 incident (PRD-223 D2).",
        help="Models that may never sit in Auto's seat, as a JSON list of model ids.",
    ),
    _advanced(
        "model_policy", "orchestrator_allowlist", "The only models Auto may use", (_MODEL_POLICY,), "[]", "string",
        "JSON list of model ids permitted in the orchestrator (Auto) "
        "seat. Empty = quarantine-only mode (any non-quarantined model "
        "passes). Non-empty = strict mode: ONLY listed models pass. "
        "Populate this to hard-lock Auto's chair (PRD-223).",
        help="When not empty, the only models that may sit in Auto's seat, as a JSON list of model ids.",
    ),
)

_EMPTY_ANSWER_ENTRIES = (
    _advanced(
        "recipe", "empty_completion_retry_budget", "Retries after an empty answer", (_CONFIG,), "4", "number",
        "How many times to retry an LLM call that returns an empty "
        "completion (no content AND no tool_calls — typically an "
        "OpenRouter empty-choices event). Without this, the recipe "
        "tool loop treats empty as 'LLM done' and the step finishes "
        "without ever calling its final tool (e.g. platform_submit_report). "
        "Retries use exponential backoff (0.5s, 1s, 2s, 4s).",
        help="How many times a Playbook step retries a model call that came back empty.",
        required=True, rules={"min": 0, "max": 8},
    ),
    _advanced(
        "recipe", "empty_completion_fallback_model", "Model for a last try after empty answers", (_CONFIG,),
        "anthropic/claude-sonnet-4.6", "string",
        "If all empty_completion_retry_budget retries against the "
        "agent's primary model still return empty, do one final attempt "
        "with this fallback model. Lets a step survive sustained "
        "provider degradation on a specific model (e.g. Gemini 2.5 Pro "
        "empty-choices windows) so the step still emits its final "
        "tool call. Set to empty string to disable model fallback.",
        help="The model a Playbook step tries once more after every retry came back empty; empty turns this "
             "off.",
        rules={},
    ),
)

_ENGINE_MODES = (
    _engine(
        "classifier_mode", "Classifier", "off", "string",
        "Auto's complexity classifier and the decision engine. off = "
        "today's tiers only. shadow = the engine runs beside every "
        "classified turn and logs agreement to DECISION_SHADOW_LOG_PATH "
        "without changing the verdict. live = a decision above "
        "min_confidence replaces the Tier-3 LLM call; below it Tier 3 "
        "runs as before.",
        _OFF_SHADOW_LIVE,
        help="The decision engine beside Auto's complexity classifier: off, shadow (it only logs) or live (a "
             "confident decision replaces the classifier's model call).",
    ),
    _engine(
        "tool_rerank_mode", "Tool rerank", "off", "string",
        "The tool-surface rerank (PRD-248 S4). off = the embedding top-K "
        "as today. shadow = the engine judges a wider candidate list beside "
        "every narrowed turn and logs its cut (DECISION_SHADOW_LOG_PATH) "
        "without changing the surface. live = the reranked cut replaces the "
        "embedding top-K; any miss keeps the embedding cut.",
        _OFF_SHADOW_LIVE,
        help="The decision engine's cut of the tools offered to Auto each turn: off, shadow (it only logs) or "
             "live (its cut replaces the embedding shortlist).",
    ),
    _engine(
        "rerank_candidates", "Rerank candidates", "30", "number",
        "How many embedding candidates the rerank judges per turn (one "
        "yes/no question each, one call). Wider finds more, costs tokens.",
        {"min": 5, "max": 120},
        help="How many candidate tools the decision engine judges each turn.",
    ),
    _engine(
        "rerank_min_probability", "Rerank keep threshold", "0.5", "number",
        "An action stays in the surface when the engine's probability that "
        "it helps is at least this. Below it for every candidate = the "
        "'nothing fits' signal in the shadow log.",
        {"min": 0, "max": 1},
        help="The decision engine keeps a tool when its probability that the tool helps is at least this.",
    ),
    _engine(
        "rerank_min_keep", "Rerank minimum kept", "5", "number",
        "The minimum number of actions the rerank keeps (topped up by "
        "probability) so an unsure turn never strips the surface.",
        {"min": 0, "max": 40},
        help="The fewest tools the decision engine's cut keeps, so an unsure turn still has tools.",
    ),
)

_ENGINE_SHADOWS = (
    _engine(
        "ticket_assign_mode", "Ticket assignment", "off", "string",
        "PRD-248 S5, shadow only: when the matcher ranks agents for a "
        "mission task, the engine picks from the same roster beside it and "
        "logs whether it agreed and where its pick sat in the platform's "
        "ranking. Never changes the assignment.",
        _OFF_SHADOW,
        help="Shadow only: the decision engine also picks an agent for each Mission task and logs whether it "
             "agrees; the assignment never changes.",
    ),
    _engine(
        "session_end_mode", "Session end", "off", "string",
        "PRD-248 S5, shadow only: when a Claude Code session posts its "
        "result, the engine judges from the final message whether the work "
        "is complete, whether nothing was done, and whether the owner is "
        "needed; logged beside what the board did with the ticket.",
        _OFF_SHADOW,
        help="Shadow only: the decision engine judges each finished Claude Code session's result and logs it "
             "beside what the board did.",
    ),
    _engine(
        "hold_risk_mode", "Hold risk", "off", "string",
        "PRD-248 S5, shadow only: when a question or approval is raised "
        "(a held command, an ask), the engine scores its blast radius on "
        "five levels, names the intent, and says whether a non-technical "
        "owner could judge it; logged with the grant id so the human's "
        "eventual answer can be joined. Never grants or denies.",
        _OFF_SHADOW,
        help="Shadow only: the decision engine scores the risk of each held command or question and logs it; "
             "it never grants or denies.",
    ),
    _engine(
        "report_triage_mode", "Report triage", "off", "string",
        "PRD-248 S5, shadow only: when a report lands or a heartbeat "
        "finishes, the engine says whether the owner should act on it "
        "today and how severe it is; logged beside where the platform "
        "sent it. Never changes a notification.",
        _OFF_SHADOW,
        help="Shadow only: the decision engine says whether a new report needs the owner today and logs it; "
             "notifications never change.",
    ),
)

_ENGINE_ROUTE = (
    _engine(
        "provider", "Route", "openrouter", "string",
        "Which route answers decisions. openrouter = TypeSafe Jev through "
        "the platform's OpenRouter key (beta endpoint, nothing new to set). "
        "typesafe = direct, needs TYPESAFE_API_KEY. llm = the system_llm "
        "tier through a JSON adapter — the no-cloud-key baseline.",
        {"options": ["openrouter", "typesafe", "llm", "bedrock", "own_server"]},
        help="Which route answers the decision engine: openrouter, typesafe, llm (the System model), bedrock "
             "or own_server.",
    ),
    _engine(
        "model", "Model", "", "string",
        "Model id override for the route. Empty = the pinned default "
        "(typesafe/jev-1.13 via OpenRouter, jev-1.13.0 direct). Pin a "
        "version whenever thresholds are tuned against it.",
        {},
        help="The decision engine's model id; empty uses the route's pinned default.",
    ),
    _engine(
        "timeout_seconds", "Time limit (seconds)", "2.5", "number",
        "Hard wall per decision call: one attempt, then fail-open to "
        "today's path. Measured from Europe: p50 about 0.35 s, p95 "
        "above 1 s.",
        {"min": 0.2, "max": 30},
        help="How long, in seconds, one decision may take before the platform goes on without it.",
    ),
    _engine(
        "min_confidence", "Confidence needed", "0.7", "number",
        "Live mode only: the confidence a decision must clear to replace "
        "the LLM classifier; below it Tier 3 runs. Tune it from the "
        "shadow scorer's agreement-by-confidence table.",
        {"min": 0, "max": 1},
        help="In live mode, the confidence a decision needs to replace the classifier's model call.",
    ),
)

MODEL_ADVANCED_ENTRIES: tuple[SettingEntry, ...] = (
    *_MODEL_POLICY_ENTRIES, *_EMPTY_ANSWER_ENTRIES, *_ENGINE_MODES, *_ENGINE_SHADOWS, *_ENGINE_ROUTE,
)

__all__ = ["MODEL_ADVANCED_ENTRIES"]
