"""PRD-293 §4.8 and D25: the Limits section, the operator's ceilings for the whole install.

Three rows on its screen: requests a minute, requests a minute for one server key, and the daily
spend limit. The other spend and tool-turn ceilings sit in its folded Advanced card (D30), with the longest
input one agent run takes (PRD-274 §8-8, ``core/agent_run_input.py``).
"""
from __future__ import annotations

from core.agent_run_input import (
    INPUT_MAX_CATEGORY, INPUT_MAX_CEILING, INPUT_MAX_DEFAULT, INPUT_MAX_ENV, INPUT_MAX_FLOOR, INPUT_MAX_KEY,
)
from core.auth.request_limits import MIN_REQUESTS_PER_MINUTE
from core.settings_register.entry import OPERATOR, SettingEntry, seed_fields

SECTION = "limits"
API_RATE_LIMITING = "api_rate_limiting"
LLM_COST_AUDIT = "llm_cost_audit"

_CONFIG = "orchestrator/config.py"

_REQUEST_LIMITS = "orchestrator/core/auth/request_limits.py"
_REQUEST_LIMIT_RULES = {"min": MIN_REQUESTS_PER_MINUTE, "max": 10000}

_REQUESTS_PER_MINUTE = SettingEntry(
    category=API_RATE_LIMITING, key="requests_per_minute", section=SECTION, label="Requests a minute",
    changed_by=OPERATOR, readers=(_REQUEST_LIMITS,), default="60", env="APP_RATE_LIMIT_PER_MINUTE",
    help="Requests a minute one address may make on each route; it applies once set here, or while the "
         "policy plane enforces.",
    seed=seed_fields(
        "number",
        "Requests a minute from one address, on each route. It applies once it is set here, or "
        "while the policy plane enforces; with neither, no request is limited. A change applies "
        "without a restart.",
        rules=_REQUEST_LIMIT_RULES,
    ),
)

_SERVER_KEY_REQUESTS_PER_MINUTE = SettingEntry(
    category=API_RATE_LIMITING, key="server_key_requests_per_minute", section=SECTION,
    label="Requests a minute for one server key", changed_by=OPERATOR,
    readers=(_REQUEST_LIMITS, "orchestrator/services/key_limits.py"),
    default="600", env="SERVER_KEY_REQUESTS_PER_MINUTE",
    help="Requests a minute any one server key may make; a key's own limit can only be lower.",
    seed=seed_fields(
        "number",
        "Requests a minute any one server key may make. A key's own limit can only be lower. A "
        "change applies without a restart.",
        rules=_REQUEST_LIMIT_RULES,
    ),
)

_SPEND_CEILING = SettingEntry(
    category=LLM_COST_AUDIT, key="spend_ceiling_usd", section=SECTION, label="Daily spend limit",
    changed_by=OPERATOR, readers=("orchestrator/services/daily_spend_guard.py",), default="",
    env="SPEND_CEILING_USD",
    help="Once a workspace's spend for the day reaches this (USD), new tickets, Missions that start without "
         "a person's approval and Proactive Auto wait until the next spend day; 0 is no limit.",
    seed=seed_fields(
        "number",
        "Daily spend limit (USD) for each workspace, counted over the spend day "
        "(SPEND_DAY_START_HOUR in SPEND_TIMEZONE). Empty: none set here, and "
        "SPEND_CEILING_USD applies (0 or unset is no limit). 0: no limit. Once a "
        "workspace's spend reaches it, new board tickets, Missions that would start "
        "without a person's approval, and Proactive Auto's check-ins and Starts wait "
        "until the next spend day; running work and chat are not stopped.",
        rules={"min": 0, "step": 1.00},
    ),
)

_MISSION_BUDGET_ALERT = SettingEntry(
    category=LLM_COST_AUDIT, key="mission_budget_alert_usd", section=SECTION,
    label="Warn when one Mission spends more than", changed_by=OPERATOR,
    readers=("orchestrator/services/mission_cost_summary.py",), default="2.00", advanced=True,
    help="When one Mission's model spend passes this (USD), a warning is written to the server log.",
    seed=seed_fields(
        "number",
        "Log a WARNING when a single mission's LLM spend exceeds this (USD).",
        rules={"min": 0.10, "max": 100.00, "step": 0.50},
    ),
)

_TURN_COST_CEILING = SettingEntry(
    category="model_policy", key="turn_cost_ceiling_usd", section=SECTION, label="Spend for one chat turn",
    changed_by=OPERATOR, readers=(_CONFIG,), default="1.50", advanced=True,
    help="The estimated spend (USD) one chat turn's model calls may reach before Auto must answer with what "
         "it has; 0 turns this limit off.",
    seed=seed_fields(
        "number",
        "Estimated USD spend allowed for a single chat turn's LLM "
        "calls before the tool loop is forced to synthesize an answer "
        "with what it has. 0 disables the governor. Estimates use the "
        "cost-audit price map — same numbers as the LLM_CALL log lines "
        "(PRD-223).",
        required=True,
        rules={"min": 0, "max": 25},
    ),
)

_PLAYBOOK_STEP_TURNS = SettingEntry(
    category="recipe", key="default_max_iterations", section=SECTION, label="Tool turns per Playbook step",
    changed_by=OPERATOR, readers=(_CONFIG,), default="25", advanced=True,
    help="How many tool turns one Playbook step gets, unless the step or its agent sets its own.",
    seed=seed_fields(
        "number",
        "Default tool-call turns per recipe step. Recipe steps tend to "
        "do more work than conversational replies, so this is higher "
        "than the chatbot equivalent. Per-step override: "
        "step.max_iterations; per-agent: agent.configuration.max_iterations.",
        required=True,
        rules={"min": 5, "max": 100},
    ),
)

_RUN_INPUT_MAX = SettingEntry(
    category=INPUT_MAX_CATEGORY, key=INPUT_MAX_KEY, section=SECTION, label="Longest input for one agent run",
    changed_by=OPERATOR, readers=("orchestrator/core/agent_run_input.py",), default=str(INPUT_MAX_DEFAULT),
    env=INPUT_MAX_ENV, advanced=True,
    help="The most characters one agent run started through the API may take as its input; a longer input is "
         "refused, never cut.",
    seed=seed_fields(
        "number",
        "The longest input, in characters, that POST /api/agents/{id}/execute takes for one run; a longer "
        "one is refused (422), never cut. From 1,000 to 100,000; a change applies without a restart.",
        rules={"min": INPUT_MAX_FLOOR, "max": INPUT_MAX_CEILING},
    ),
)

LIMIT_ENTRIES: tuple[SettingEntry, ...] = (
    _REQUESTS_PER_MINUTE, _SERVER_KEY_REQUESTS_PER_MINUTE, _SPEND_CEILING,
    _MISSION_BUDGET_ALERT, _TURN_COST_CEILING, _PLAYBOOK_STEP_TURNS, _RUN_INPUT_MAX,
)

__all__ = ["LIMIT_ENTRIES"]
