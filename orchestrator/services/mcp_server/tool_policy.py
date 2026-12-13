"""EXP-016 (IDEA-023 Wave 2) spike: org->workspace 3-state MCP tool policy and client-normalized audit events.

Provides server-side enforcement of ``allow`` / ``require_approval`` / ``deny`` rules over MCP-In
(``POST /api/v1/mcp``) using strict most-restrictive inheritance (``deny > require_approval > allow``),
omitting denied tools from ``tools/list`` and normalizing client headers for Enterprise audit exports.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence

ALLOW = "allow"
REQUIRE_APPROVAL = "require_approval"
DENY = "deny"
_PRECEDENCE = {ALLOW: 0, REQUIRE_APPROVAL: 1, DENY: 2}
VALID_STATES = frozenset(_PRECEDENCE)

_CLIENT_PATTERNS = (
    ("automatos-cli", ("automatos-cli",)),
    ("claude-code", ("claude-code", "claudecode")),
    ("cursor", ("cursor", "grok-build")),
    ("codex", ("codex",)),
    ("hermes", ("hermes",)),
    ("openclaw", ("openclaw",)),
)


def _matches_bare_cli_prefix(probe: str) -> bool:
    return any(token.startswith("cli/") for token in probe.split())


@dataclass(frozen=True)
class PolicyDecision:
    tool_name: str
    state: str
    source: str


def _validate_state(raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    norm = str(raw).strip().lower()
    if norm not in VALID_STATES:
        raise ValueError(f"Invalid MCP tool policy state {raw!r}; expected one of {sorted(VALID_STATES)}.")
    return norm


def evaluate_tool_policy(
    tool_name: str,
    *,
    org_policy: Optional[Mapping[str, str]] = None,
    workspace_policy: Optional[Mapping[str, str]] = None,
    default_state: str = ALLOW,
) -> PolicyDecision:
    """Resolve effective 3-state policy with strict most-restrictive org -> workspace inheritance."""
    base = _validate_state(default_state) or ALLOW
    org_state = _validate_state((org_policy or {}).get(tool_name))
    ws_state = _validate_state((workspace_policy or {}).get(tool_name))

    candidates = [("default", base)]
    if org_state is not None:
        candidates.append(("org", org_state))
    if ws_state is not None:
        candidates.append(("workspace", ws_state))

    winner_source, winner_state = max(candidates, key=lambda item: _PRECEDENCE[item[1]])
    return PolicyDecision(tool_name=tool_name, state=winner_state, source=winner_source)


def filter_offered_tools(
    tools: Sequence[Mapping[str, Any]],
    *,
    org_policy: Optional[Mapping[str, str]] = None,
    workspace_policy: Optional[Mapping[str, str]] = None,
) -> List[Dict[str, Any]]:
    """Omit ``deny`` tools from ``tools/list``; mark ``require_approval`` tools with server metadata."""
    visible: List[Dict[str, Any]] = []
    for tool in tools:
        name = str(tool.get("name") or "")
        decision = evaluate_tool_policy(name, org_policy=org_policy, workspace_policy=workspace_policy)
        if decision.state == DENY:
            continue
        item = dict(tool)
        if decision.state == REQUIRE_APPROVAL:
            annotations = dict(item.get("annotations") or {})
            annotations["serverApprovalRequired"] = True
            item["annotations"] = annotations
        visible.append(item)
    return visible


def normalize_mcp_client(client_header: Optional[str], user_agent: Optional[str] = None) -> str:
    """Normalize ``X-Automatos-Client`` / ``User-Agent`` into a bounded audit client taxonomy."""
    probe = f"{client_header or ''} {user_agent or ''}".lower()
    for canonical, markers in _CLIENT_PATTERNS:
        if any(marker in probe for marker in markers):
            return canonical
    if _matches_bare_cli_prefix(probe):
        return "automatos-cli"
    return "unknown"


def build_mcp_audit_event(
    *,
    workspace_id: str,
    principal: str,
    tool_name: str,
    decision: PolicyDecision,
    client_header: Optional[str] = None,
    user_agent: Optional[str] = None,
    argument_bytes: int = 0,
    outcome: str = "allowed",
) -> Dict[str, Any]:
    """Build a secret-free structured MCP audit event suitable for SIEM/S3 export."""
    return {
        "event_type": "mcp.tool_call",
        "workspace_id": str(workspace_id),
        "principal": str(principal),
        "client_type": normalize_mcp_client(client_header, user_agent),
        "tool_name": tool_name,
        "policy_state": decision.state,
        "policy_source": decision.source,
        "argument_bytes": max(0, int(argument_bytes)),
        "outcome": outcome,
    }
