"""PRD-311 Wave 3: tool schemas and ActionDefinitions for native conversational telemetry tools."""
from __future__ import annotations

from typing import Any, Dict, Sequence

from core.models.dashboards import TelemetryDatasource
from modules.tools.discovery.action_registry import ActionDefinition

TELEMETRY_LIST_METRICS = "telemetry_list_metrics"
TELEMETRY_QUERY = "telemetry_query"
TELEMETRY_TOOL_NAMES = frozenset({TELEMETRY_LIST_METRICS, TELEMETRY_QUERY})

_MAX_DESCRIBED_DATASOURCES = 10


def _datasource_summary(datasources: Sequence[TelemetryDatasource]) -> str:
    parts = [
        f"{ds.name} (id={ds.id}, engine={ds.engine}, scope={ds.tenant_label}, "
        f"qna={'on' if ds.allow_agent_read else 'off'})"
        for ds in list(datasources)[:_MAX_DESCRIBED_DATASOURCES]
    ]
    return "; ".join(parts)


def list_metrics_schema(datasources: Sequence[TelemetryDatasource]) -> Dict[str, Any]:
    """OpenAI function schema for ``telemetry_list_metrics`` (D7 metadata-only discovery)."""
    available = _datasource_summary(datasources)
    return {
        "type": "function",
        "function": {
            "name": TELEMETRY_LIST_METRICS,
            "description": (
                "List scoped metric names and label keys (zero raw metric values) from an authorized "
                "workspace telemetry datasource (Prometheus/AMP or Loki). Use this first to discover "
                "exact metric and label names before querying or graphing. "
                f"Authorized datasources: {available}."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "datasource_id": {
                        "type": "string",
                        "description": (
                            "UUID of the authorized telemetry datasource. Optional when only one "
                            "datasource is authorized."
                        ),
                    },
                    "search": {
                        "type": "string",
                        "description": "Optional case-insensitive substring filter on metric or label names.",
                    },
                },
                "required": [],
            },
        },
    }


def query_schema(datasources: Sequence[TelemetryDatasource]) -> Dict[str, Any]:
    """OpenAI function schema for ``telemetry_query`` (read-only tenant-enforced Q&A)."""
    readable = [ds for ds in datasources if bool(ds.allow_agent_read)]
    available = _datasource_summary(readable)
    return {
        "type": "function",
        "function": {
            "name": TELEMETRY_QUERY,
            "description": (
                "Run a read-only, tenant-isolated PromQL (Prometheus/AMP) or LogQL (Loki) query against an "
                "authorized workspace telemetry datasource to answer conversational questions (e.g. error rates, "
                "pod health, recent error logs). Results are bounded and untrusted-fenced. To render an inline "
                "graph or chart card in chat, use platform_show_dashboard_tile instead. "
                f"Readable datasources: {available}."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "datasource_id": {
                        "type": "string",
                        "description": (
                            "UUID of the authorized telemetry datasource (must have allow_agent_read enabled). "
                            "Optional when only one readable datasource is authorized."
                        ),
                    },
                    "query": {
                        "type": "string",
                        "description": "Read-only PromQL or LogQL expression (tenant matchers enforced automatically).",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["instant", "range", "logs"],
                        "description": (
                            "Query mode: 'instant' (current Prometheus values, default for Prometheus), "
                            "'range' (time series over range_seconds), or 'logs' (recent Loki log lines, default for Loki)."
                        ),
                    },
                    "range_seconds": {
                        "type": "integer",
                        "description": "Lookback window in seconds (1 to 86400; default 300).",
                    },
                    "step_seconds": {
                        "type": "integer",
                        "description": "Optional step interval in seconds for range queries.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum rows/log lines returned (1 to 25; default 25).",
                    },
                },
                "required": ["query"],
            },
        },
    }


def telemetry_action_definition(tool_name: str) -> ActionDefinition:
    """Synthetic read-only ``ActionDefinition`` scoped around executor widget & policy gates."""
    return ActionDefinition(
        name=tool_name,
        description="Read-only workspace telemetry tool (PRD-311).",
        category="observability",
        parameters={"type": "object", "properties": {}, "required": []},
        permission_level="read",
        requires_confirmation=False,
        tags=["telemetry", "observability", "read-only"],
    )


__all__ = [
    "TELEMETRY_LIST_METRICS",
    "TELEMETRY_QUERY",
    "TELEMETRY_TOOL_NAMES",
    "list_metrics_schema",
    "query_schema",
    "telemetry_action_definition",
]
