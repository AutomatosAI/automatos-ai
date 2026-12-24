"""PRD-309 Wave 1: Server-side ``used_by`` aggregation and safe force-detach for Credentials."""
from __future__ import annotations

import logging
from contextlib import nullcontext
from typing import Any, List, Optional

from sqlalchemy import inspect as sa_inspect, text
from sqlalchemy.orm import Session

from core.models.credentials import CredentialUse
from core.workspaces.audit_capture import changes_to
from core.workspaces.audit_watched import WATCHED

logger = logging.getLogger(__name__)


def _table_has_column(db: Session, table_name: str, column_name: str) -> bool:
    try:
        conn = db.connection() if hasattr(db, "connection") else db.get_bind()
        insp = sa_inspect(conn)
        return insp.has_table(table_name) and any(
            c["name"] == column_name for c in insp.get_columns(table_name)
        )
    except Exception:  # noqa: BLE001
        return False


def _telemetry_usages(db: Session, cid: int, ws_str: Optional[str]) -> List[CredentialUse]:
    if not _table_has_column(db, "telemetry_datasources", "credential_id"):
        return []
    if ws_str:
        rows = db.execute(
            text(
                "SELECT id, name, engine FROM telemetry_datasources "
                "WHERE credential_id = :cid AND CAST(workspace_id AS TEXT) = :ws"
            ),
            {"cid": cid, "ws": ws_str},
        ).fetchall()
    else:
        rows = db.execute(
            text("SELECT id, name, engine FROM telemetry_datasources WHERE credential_id = :cid"),
            {"cid": cid},
        ).fetchall()
    return [
        CredentialUse(kind="telemetry_datasource", id=str(r[0]), name=f"{r[1]} ({r[2]})", href="/tools#telemetry-datasources")
        for r in rows
    ]


def _tool_config_usages(db: Session, cid: int, ws_str: Optional[str]) -> List[CredentialUse]:
    if not _table_has_column(db, "workspace_tool_config", "credential_id"):
        return []
    if ws_str and _table_has_column(db, "workspace_tool_config", "workspace_id"):
        rows = db.execute(
            text(
                "SELECT id, tool_id, adapter_tool_name, configuration FROM workspace_tool_config "
                "WHERE credential_id = :cid AND CAST(workspace_id AS TEXT) = :ws"
            ),
            {"cid": cid, "ws": ws_str},
        ).fetchall()
    else:
        rows = db.execute(
            text(
                "SELECT id, tool_id, adapter_tool_name, configuration FROM workspace_tool_config "
                "WHERE credential_id = :cid"
            ),
            {"cid": cid},
        ).fetchall()
    out: List[CredentialUse] = []
    for r in rows:
        cfg = r[3] if isinstance(r[3], dict) else {}
        tool_id = str(r[1] or "")
        display = str(r[2] or tool_id or f"tool-{r[0]}")
        kind = "mcp_connector" if cfg.get("mcp_url") or tool_id.startswith("mcp:") else "partner_connector"
        out.append(CredentialUse(kind=kind, id=str(r[0]), name=display, href="/tools"))
    return out


def _db_knowledge_usages(db: Session, cid: int, ws_str: Optional[str]) -> List[CredentialUse]:
    if not _table_has_column(db, "database_knowledge_sources", "credential_id"):
        return []
    if ws_str and _table_has_column(db, "database_knowledge_sources", "workspace_id"):
        rows = db.execute(
            text(
                "SELECT id, name FROM database_knowledge_sources "
                "WHERE credential_id = :cid AND CAST(workspace_id AS TEXT) = :ws"
            ),
            {"cid": cid, "ws": ws_str},
        ).fetchall()
    else:
        rows = db.execute(
            text("SELECT id, name FROM database_knowledge_sources WHERE credential_id = :cid"),
            {"cid": cid},
        ).fetchall()
    return [CredentialUse(kind="database_knowledge", id=str(r[0]), name=str(r[1]), href="/documents/database") for r in rows]


def _sandbox_and_agent_usages(db: Session, cid: int, ws_str: Optional[str]) -> List[CredentialUse]:
    out: List[CredentialUse] = []
    if _table_has_column(db, "sandbox_git_grants", "credential_id"):
        sql = (
            "SELECT id, repo FROM sandbox_git_grants WHERE credential_id = :cid AND CAST(workspace_id AS TEXT) = :ws"
            if ws_str and _table_has_column(db, "sandbox_git_grants", "workspace_id")
            else "SELECT id, repo FROM sandbox_git_grants WHERE credential_id = :cid"
        )
        params = {"cid": cid, "ws": ws_str} if ":ws" in sql else {"cid": cid}
        for r in db.execute(text(sql), params).fetchall():
            out.append(CredentialUse(kind="sandbox_git_grant", id=str(r[0]), name=str(r[1] or f"grant-{r[0]}"), href="/tools"))

    if _table_has_column(db, "sandbox_sessions", "credential_id"):
        sql = (
            "SELECT id, driver, task_id FROM sandbox_sessions "
            "WHERE credential_id = :cid AND status = 'active' AND CAST(workspace_id AS TEXT) = :ws"
            if ws_str and _table_has_column(db, "sandbox_sessions", "workspace_id")
            else "SELECT id, driver, task_id FROM sandbox_sessions WHERE credential_id = :cid AND status = 'active'"
        )
        params = {"cid": cid, "ws": ws_str} if ":ws" in sql else {"cid": cid}
        for r in db.execute(text(sql), params).fetchall():
            out.append(CredentialUse(kind="sandbox_session", id=str(r[0]), name=f"Sandbox {r[1]} ({r[2]})", href="/tools"))

    if _table_has_column(db, "agent_tool_assignments", "credential_id"):
        for r in db.execute(text("SELECT id FROM agent_tool_assignments WHERE credential_id = :cid"), {"cid": cid}).fetchall():
            out.append(CredentialUse(kind="agent_tool_assignment", id=str(r[0]), name=f"Agent tool assignment #{r[0]}", href="/agents"))
    return out


_SSH_TYPES = frozenset({"ssh_credentials", "sshPassword", "sftp"})
_MODEL_TYPES = frozenset({"openai_api", "anthropic_api", "huggingface_api", "aws_bedrock_api", "xai_api"})
_TYPE_USE_LABELS = {
    "github_app": ("Workspace Git and code maps (GitHub App)", "/tools"),
    "shopifyAccessTokenApi": ("Shopify connection", "/tools"),
    "shopifyOAuth2Api": ("Shopify connection", "/tools"),
    "linkedInCommunityManagementOAuth2Api": ("LinkedIn image uploads", "/tools"),
}
_ADVISORY_USAGE_KINDS = frozenset({"ssh_tool", "type_use"})


def is_blocking_usage(use: CredentialUse) -> bool:
    """True when deleting the credential requires detaching/cascading an FK-backed resource."""
    return getattr(use, "kind", None) not in _ADVISORY_USAGE_KINDS


def _type_based_usages(db: Session, cid: int, ws_str: Optional[str]) -> List[CredentialUse]:
    """PRD-318 US-104.4: list uses resolved by credential type (GitHub App, Shopify, LinkedIn, SSH, model keys)."""
    if not _table_has_column(db, "credentials", "credential_type_id"):
        return []
    row = db.execute(
        text(
            "SELECT ct.name, c.is_active, CAST(c.workspace_id AS TEXT) "
            "FROM credentials c JOIN credential_types ct ON c.credential_type_id = ct.id "
            "WHERE c.id = :cid"
        ),
        {"cid": cid},
    ).first()
    if not row:
        return []
    type_name, is_active, cred_ws = str(row[0] or ""), bool(row[1]), (str(row[2]) if row[2] else ws_str)
    if not is_active:
        return []
    if type_name in _SSH_TYPES:
        return [CredentialUse(kind="ssh_tool", id=type_name, name="Agents may use this", href=None)]
    if type_name in _TYPE_USE_LABELS:
        label, href = _TYPE_USE_LABELS[type_name]
        return [CredentialUse(kind="type_use", id=type_name, name=label, href=href)]
    if type_name in _MODEL_TYPES:
        from core.llm.install_credentials import install_workspace_id

        install_ws = install_workspace_id()
        if cred_ws is None or (install_ws is not None and cred_ws == str(install_ws)):
            return [CredentialUse(kind="type_use", id=type_name, name="Model calls (install workspace)", href="/settings/models")]
    return []


def list_credential_usages(
    db: Session,
    credential_id: int,
    workspace_id: Optional[Any],
) -> List[CredentialUse]:
    """Return all workspace resources currently referencing ``credential_id``."""
    ws_str = str(workspace_id) if workspace_id is not None else None
    return [
        *_telemetry_usages(db, credential_id, ws_str),
        *_tool_config_usages(db, credential_id, ws_str),
        *_db_knowledge_usages(db, credential_id, ws_str),
        *_sandbox_and_agent_usages(db, credential_id, ws_str),
        *_type_based_usages(db, credential_id, ws_str),
    ]


def _detach_telemetry_datasources(db: Session, cid: int, ws_str: Optional[str]) -> None:
    if not _table_has_column(db, "telemetry_datasources", "credential_id"):
        return
    if ws_str:
        rows = db.execute(
            text(
                "SELECT id, workspace_id FROM telemetry_datasources "
                "WHERE credential_id = :cid AND CAST(workspace_id AS TEXT) = :ws"
            ),
            {"cid": cid, "ws": ws_str},
        ).fetchall()
    else:
        rows = db.execute(
            text("SELECT id, workspace_id FROM telemetry_datasources WHERE credential_id = :cid"),
            {"cid": cid},
        ).fetchall()
    if rows and _table_has_column(db, "dashboard_feed_values", "status"):
        # PRD-318 US-104.7: blank ONLY tiles backed by the detached datasource(s), never other datasources.
        from services.dashboards.feed_rows import utc_now
        from services.dashboards.feeds.problem import STATUS_NOT_CONNECTED
        from services.dashboards.telemetry.datasources import _purge_dependent_cache

        now = utc_now()
        for ds_id, ds_ws in rows:
            _purge_dependent_cache(
                db,
                ds_ws,
                str(ds_id),
                now,
                status_to=STATUS_NOT_CONNECTED,
                error_msg="The credential used by this telemetry datasource was deleted.",
                clear_next_run=True,
            )
    with changes_to(db, "telemetry_datasources", credential_id=cid):
        if ws_str:
            db.execute(
                text(
                    "UPDATE telemetry_datasources SET credential_id = NULL "
                    "WHERE credential_id = :cid AND CAST(workspace_id AS TEXT) = :ws"
                ),
                {"cid": cid, "ws": ws_str},
            )
        else:
            db.execute(
                text("UPDATE telemetry_datasources SET credential_id = NULL WHERE credential_id = :cid"),
                {"cid": cid},
            )


def _delete_db_knowledge_sources_cascade(db: Session, cid: int, ws_str: Optional[str]) -> None:
    """Delete ``database_knowledge_sources`` rows and their NO ACTION FK children in safe order."""
    if not _table_has_column(db, "database_knowledge_sources", "credential_id"):
        return
    if ws_str and _table_has_column(db, "database_knowledge_sources", "workspace_id"):
        src_rows = db.execute(
            text(
                "SELECT id FROM database_knowledge_sources "
                "WHERE credential_id = :cid AND CAST(workspace_id AS TEXT) = :ws"
            ),
            {"cid": cid, "ws": ws_str},
        ).fetchall()
    else:
        src_rows = db.execute(
            text("SELECT id FROM database_knowledge_sources WHERE credential_id = :cid"),
            {"cid": cid},
        ).fetchall()
    if not src_rows:
        return
    for (source_id,) in src_rows:
        if _table_has_column(db, "nl2sql_benchmark_results", "benchmark_run_id") and _table_has_column(
            db, "nl2sql_benchmark_runs", "database_source_id"
        ):
            db.execute(
                text(
                    "DELETE FROM nl2sql_benchmark_results WHERE benchmark_run_id IN "
                    "(SELECT id FROM nl2sql_benchmark_runs WHERE database_source_id = :sid)"
                ),
                {"sid": source_id},
            )
        for child_table, fk_col, sql in (
            ("nl2sql_benchmark_runs", "database_source_id", "DELETE FROM nl2sql_benchmark_runs WHERE database_source_id = :sid"),
            ("nl2sql_training_examples", "database_source_id", "DELETE FROM nl2sql_training_examples WHERE database_source_id = :sid"),
            ("database_query_audit", "source_id", "DELETE FROM database_query_audit WHERE source_id = :sid"),
            ("database_query_templates", "source_id", "DELETE FROM database_query_templates WHERE source_id = :sid"),
            ("semantic_dimensions", "source_id", "DELETE FROM semantic_dimensions WHERE source_id = :sid"),
            ("semantic_metrics", "source_id", "DELETE FROM semantic_metrics WHERE source_id = :sid"),
        ):
            if _table_has_column(db, child_table, fk_col):
                db.execute(text(sql), {"sid": source_id})
        with changes_to(db, "database_knowledge_sources", id=source_id):
            db.execute(text("DELETE FROM database_knowledge_sources WHERE id = :sid"), {"sid": source_id})


def _execute_scoped(
    db: Session,
    table: str,
    scoped_sql: str,
    unscoped_sql: str,
    cid: int,
    ws_str: Optional[str],
) -> None:
    if not _table_has_column(db, table, "credential_id"):
        return
    scoped = bool(ws_str) and _table_has_column(db, table, "workspace_id")
    recorded = changes_to(db, table, credential_id=cid) if table in WATCHED else nullcontext()
    with recorded:
        if scoped:
            db.execute(text(scoped_sql), {"cid": cid, "ws": ws_str})
        else:
            db.execute(text(unscoped_sql), {"cid": cid})


def force_detach_credential_usages(
    db: Session,
    credential_id: int,
    workspace_id: Optional[Any],
) -> None:
    """Detach or remove dependent references prior to ``DELETE /api/credentials/{id}?force=true``."""
    ws_str = str(workspace_id) if workspace_id is not None else None
    _detach_telemetry_datasources(db, credential_id, ws_str)
    _execute_scoped(
        db,
        "workspace_tool_config",
        "UPDATE workspace_tool_config SET credential_id = NULL WHERE credential_id = :cid AND CAST(workspace_id AS TEXT) = :ws",
        "UPDATE workspace_tool_config SET credential_id = NULL WHERE credential_id = :cid",
        credential_id,
        ws_str,
    )
    _execute_scoped(
        db,
        "sandbox_sessions",
        "UPDATE sandbox_sessions SET credential_id = NULL WHERE credential_id = :cid AND CAST(workspace_id AS TEXT) = :ws",
        "UPDATE sandbox_sessions SET credential_id = NULL WHERE credential_id = :cid",
        credential_id,
        ws_str,
    )
    _execute_scoped(
        db,
        "sandbox_git_grants",
        "DELETE FROM sandbox_git_grants WHERE credential_id = :cid AND CAST(workspace_id AS TEXT) = :ws",
        "DELETE FROM sandbox_git_grants WHERE credential_id = :cid",
        credential_id,
        ws_str,
    )
    if _table_has_column(db, "agent_tool_assignments", "credential_id"):
        db.execute(
            text("UPDATE agent_tool_assignments SET credential_id = NULL WHERE credential_id = :cid"),
            {"cid": credential_id},
        )
    _delete_db_knowledge_sources_cascade(db, credential_id, ws_str)
