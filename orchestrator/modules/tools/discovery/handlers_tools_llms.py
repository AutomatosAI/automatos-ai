"""Tools, LLMs, and datasources discovery handlers for PlatformActionExecutor."""

import logging
from typing import Any, Dict, List
from uuid import UUID

from sqlalchemy import func
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)


async def list_tools(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """List all available tools -- platform actions + Composio integrations."""
    from core.composio.workspace_apps import active_app_names
    from core.models.composio_cache import ComposioAppCache

    category = params.get("category", "all")
    search = (params.get("search") or "").lower()
    connected_only = params.get("connected_only", False)

    results = []

    # 1. Platform actions (from ActionRegistry)
    if category in ("all", "platform"):
        from modules.tools.discovery import get_action_registry
        registry = get_action_registry()
        from modules.tools.discovery.action_registry import action_is_available

        # F122: list only what this caller may run. The executor injects both
        # flags from its own gates; nothing injected means neither (fail-closed,
        # the catalog's include_super_admin=False default).
        include_super_admin = params.get("_caller_is_super_admin") is True
        include_admin = params.get("_caller_is_admin") is True
        for action in registry.get_all():
            if not action_is_available(action):
                continue  # F121: never list what cannot run here (F078)
            if action.super_admin_only and not include_super_admin:
                continue
            if action.admin_only and not include_admin:
                continue
            if search and search not in action.name.lower() and search not in (action.description or "").lower():
                continue
            results.append({
                "name": action.name,
                "type": "platform",
                "category": action.category,
                "description": (action.description or "")[:200],
                "permission": action.permission_level,
            })

    # 2. The app catalogue. An app is ``connected`` when the workspace has an active connection
    # for it, as platform_list_connected_apps reads it (PRD-286). Before, this read the agents'
    # assignments: an app an agent merely had assigned was "connected", and an app connected for
    # the workspace that no agent had was not.
    if category in ("all", "composio"):
        apps = db.query(ComposioAppCache).all()
        connected = active_app_names(db, workspace_id)

        for app in apps:
            is_connected = (app.app_name or "").upper() in connected
            if connected_only and not is_connected:
                continue
            if search and search not in app.app_name.lower() and search not in (app.display_name or "").lower():
                continue
            results.append({
                "name": app.app_name,
                "type": "composio",
                "display_name": app.display_name,
                "description": (app.description or "")[:200],
                "action_count": app.action_count,
                "connected": is_connected,
                "categories": app.categories or [],
            })

    return {"success": True, "tools": results, "count": len(results)}


async def list_llms(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """The models this workspace can use, from the model popup's read (PRD-287 US-501, ``llm_listing``)."""
    from modules.tools.discovery.llm_listing import list_llms as listed

    return await run_in_threadpool(listed, db, workspace_id, params)   # database reads: off the event loop


def _list_datasources_sync(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Synchronous DB reads for ``list_datasources`` (run off the event loop via ``run_in_threadpool``)."""
    from modules.tools.discovery.document_counts_key_view import names_databases
    from modules.tools.discovery.telemetry_datasource_listing import telemetry_datasources_for_turn

    ds_type = params.get("type", "all")
    result: Dict[str, Any] = {"success": True}

    if ds_type in ("all", "documents"):
        result["documents"] = _document_sources(db, workspace_id)
    if ds_type in ("all", "databases") and names_databases():
        result["databases"] = _database_sources(db, workspace_id)
    if ds_type in ("all", "telemetry"):
        telemetry = telemetry_datasources_for_turn(db, workspace_id, params)
        if telemetry is not None:
            result["telemetry_datasources"] = telemetry
    return result


async def list_datasources(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """List all data sources -- documents (RAG), databases (NL2SQL), and live telemetry datasources.
    On a server key's turn the documents are counted as a key reads them, no database is named
    (``document_counts_key_view``), and telemetry datasources require ``dashboards:read`` with
    ``tenant_values`` omitted (``telemetry_datasource_listing``)."""
    return await run_in_threadpool(_list_datasources_sync, db, workspace_id, params)


def _document_sources(db: Session, workspace_id: UUID) -> Dict[str, Any]:
    """The workspace's processed documents: files, chunks and bytes, by file type."""
    from core.models import Document
    from modules.tools.discovery.document_counts_key_view import counted_for_the_turn

    processed = (Document.workspace_id == workspace_id, Document.status == "completed")
    docs = (
        counted_for_the_turn(
            db.query(
                Document.file_type,
                func.count(Document.id).label("count"),
                func.sum(Document.file_size).label("total_size"),
            ).filter(*processed)
        )
        .group_by(Document.file_type)
        .all()
    )

    total_chunks = counted_for_the_turn(db.query(func.sum(Document.chunk_count)).filter(*processed)).scalar() or 0

    return {
        "total_files": sum(r.count for r in docs),
        "total_chunks": total_chunks,
        "by_type": [
            {
                "type": r.file_type,
                "count": r.count,
                "size_bytes": r.total_size or 0,
            }
            for r in docs
        ],
    }


def _database_sources(db: Session, workspace_id: UUID) -> List[Dict[str, Any]]:
    """The workspace's active NL2SQL database connections."""
    from core.models.database_knowledge import DatabaseKnowledgeSource

    sources = (
        db.query(DatabaseKnowledgeSource)
        .filter(
            DatabaseKnowledgeSource.workspace_id == workspace_id,
            DatabaseKnowledgeSource.is_active == True,
        )
        .all()
    )

    return [
        {
            "id": str(s.id),
            "name": s.name,
            "dialect": s.dialect,
            "description": (s.description or "")[:200],
            "tables_indexed": (
                len(s.schema_metadata.get("tables", []))
                if s.schema_metadata else 0
            ),
            "last_introspected": (
                s.last_introspected.isoformat()
                if s.last_introspected else None
            ),
        }
        for s in sources
    ]
