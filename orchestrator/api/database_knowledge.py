"""
Database Knowledge API Routes
==============================
PRD-21: API endpoints for database knowledge source management
"""

import logging
from fastapi import APIRouter, Depends, HTTPException, Body, status
from sqlalchemy.orm import Session
from typing import List, Dict, Any, Optional
from datetime import datetime

from pydantic import BaseModel

from core.database.database import get_db
from core.models.database_knowledge import (
    DatabaseKnowledgeSourceCreate,
    DatabaseQueryRequest,
    QueryTemplateExecute
)
from modules.nl2sql import DatabaseKnowledgeService, NaturalLanguageToSQLService
from modules.nl2sql.query_audit import SQL, recorded_query
from core.database.database_cache_service import get_database_cache_service
from modules.tools.services.database_tool_integration import get_database_tool_integration
from core.credentials.resolver import get_credential_resolver

import logging

# NEW imports for introspection wiring
from core.models.database_knowledge import DatabaseKnowledgeSource, DatabaseQueryAudit
from core.credentials.service import CredentialStore
from modules.nl2sql import DatabaseIntrospectionService
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.auth.dependencies import RequestContext

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/knowledge/sources/database", tags=["Database Knowledge"])

TRAINING_EXAMPLE_NOT_FOUND_DETAIL = "Training example not found"

# Initialize services
db_service = None
cache_service = None
tool_integration = None

def get_services():
    global db_service, cache_service, tool_integration
    if not db_service:
        # PRD-160 S1: single construction site shared with the in-process
        # agent path (modules.nl2sql.get_database_knowledge_service).
        from modules.nl2sql import get_database_knowledge_service

        db_service = get_database_knowledge_service()
        cache_service = get_database_cache_service()
        tool_integration = get_database_tool_integration()

    return db_service, cache_service, tool_integration


def _map_dialect_to_introspector(dialect_value: Optional[str]) -> str:
    """Map stored dialect to DatabaseIntrospectionService dialects."""
    if not dialect_value:
        return "postgres"  # default safe assumption
    dv = dialect_value.lower()
    if dv.startswith("postgres"):
        return "postgres"
    if dv.startswith("mysql"):
        return "mysql"
    raise HTTPException(status_code=400, detail=f"Unsupported dialect for introspection: {dialect_value}")


@router.get("/", response_model=List[Dict[str, Any]])
def get_item(
    ctx: RequestContext = Depends(get_request_context_hybrid), 
    db: Session = Depends(get_db),
    active_only: bool = False  # Show all sources by default
):
    """
    List all database knowledge sources for the current tenant.
    """
    try:
        query = db.query(DatabaseKnowledgeSource).filter(
            DatabaseKnowledgeSource.workspace_id == ctx.workspace_id
        )
        
        if active_only:
            query = query.filter(DatabaseKnowledgeSource.is_active == True)
        
        sources = query.order_by(DatabaseKnowledgeSource.created_at.desc()).all()
        
        return [
            {
                "id": s.id,
                "name": s.name,
                "description": s.description,
                "credential_id": s.credential_id,
                "dialect": s.dialect,
                "is_active": s.is_active,
                "status": s.status,
                "last_introspected": s.last_introspected.isoformat() if s.last_introspected else None,
                "created_at": s.created_at.isoformat() if s.created_at else None,
                "schema_tables_count": len(s.schema_metadata.get('tables', {})) if s.schema_metadata else 0,
            }
            for s in sources
        ]
    except Exception as e:
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/", response_model=Dict[str, Any], dependencies=[Depends(require_workspace_permission("knowledge:create"))])
async def create_database_source(
    source: DatabaseKnowledgeSourceCreate,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    Add a new database as a knowledge source.
    Introspects schema and creates agent tools.
    """
    import logging
    logger = logging.getLogger(__name__)
    
    logger.info(f"Creating database source: name={source.name}, credential_id={source.credential_id}, dialect={source.dialect}")
    
    service, cache, tools = get_services()
    
    try:
        # Create database source
        result = await service.add_database_source(
            name=source.name,
            credential_id=source.credential_id,
            workspace_id=ctx.workspace_id,
            description=source.description,
            dialect=source.dialect,
        )
        
        # F066: the docstring always said creation introspects; it never did.
        # The response read success with 0 tables and every query then failed
        # "No schema metadata available. Please run introspection first." — an
        # instruction nothing on screen offered (probe 2026-09-22: source 34
        # created with 0 tables; POST /34/introspect then found 8 in 888 ms).
        # A failed introspection does not throw the owner's source away: it is
        # saved, and the response says so and how to retry.
        introspection_error: Optional[str] = None
        persisted = (
            db.query(DatabaseKnowledgeSource)
            .filter(DatabaseKnowledgeSource.workspace_id == ctx.workspace_id,
                    DatabaseKnowledgeSource.id == result.id)
            .first()
        )
        if persisted is not None:
            try:
                introspect_and_persist(db, persisted)
                result = persisted
            except HTTPException as e:
                introspection_error = str(e.detail)
                db.rollback()
        else:
            introspection_error = "the new source could not be re-read to introspect it"

        # Create tools for agents
        created_tools = tools.create_database_tools(result)
        
        # PRD-126: Trigger knowledge graph update on new DB source
        try:
            from modules.knowledge.graph_service import get_graph_service
            get_graph_service().schedule_incremental_update(
                str(ctx.workspace_id),
                [{"type": "db_schema", "path": source.name, "id": result.id}],
            )
        except Exception:
            logger.debug("Graph update skipped — service not available")

        schema_tables = len(result.schema_metadata.get('tables', {}) or {}) if result.schema_metadata else 0
        message = f"Database source '{source.name}' created and introspected — {schema_tables} table(s)."
        if introspection_error:
            message = (
                f"Database source '{source.name}' was created, but reading its schema failed "
                f"({introspection_error}). Check the connection's credentials, then run "
                f"introspection again from the source's page."
            )
        return {
            "success": True,
            "source_id": result.id,
            "message": message,
            "tools_created": len(created_tools),
            "schema_tables": schema_tables,
            "introspected": introspection_error is None,
            "introspection_error": introspection_error,
        }

    except Exception as e:
        logger.error(f"Failed to create database source: {e}", exc_info=True)
        raise HTTPException(status_code=400, detail="Failed to create database source")


@router.post("/{source_id}/query", response_model=Dict[str, Any], dependencies=[Depends(require_workspace_permission("knowledge:read"))])
async def query_database(
    source_id: int,
    request: DatabaseQueryRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    Execute natural language query against database.
    Returns results with visualization hints.
    """
    service, cache, _ = get_services()

    try:
        uid = str(ctx.user.id) if ctx.user and getattr(ctx.user, "id", None) else None
        result = await service.smart_query(
            source_id=str(source_id),
            text=request.query,
            user_id=uid or "1",
            agent_id=None,
            # W3-S9: scope the source lookup to the authenticated workspace
            # so a workspace A token can't use workspace B's source_id.
            workspace_id=str(ctx.workspace_id),
        )

        # PRD-160 S4: every NL query lands one audit row (best-effort).
        await service.write_nl_audit(
            source_id=source_id,
            user_id=uid,
            agent_id=None,
            nl_query=request.query,
            result=result if isinstance(result, dict) else {},
        )

        return result

    except Exception as e:
        import logging
        logger = logging.getLogger(__name__)
        logger.error(f"API query_database failed: {e}", exc_info=True)
        raise HTTPException(status_code=400, detail="Query execution failed")


def introspect_and_persist(db: Session, source: DatabaseKnowledgeSource) -> Dict[str, Any]:
    """Introspect ``source`` and store its schema. THE one implementation —
    POST /{id}/introspect and source creation both call it (F066).

    Raises ``HTTPException(400)`` naming the step that failed (credentials, or
    the introspection itself); the caller decides whether that fails its request.
    """
    log = logging.getLogger(__name__)
    cred_store = CredentialStore(db)
    try:
        creds = cred_store.get_decrypted_credential(
            credential_id=source.credential_id,
            service_name="database_introspection"
        )
    except Exception as e:
        log.error(f"Failed to resolve credentials for source {source.id}: {e}", exc_info=True)
        raise HTTPException(status_code=400, detail="Failed to resolve database credentials")

    dialect = _map_dialect_to_introspector(source.dialect)
    try:
        from modules.nl2sql.connection import BlockedDatabaseHostError, DatabaseSSLError

        inspector = DatabaseIntrospectionService(credential=creds, dialect=dialect)
        metadata = inspector.introspect(include_samples=True, sample_limit=5)
    except (BlockedDatabaseHostError, DatabaseSSLError) as e:
        log.error(f"Introspection refused for source {source.id}: {e}", exc_info=True)
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        log.error(f"Introspection failed for source {source.id}: {e}", exc_info=True)
        raise HTTPException(status_code=400, detail="Schema introspection failed")

    source.schema_metadata = metadata
    source.last_introspected = datetime.utcnow()
    db.commit()
    return metadata


@router.post("/{source_id}/introspect", dependencies=[Depends(require_workspace_permission("knowledge:read"))])
def introspect_schema(
    source_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    Re-introspect database schema and update metadata.
    """
    # Fetch source
    source: Optional[DatabaseKnowledgeSource] = db.query(DatabaseKnowledgeSource).filter(DatabaseKnowledgeSource.workspace_id == ctx.workspace_id).filter(
        DatabaseKnowledgeSource.id == source_id
    ).first()
    if not source:
        raise HTTPException(status_code=404, detail="Database source not found")

    metadata = introspect_and_persist(db, source)

    # Return summary
    tables = metadata.get("tables", []) or []
    relationships = metadata.get("relationships", []) or []
    return {
        "success": True,
        "message": "Schema introspection completed",
        "tables": len(tables),
        "relationships": len(relationships),
        "introspection_ms": metadata.get("stats", {}).get("introspection_ms")
    }


@router.get("/{source_id}/schema")
def get_schema(
    source_id: int,
    use_cache: bool = True,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    Get database schema metadata.
    """
    _, cache, _ = get_services()
    
    # Try cache first
    if use_cache:
        try:
            cached = cache.get_cached_schema(source_id, tenant_id=str(ctx.workspace_id))
            if cached:
                return cached
        except Exception:
            # Cache service optional; ignore on failure
            pass
    
    # Load from DB
    source: Optional[DatabaseKnowledgeSource] = db.query(DatabaseKnowledgeSource).filter(DatabaseKnowledgeSource.workspace_id == ctx.workspace_id).filter(
        DatabaseKnowledgeSource.id == source_id
    ).first()
    if not source:
        raise HTTPException(status_code=404, detail="Database source not found")
    
    if not source.schema_metadata:
        raise HTTPException(status_code=404, detail="Schema metadata not available; run introspection")
    
    return source.schema_metadata


# PRD-199 S2: the canonical semantic doc is the READER's shape
# (modules/nl2sql/query/nl2sql_service.py renders it into the generation
# prompt) — instructions first-class, metrics dict-of-dicts keyed on 'sql',
# dimensions nested {category: {name: sql}}. The API accepts flat rows and
# builds that shape once, here.
class SemanticMetricRow(BaseModel):
    name: str
    sql: str
    description: Optional[str] = ""


class SemanticDimensionRow(BaseModel):
    category: str
    name: str
    sql: str


class SemanticLayerBody(BaseModel):
    instructions: str = ""
    metrics: List[SemanticMetricRow] = []
    dimensions: List[SemanticDimensionRow] = []


def _dimension_rows_to_doc(rows: List[SemanticDimensionRow]) -> Dict[str, Dict[str, str]]:
    doc: Dict[str, Dict[str, str]] = {}
    for row in rows:
        doc.setdefault(row.category, {})[row.name] = row.sql
    return doc


@router.get("/{source_id}/semantic")
async def get_semantic_layer(
    source_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """PRD-199 S2: the editor's load path. Only POST existed before, so
    every load 405'd and was swallowed to console — the admin edited a
    blank form regardless of what was stored."""
    service, _, _ = get_services()
    try:
        doc = await service.get_semantic_layer(
            str(source_id), workspace_id=str(ctx.workspace_id)
        )
        return {"success": True, **doc}
    except ValueError:
        raise HTTPException(status_code=404, detail="Database source not found")


@router.post("/{source_id}/semantic", dependencies=[Depends(require_workspace_permission("knowledge:update"))])
async def update_semantic_layer(
    source_id: int,
    body: SemanticLayerBody,
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """PRD-199 S1/S2: persist the canonical semantic doc (workspace-scoped —
    the old handler never passed the workspace, so only its own crash
    prevented a cross-tenant write)."""
    service, _, _ = get_services()
    try:
        doc = await service.update_semantic_layer(
            source_id=str(source_id),
            semantic_doc={
                "instructions": body.instructions,
                "metrics": {
                    m.name: {"sql": m.sql, "description": m.description or ""}
                    for m in body.metrics
                },
                "dimensions": _dimension_rows_to_doc(body.dimensions),
            },
            workspace_id=str(ctx.workspace_id),
        )
        return {
            "success": True,
            "instructions_saved": bool(doc["instructions"]),
            "metrics_updated": len(body.metrics),
            "dimensions_updated": len(body.dimensions),
        }
    except ValueError:
        raise HTTPException(status_code=404, detail="Database source not found")
    except Exception as e:
        logging.getLogger(__name__).error(f"Failed to update semantic layer for source {source_id}: {e}", exc_info=True)
        raise HTTPException(status_code=400, detail="Failed to update semantic layer")


@router.get("/{source_id}")
def get_database_source(
    source_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    Get database source details.
    """
    # Query database for source details
    source = db.query(DatabaseKnowledgeSource).filter(DatabaseKnowledgeSource.workspace_id == ctx.workspace_id).filter(
        DatabaseKnowledgeSource.id == source_id
    ).first()
    
    if not source:
        raise HTTPException(status_code=404, detail="Database source not found")
    
    return {
        "id": source.id,
        "name": source.name,
        "description": source.description,
        "dialect": source.dialect,
        "status": source.status,
        "is_active": source.is_active,
        "last_introspected": source.last_introspected,
        "created_at": source.created_at
    }


@router.delete("/{source_id}", dependencies=[Depends(require_workspace_permission("knowledge:delete"))])
def delete_database_source(
    source_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    Delete a database source and its associated schema/semantic data.
    """
    # Query database for source details
    source = db.query(DatabaseKnowledgeSource).filter(DatabaseKnowledgeSource.workspace_id == ctx.workspace_id).filter(
        DatabaseKnowledgeSource.id == source_id
    ).first()
    
    if not source:
        raise HTTPException(status_code=404, detail="Database source not found")
    
    source_name = source.name
    
    try:
        # Delete the source (cascade will handle related records)
        db.delete(source)
        db.commit()
        
        return {
            "success": True,
            "message": f"Database source '{source_name}' deleted successfully",
            "deleted_id": source_id
        }
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/templates/list", dependencies=[Depends(require_workspace_permission("knowledge:read"))])
def list_query_templates(
    dialect: Optional[str] = None,
    category: Optional[str] = None,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """Featured query templates: those of no source, shared by every workspace, and those of a source of the caller's workspace."""
    from core.models.database_knowledge import DatabaseQueryTemplate
    from sqlalchemy import or_, select
    own_sources = select(DatabaseKnowledgeSource.id).where(DatabaseKnowledgeSource.workspace_id == ctx.workspace_id)
    query = db.query(DatabaseQueryTemplate).filter(
        or_(DatabaseQueryTemplate.source_id.is_(None), DatabaseQueryTemplate.source_id.in_(own_sources)))
    
    if dialect:
        query = query.filter(DatabaseQueryTemplate.dialect == dialect)
    if category:
        query = query.filter(DatabaseQueryTemplate.category == category)
    
    templates = query.filter(
        DatabaseQueryTemplate.is_featured == True
    ).limit(20).all()
    
    return [
        {
            "id": t.id,
            "name": t.name,
            "description": t.description,
            "natural_language": t.natural_language,
            "category": t.category,
            "visualization_type": t.visualization_type,
            "parameters": t.parameters
        }
        for t in templates
    ]


@router.post("/templates/{template_id}/execute", dependencies=[Depends(require_workspace_permission("knowledge:read"))])
async def execute_template(
    template_id: int,
    body: Dict[str, Any] = Body(...),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """Execute a saved Query Template against its source (PRD-160 S4).

    Path matches the frontend's call (templates/{id}/execute with source_id in
    the body); the previous /{source_id}/template/execute stub returned empty
    data, so the Execute button could never succeed.
    """
    source_id = body.get("source_id")
    if not source_id:
        raise HTTPException(status_code=400, detail="source_id is required")

    service, _, _ = get_services()
    result = await service.execute_template(
        source_id=int(source_id),
        template_id=template_id,
        parameters=body.get("parameters") or {},
        workspace_id=str(ctx.workspace_id),  # workspace-scoped source lookup
        max_rows=int(body.get("max_rows", 1000)),
    )
    if not result.get("success"):
        raise HTTPException(status_code=400, detail=result.get("error", "Template execution failed"))
    return result


def _execute_validated_sql_audit(
    db: Session,
    source: DatabaseKnowledgeSource,
    sql: str,
    validated_sql: Optional[str],
    *,
    execution_time_ms: int,
    row_count: int,
    success: bool,
    error_message: Optional[str],
    validation_errors: Optional[Dict[str, Any]],
) -> None:
    """Record one audit row for a raw-SQL execution attempt and commit it."""
    db.add(DatabaseQueryAudit(
        tenant_id=1,  # legacy integer column
        source_id=source.id,
        user_id=None,
        agent_id=None,
        session_id=None,
        natural_language_query=sql or "",
        generated_sql=sql,
        validated_sql=validated_sql,
        execution_time_ms=execution_time_ms,
        row_count=row_count,
        bytes_processed=None,
        success=success,
        error_message=error_message,
        validation_errors=validation_errors,
        was_cached=False,
        cache_key=None,
        visualization_type=None,
        confidence_score=None
    ))
    db.commit()


def _execute_validated_sql_validate(
    db: Session, source: DatabaseKnowledgeSource, source_id: int, sql: str, payload: Dict[str, Any]
):
    """Validate and rewrite the SQL; audit and raise 400 on validation failure."""
    from modules.nl2sql import SQLValidator, SQLValidationError
    from modules.nl2sql.query.validator import parser_dialect
    validator = SQLValidator(
        max_limit=min(int(payload.get("max_rows", 1000)), source.max_rows_limit or 1000),
        dialect=parser_dialect(source.dialect),
    )
    try:
        validated_sql, reasons = validator.validate_and_rewrite(sql, schema_metadata=source.schema_metadata)
    except SQLValidationError as e:
        # audit failure
        _execute_validated_sql_audit(
            db, source, sql, None,
            execution_time_ms=0, row_count=0, success=False,
            error_message=str(e), validation_errors={"error": str(e)},
        )
        logging.getLogger(__name__).error(f"SQL validation failed for source {source_id}: {e}", exc_info=True)
        raise HTTPException(status_code=400, detail="SQL validation failed")
    return validated_sql, reasons


def _execute_validated_sql_credentials(
    db: Session, source: DatabaseKnowledgeSource, source_id: int, sql: str, validated_sql: str
):
    """Resolve decrypted source credentials; audit and raise 400 on failure."""
    from core.credentials.service import CredentialStore
    cred_store = CredentialStore(db)
    try:
        creds = cred_store.get_decrypted_credential(
            credential_id=source.credential_id,
            service_name="database_query"
        )
    except Exception as e:
        # audit failure
        _execute_validated_sql_audit(
            db, source, sql, validated_sql,
            execution_time_ms=0, row_count=0, success=False,
            error_message="Credential resolution failed", validation_errors=None,
        )
        logging.getLogger(__name__).error(f"Failed to resolve credentials for source {source_id}: {e}", exc_info=True)
        raise HTTPException(status_code=400, detail="Failed to resolve database credentials")
    return creds


def _execute_validated_sql_url(source: DatabaseKnowledgeSource, creds: Dict[str, Any], dialect: str):
    """Validate host and build guarded SQLAlchemy URL/connect_args, or raise 400."""
    from modules.nl2sql.connection import build_guarded_db_connection
    try:
        return build_guarded_db_connection(creds, dialect)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


def _open_sql_connection(engine, creds: Optional[Dict[str, Any]], dialect: str):
    """Open an engine connection, translating connect-time PostgreSQL SSL refusals."""
    from modules.nl2sql.connection import wrap_postgres_ssl_error

    try:
        return engine.connect()
    except Exception as err:  # noqa: BLE001
        if creds is not None:
            ssl_err = wrap_postgres_ssl_error(err, creds, dialect)
            if ssl_err is not None:
                raise ssl_err from err
        raise


def _run_sql_with_timeout(conn, source: DatabaseKnowledgeSource, dialect: str, validated_sql: str):
    """Apply per-dialect statement timeout and execute validated SQL on an open connection."""
    import time
    from sqlalchemy import text

    if dialect.startswith("postgres") and (source.query_timeout_seconds or 0) > 0:
        timeout_ms = int((source.query_timeout_seconds or 30) * 1000)
        conn.execute(text("SET LOCAL statement_timeout = :timeout_ms"), {"timeout_ms": timeout_ms})
    if dialect.startswith("mysql"):
        conn.execute(text(DatabaseKnowledgeService._statement_timeout_sql(dialect, source.query_timeout_seconds or 30)))
    start = time.time()
    result = conn.execute(text(validated_sql))
    columns = list(result.keys())
    rows = [dict(zip(columns, r)) for r in result.fetchall()]
    return columns, rows, int((time.time() - start) * 1000)


def _execute_validated_sql_run(
    db: Session,
    source: DatabaseKnowledgeSource,
    source_id: int,
    sql: str,
    validated_sql: str,
    conn_spec,
    dialect: str,
    creds: Optional[Dict[str, Any]] = None,
):
    """Run the validated SQL against the external engine; audit success or failure.

    Returns (columns, rows, duration_ms).
    """
    from sqlalchemy import create_engine
    from modules.nl2sql.connection import BlockedDatabaseHostError, DatabaseSSLError

    engine = create_engine(
        conn_spec.url,
        connect_args=conn_spec.connect_args,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=5,
    )
    duration_ms = 0
    try:
        with recorded_query(source, SQL) as query, _open_sql_connection(engine, creds, dialect) as conn:
            columns, rows, duration_ms = _run_sql_with_timeout(conn, source, dialect, validated_sql)
            query.rows = len(rows)
            _execute_validated_sql_audit(
                db, source, sql, validated_sql,
                execution_time_ms=duration_ms, row_count=len(rows), success=True,
                error_message=None, validation_errors=None,
            )
    except (BlockedDatabaseHostError, DatabaseSSLError) as e:
        _execute_validated_sql_audit(
            db, source, sql, validated_sql,
            execution_time_ms=duration_ms, row_count=0, success=False,
            error_message=str(e), validation_errors=None,
        )
        logging.getLogger(__name__).error("SQL query refused for source %s: %s", source_id, e)
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        _execute_validated_sql_audit(
            db, source, sql, validated_sql,
            execution_time_ms=duration_ms, row_count=0, success=False,
            error_message=str(e), validation_errors=None,
        )
        logging.getLogger(__name__).error(f"SQL query execution failed for source {source_id}: {e}", exc_info=True)
        raise HTTPException(status_code=400, detail="Query execution failed")
    finally:
        engine.dispose()
    return columns, rows, duration_ms


@router.post("/{source_id}/query/sql", dependencies=[Depends(require_workspace_permission("knowledge:read"))])
def execute_validated_sql(
    source_id: int,
    payload: Dict[str, Any] = Body(...),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    DEV-ONLY: Execute a validated SELECT statement against the source.
    Body: { sql: string, max_rows?: number }
    """
    sql = (payload.get("sql") or "").strip()
    if not sql:
        raise HTTPException(status_code=400, detail="Missing sql")

    # Fetch source
    source: Optional[DatabaseKnowledgeSource] = db.query(DatabaseKnowledgeSource).filter(DatabaseKnowledgeSource.workspace_id == ctx.workspace_id).filter(
        DatabaseKnowledgeSource.id == source_id
    ).first()
    if not source:
        raise HTTPException(status_code=404, detail="Database source not found")

    validated_sql, reasons = _execute_validated_sql_validate(db, source, source_id, sql, payload)
    creds = _execute_validated_sql_credentials(db, source, source_id, sql, validated_sql)
    dialect = source.dialect.lower()
    conn_spec = _execute_validated_sql_url(source, creds, dialect)
    columns, rows, duration_ms = _execute_validated_sql_run(
        db, source, source_id, sql, validated_sql, conn_spec, dialect, creds=creds
    )

    return {
        "sql": validated_sql,
        "reasons": reasons,
        "columns": columns,
        "rows": rows,
        "stats": {"duration_ms": duration_ms, "row_count": len(rows)}
    }


@router.get("/cache/stats")
async def get_cache_statistics(
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """
    The caller's workspace's cache statistics, under the key the schema cache counts them by.
    """
    _, cache, _ = get_services()

    stats = cache.get_cache_stats(str(ctx.workspace_id))

    return stats


# =============================================================================
# Audit History API
# =============================================================================

@router.get("/{source_id}/audit")
def list_audit_entries(
    source_id: int,
    limit: int = 50,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """List query audit entries for a database source."""
    # PRD-156 S3: verify the source belongs to the caller's workspace before
    # returning its audit (natural-language queries + generated SQL are
    # sensitive). Without this, any workspace could read another's audit by
    # guessing a source_id.
    source = (
        db.query(DatabaseKnowledgeSource)
        .filter(
            DatabaseKnowledgeSource.id == source_id,
            DatabaseKnowledgeSource.workspace_id == ctx.workspace_id,
        )
        .first()
    )
    if not source:
        raise HTTPException(status_code=404, detail="Database source not found")
    entries = (
        db.query(DatabaseQueryAudit)
        .filter(DatabaseQueryAudit.source_id == source_id)
        .order_by(DatabaseQueryAudit.created_at.desc())
        .limit(min(limit, 200))
        .all()
    )

    return [
        {
            "id": e.id,
            "natural_language_query": e.natural_language_query,
            "generated_sql": e.generated_sql,
            "validated_sql": e.validated_sql,
            "execution_time_ms": e.execution_time_ms,
            "row_count": e.row_count,
            "success": e.success,
            "error_message": e.error_message,
            "confidence_score": e.confidence_score,
            "created_at": e.created_at.isoformat() if e.created_at else None,
        }
        for e in entries
    ]


# =============================================================================
# PRD-61: Training Examples API (US-004, US-013)
# =============================================================================

@router.get("/{source_id}/examples")
def list_training_examples(
    source_id: int,
    verified_only: bool = False,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """List training examples for a database source."""
    from core.models.database_knowledge import NL2SQLTrainingExample

    query = db.query(NL2SQLTrainingExample).filter(
        NL2SQLTrainingExample.workspace_id == ctx.workspace_id,
        NL2SQLTrainingExample.database_source_id == source_id
    )
    if verified_only:
        query = query.filter(NL2SQLTrainingExample.is_verified == True)

    examples = query.order_by(NL2SQLTrainingExample.created_at.desc()).all()

    return [
        {
            "id": ex.id,
            "question": ex.question,
            "sql": ex.sql,
            "tables_used": ex.tables_used,
            "is_verified": ex.is_verified,
            "verification_source": ex.verification_source,
            "usage_count": ex.usage_count or 0,
            "last_used_at": ex.last_used_at.isoformat() if ex.last_used_at else None,
            "created_at": ex.created_at.isoformat() if ex.created_at else None,
            "metadata": ex.extra_metadata or {},
        }
        for ex in examples
    ]


@router.post("/{source_id}/examples", dependencies=[Depends(require_workspace_permission("knowledge:update"))])
async def add_training_example(
    source_id: int,
    body: Dict[str, Any] = Body(...),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """Add a new training example (question/SQL pair)."""
    from modules.nl2sql.training.example_store import SQLExampleStore

    store = SQLExampleStore(db_session=db)
    example_id = await store.add_example(
        question=body.get("question", ""),
        sql=body.get("sql", ""),
        database_source_id=str(source_id),
        workspace_id=str(ctx.workspace_id),
        tables_used=body.get("tables_used", []),
        is_verified=body.get("is_verified", False),
        verification_source="manual",
        created_by=str(ctx.user.id) if ctx.user and ctx.user.id else None,
        metadata=body.get("metadata", {})
    )

    return {"success": True, "example_id": example_id}


@router.put("/{source_id}/examples/{example_id}", dependencies=[Depends(require_workspace_permission("knowledge:update"))])
def update_training_example(
    source_id: int,
    example_id: int,
    body: Dict[str, Any] = Body(...),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """Update a training example."""
    from core.models.database_knowledge import NL2SQLTrainingExample

    example = db.query(NL2SQLTrainingExample).filter(
        NL2SQLTrainingExample.id == example_id,
        NL2SQLTrainingExample.workspace_id == ctx.workspace_id,
        NL2SQLTrainingExample.database_source_id == source_id
    ).first()

    if not example:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=TRAINING_EXAMPLE_NOT_FOUND_DETAIL,
        )

    if "question" in body:
        example.question = body["question"]
    if "sql" in body:
        example.sql = body["sql"]
    if "tables_used" in body:
        example.tables_used = body["tables_used"]
    if "is_verified" in body:
        example.is_verified = body["is_verified"]
    if "metadata" in body:
        example.extra_metadata = body["metadata"]

    from datetime import datetime
    example.updated_at = datetime.utcnow()
    db.commit()

    return {"success": True, "example_id": example_id}


@router.put("/{source_id}/examples/{example_id}/verify", dependencies=[Depends(require_workspace_permission("knowledge:update"))])
async def verify_training_example(
    source_id: int,
    example_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """Mark an example as verified (Golden SQL)."""
    from core.models.database_knowledge import NL2SQLTrainingExample
    from modules.nl2sql.training.example_store import SQLExampleStore

    example = db.query(NL2SQLTrainingExample).filter(
        NL2SQLTrainingExample.id == example_id,
        NL2SQLTrainingExample.workspace_id == ctx.workspace_id,
        NL2SQLTrainingExample.database_source_id == source_id
    ).first()

    if not example:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=TRAINING_EXAMPLE_NOT_FOUND_DETAIL,
        )

    store = SQLExampleStore(db_session=db)
    await store.mark_verified(example_id, str(ctx.workspace_id))

    return {"success": True, "example_id": example_id, "verified": True}


@router.delete("/{source_id}/examples/{example_id}", dependencies=[Depends(require_workspace_permission("knowledge:delete"))])
async def delete_training_example(
    source_id: int,
    example_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """Delete a training example."""
    from core.models.database_knowledge import NL2SQLTrainingExample
    from modules.nl2sql.training.example_store import SQLExampleStore

    example = db.query(NL2SQLTrainingExample).filter(
        NL2SQLTrainingExample.id == example_id,
        NL2SQLTrainingExample.workspace_id == ctx.workspace_id,
        NL2SQLTrainingExample.database_source_id == source_id
    ).first()

    if not example:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=TRAINING_EXAMPLE_NOT_FOUND_DETAIL,
        )

    store = SQLExampleStore(db_session=db)
    await store.delete_example(example_id, str(ctx.workspace_id))

    return {"success": True, "deleted_id": example_id}


@router.post("/{source_id}/examples/import", dependencies=[Depends(require_workspace_permission("knowledge:update"))])
async def import_training_examples(
    source_id: int,
    body: Dict[str, Any] = Body(...),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """Bulk import examples from JSON array."""
    from modules.nl2sql.training.example_store import SQLExampleStore

    examples = body.get("examples", [])
    if not examples:
        raise HTTPException(status_code=400, detail="No examples provided")

    store = SQLExampleStore(db_session=db)
    imported = 0

    for ex in examples:
        try:
            await store.add_example(
                question=ex.get("question", ""),
                sql=ex.get("sql", ""),
                database_source_id=str(source_id),
                workspace_id=str(ctx.workspace_id),
                tables_used=ex.get("tables_used", []),
                is_verified=ex.get("is_verified", False),
                verification_source="import",
                created_by=str(ctx.user.id) if ctx.user and ctx.user.id else None,
            )
            imported += 1
        except Exception as e:
            logger.warning(f"Failed to import example: {e}")

    return {"success": True, "imported": imported, "total": len(examples)}


@router.get("/{source_id}/examples/stats")
async def get_training_example_stats(
    source_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """Get training example statistics."""
    from modules.nl2sql.training.example_store import SQLExampleStore

    store = SQLExampleStore(db_session=db)
    stats = await store.get_stats(str(source_id), str(ctx.workspace_id))

    return stats


# =============================================================================
# PRD-61: Schema Refresh API (US-010)
# =============================================================================

@router.post("/{source_id}/schema/refresh", dependencies=[Depends(require_workspace_permission("knowledge:update"))])
def refresh_schema(
    source_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    Re-introspect schema and invalidate cache.
    PRD-61 Bug Fix: Explicit cache invalidation on schema changes.
    """
    source = db.query(DatabaseKnowledgeSource).filter(
        DatabaseKnowledgeSource.id == source_id,
        DatabaseKnowledgeSource.workspace_id == ctx.workspace_id
    ).first()

    if not source:
        raise HTTPException(status_code=404, detail="Database source not found")

    # Resolve credentials and introspect
    cred_store = CredentialStore(db)
    try:
        creds = cred_store.get_decrypted_credential(
            credential_id=source.credential_id,
            service_name="schema_refresh"
        )
    except Exception as e:
        logger.error("Failed to resolve credentials for schema refresh on source %s: %s", source_id, e)
        raise HTTPException(status_code=400, detail="Failed to resolve database credentials")

    dialect = _map_dialect_to_introspector(source.dialect)
    try:
        from modules.nl2sql.connection import BlockedDatabaseHostError, DatabaseSSLError

        inspector = DatabaseIntrospectionService(credential=creds, dialect=dialect)
        metadata = inspector.introspect(include_samples=True, sample_limit=5)
    except (BlockedDatabaseHostError, DatabaseSSLError) as e:
        logger.error("Schema introspection refused for source %s: %s", source_id, e)
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:  # noqa: BLE001 -- endpoint boundary: mask arbitrary DB driver errors behind 400
        logger.error("Schema introspection failed for source %s: %s", source_id, e)
        raise HTTPException(status_code=400, detail="Schema introspection failed") from e

    # Update source
    source.schema_metadata = metadata
    source.last_introspected = datetime.utcnow()
    db.commit()

    # Invalidate schema cache
    from modules.nl2sql.schema.provider import get_schema_provider
    try:
        provider = get_schema_provider(db)
        provider.invalidate_cache(str(source_id))
    except Exception:
        pass

    tables = metadata.get("tables", []) or []
    return {
        "success": True,
        "tables": len(tables),
        "message": "Schema refreshed and cache invalidated"
    }


# =============================================================================
# PRD-61: Benchmark API (US-018)
# =============================================================================

@router.post("/{source_id}/benchmark/run", dependencies=[Depends(require_workspace_permission("knowledge:update"))])
async def run_benchmark(
    source_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """Run NL2SQL benchmark against verified training examples."""
    from modules.nl2sql.benchmarks.runner import NL2SQLBenchmarkRunner
    from modules.nl2sql.training.example_store import SQLExampleStore
    from core.models.database_knowledge import NL2SQLBenchmarkRun, NL2SQLBenchmarkResult

    # Get source
    source = db.query(DatabaseKnowledgeSource).filter(
        DatabaseKnowledgeSource.id == source_id,
        DatabaseKnowledgeSource.workspace_id == ctx.workspace_id
    ).first()
    if not source:
        raise HTTPException(status_code=404, detail="Database source not found")

    if not source.schema_metadata:
        raise HTTPException(status_code=400, detail="No schema metadata. Run introspection first.")

    service, _, _ = get_services()

    runner = NL2SQLBenchmarkRunner(
        nl2sql_service=NaturalLanguageToSQLService(llm_provider=service.llm_provider),
        example_store=SQLExampleStore(db_session=db)
    )

    # PRD-199 S6 (§8-Q4: live source): execution accuracy against the
    # connected database — each SQL is validated (read-only, LIMIT-capped)
    # and runs under the pipeline's EXPLAIN/timeout guards. The old runner
    # mirrored exact-match into execution_match (a TODO since PRD-61);
    # equivalent-but-textually-different SQL now scores as the match it is.
    async def _execute(sql: str):
        return await service.run_validated_readonly_sql(source, sql)

    result = await runner.run_benchmark(
        database_source_id=str(source_id),
        workspace_id=str(ctx.workspace_id),
        schema_metadata=source.schema_metadata,
        dialect=source.dialect or "postgresql",
        execute_sql=_execute,
    )

    # Persist benchmark run
    run = NL2SQLBenchmarkRun(
        workspace_id=ctx.workspace_id,
        database_source_id=source_id,
        total_examples=result.total,
        exact_match_rate=result.exact_match_rate,
        execution_match_rate=result.execution_match_rate,
    )
    db.add(run)
    db.flush()

    for detail in result.details:
        db.add(NL2SQLBenchmarkResult(
            benchmark_run_id=run.id,
            question=detail.get('question'),
            expected_sql=detail.get('expected_sql'),
            generated_sql=detail.get('generated_sql'),
            exact_match=detail.get('exact_match', False),
            execution_match=detail.get('execution_match', False),
        ))

    db.commit()

    return {
        "success": True,
        "benchmark_id": run.id,
        "total": result.total,
        "exact_match_rate": round(result.exact_match_rate, 3),
        "execution_match_rate": round(result.execution_match_rate, 3),
        "details": result.details[:20],  # Limit response size
    }


@router.get("/{source_id}/benchmark/history")
def get_benchmark_history(
    source_id: int,
    limit: int = 50,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """Get historical benchmark results for accuracy trends."""
    from core.models.database_knowledge import NL2SQLBenchmarkRun

    runs = db.query(NL2SQLBenchmarkRun).filter(
        NL2SQLBenchmarkRun.workspace_id == ctx.workspace_id,
        NL2SQLBenchmarkRun.database_source_id == source_id
    ).order_by(NL2SQLBenchmarkRun.created_at.desc()).limit(min(limit, 100)).all()

    return [
        {
            "id": r.id,
            "total_examples": r.total_examples,
            "exact_match_rate": r.exact_match_rate,
            "execution_match_rate": r.execution_match_rate,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in runs
    ]
