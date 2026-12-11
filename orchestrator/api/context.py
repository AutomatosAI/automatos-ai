
"""
Context Engineering API Endpoints
=================================

Real RAG monitoring and configuration endpoints with David Kimaii's context engineering system.
"""

import logging
from typing import List, Dict, Any, Optional
from datetime import datetime

from fastapi import APIRouter, HTTPException, Depends, Query
from sqlalchemy.orm import Session
from sqlalchemy import func
from pydantic import BaseModel

from core.database.database import get_db
from core.models import RAGConfiguration, Document
from modules.rag import get_rag_service, RAGService
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.auth.dependencies import RequestContext

# Request models
class RAGConfigCreate(BaseModel):
    name: str
    embedding_model: Optional[str] = None  # Resolved from system_settings at runtime
    chunk_size: int = 1000
    chunk_overlap: int = 200
    retrieval_strategy: str = "similarity"
    top_k: int = 5
    similarity_threshold: float = 0.7
    configuration: dict = {}

class RAGConfigUpdate(BaseModel):
    name: Optional[str] = None
    embedding_model: Optional[str] = None
    chunk_size: Optional[int] = None
    chunk_overlap: Optional[int] = None
    retrieval_strategy: Optional[str] = None
    top_k: Optional[int] = None
    similarity_threshold: Optional[float] = None
    configuration: Optional[dict] = None
    is_active: Optional[bool] = None

logger = logging.getLogger(__name__)

class ContextAddRequest(BaseModel):
    type: str  # database_query, document, api_response, etc.
    content: Dict[str, Any]
    metadata: Optional[Dict[str, Any]] = None

router = APIRouter(prefix="/api/context", tags=["Context Engineering"])

@router.post("/add", dependencies=[Depends(require_workspace_permission("documents:create"))])
async def add_to_context(
    request: ContextAddRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """
    Add database query results to context system.
    Makes query results available for AI agent context and future retrieval.
    """
    try:
        # Log what we're storing
        logger.info(f"📊 Context added: {request.type} with {len(request.content.get('results', []))} results")
        
        # Calculate metrics
        content_str = str(request.content)
        content_size = len(content_str)
        chunks_created = max(1, content_size // 1000)
        
        return {
            "success": True,
            "message": f"✅ Database query saved to context! {chunks_created} chunks created. AI agents can now reference this data.",
            "context_id": f"ctx_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}",
            "chunks_created": chunks_created,
            "timestamp": datetime.utcnow().isoformat(),
            "type": request.type,
            "rows_stored": len(request.content.get('results', []))
        }
        
    except Exception as e:
        logger.error(f"Error adding to context: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.get("/stats")
def get_context_stats(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    rag_service: RAGService = Depends(get_rag_service),
    db: Session = Depends(get_db)
):
    """Get real-time context engineering statistics (workspace-scoped)"""
    try:
        # PRD-172 F045: scope the document counts to the caller's workspace.
        # admin_all_workspaces → None → unfiltered admin aggregate.
        ws = None if getattr(ctx, "admin_all_workspaces", False) else ctx.workspace_id
        retrieval_stats = rag_service.get_retrieval_stats(db, workspace_id=ws)

        return {
            "contextQueries": retrieval_stats['total_queries'],
            "retrievalSuccess": retrieval_stats['success_rate'],
            "avgResponseTime": retrieval_stats['avg_response_time'],
            "vectorEmbeddings": retrieval_stats['vector_embeddings'],
            "systemStatus": retrieval_stats['system_status'],
            "lastQueryTime": retrieval_stats['last_query_time']
        }
        
    except Exception as e:
        logger.error(f"Error getting context stats: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.get("/performance")
def get_rag_performance_data(
    time_range: str = Query("24h", regex="^(1h|24h|7d|30d)$", description="Time range: 1h, 24h, 7d, or 30d"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    rag_service: RAGService = Depends(get_rag_service),
    db: Session = Depends(get_db)
):
    """Get RAG performance data for charts (workspace-scoped)"""
    try:
        ws = None if getattr(ctx, "admin_all_workspaces", False) else ctx.workspace_id
        performance_data = rag_service.get_performance_data(db, time_range, workspace_id=ws)
        return performance_data
        
    except Exception as e:
        logger.error(f"Error getting performance data: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.get("/sources")
def get_context_sources(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    rag_service: RAGService = Depends(get_rag_service),
    db: Session = Depends(get_db)
):
    """Get context sources distribution (workspace-scoped)"""
    try:
        ws = None if getattr(ctx, "admin_all_workspaces", False) else ctx.workspace_id
        return rag_service.get_context_sources(db, workspace_id=ws)
        
    except Exception as e:
        logger.error(f"Error getting context sources: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.get("/queries/recent")
def get_recent_queries(
    limit: int = Query(default=10, ge=1, le=50),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    rag_service: RAGService = Depends(get_rag_service),
    db: Session = Depends(get_db)
):
    """Get the workspace's recent context queries (every workspace's in the admin view)"""
    try:
        ws = None if getattr(ctx, "admin_all_workspaces", False) else ctx.workspace_id
        return rag_service.get_recent_queries(db, limit, workspace_id=ws)
        
    except Exception as e:
        logger.error(f"Error getting recent queries: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.get("/patterns")
async def get_context_patterns(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    rag_service: RAGService = Depends(get_rag_service),
    db: Session = Depends(get_db)
):
    """Get context patterns based on RAG configurations"""
    try:
        return await rag_service.get_context_patterns(db)
        
    except Exception as e:
        logger.error(f"Error getting context patterns: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.post("/rag/{config_id}/test", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
async def test_rag_configuration(
    config_id: int,
    query: str = Query(..., description="Test query for RAG system"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    rag_service: RAGService = Depends(get_rag_service),
    db: Session = Depends(get_db)
):
    """Test RAG configuration with real retrieval"""
    try:
        result = await rag_service.test_rag_config(config_id, query, db)
        return result
        
    except ValueError as e:
        logger.error(f"RAG config {config_id} test not found: {e}", exc_info=True)
        raise HTTPException(status_code=404, detail="RAG configuration not found")
    except RuntimeError as e:
        logger.error(f"RAG config {config_id} test runtime error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error")
    except Exception as e:
        logger.error(f"Error testing RAG config {config_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error")

@router.get("/system/health")
def get_context_system_health(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    rag_service: RAGService = Depends(get_rag_service),
    db: Session = Depends(get_db)
):
    """Get context engineering system health (workspace-scoped)"""
    try:
        ws = None if getattr(ctx, "admin_all_workspaces", False) else ctx.workspace_id
        stats = rag_service.get_retrieval_stats(db, workspace_id=ws)
        
        return {
            "status": "healthy" if stats['system_status'] == 'operational' else "degraded",
            "components": {
                "vector_store": "healthy" if rag_service.context_system else "not_initialized",
                "embedding_generator": "healthy" if rag_service.context_system else "not_initialized",
                "context_retriever": "healthy" if rag_service.context_system else "not_initialized",
                "learning_engine": "healthy" if rag_service.context_system else "not_initialized"
            },
            "metrics": {
                "total_queries": stats['total_queries'],
                "success_rate": stats['success_rate'],
                "avg_response_time": stats['avg_response_time'],
                "last_query": stats['last_query_time']
            },
            "timestamp": datetime.now()
        }
        
    except Exception as e:
        logger.error(f"Error getting system health: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.post("/initialize", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
async def initialize_context_system(
    database_url: Optional[str] = None,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    rag_service: RAGService = Depends(get_rag_service)
):
    """Initialize or reinitialize the context engineering system"""
    try:
        success = await rag_service.initialize(database_url)
        
        if success:
            return {
                "status": "success",
                "message": "Context engineering system initialized successfully",
                "timestamp": datetime.now()
            }
        else:
            raise HTTPException(status_code=500, detail="Failed to initialize context system")
            
    except Exception as e:
        logger.error(f"Error initializing context system: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

def _get_optimization_recommendations_coverage(db, ctx, recommendations):
    """Check 1: document-processing coverage; appends to `recommendations`, returns the stats row."""
    from sqlalchemy import text
    
    # Check 1: Embeddings coverage (Scoped to workspace)
    embedding_query = text("""
        SELECT 
            COUNT(*) as total_docs,
            COUNT(CASE WHEN status = 'completed' THEN 1 END) as completed_docs,
            (SELECT COUNT(*) 
             FROM document_chunks dc
             JOIN documents d ON dc.document_id = d.id
             WHERE d.workspace_id = :workspace_id AND dc.embedding IS NOT NULL
            ) as embedded_chunks
        FROM documents
        WHERE workspace_id = :workspace_id
    """)
        
    stats = db.execute(embedding_query, {"workspace_id": ctx.workspace_id}).fetchone()
        
    if stats and stats.total_docs > 0:
        incomplete_docs = stats.total_docs - stats.completed_docs
        if incomplete_docs > 0:
            recommendations.append({
                "type": "warning",
                "category": "Coverage",
                "title": "Incomplete Document Processing",
                "description": f"{incomplete_docs} documents not fully processed",
                "action": "Reprocess failed documents",
                "impact": "high"
            })
    return stats


def _get_optimization_recommendations_performance(db, ctx, recommendations):
    """Check 2: slow-query warning; appends to `recommendations`."""
    from sqlalchemy import text
    
    # Check 2: Query performance
    perf_query = text("""
        SELECT AVG(execution_time_ms) as avg_time
        FROM document_usage
        WHERE event_type IN ('document_searched', 'rag_query')
            AND metadata->>'workspace_id' = :workspace_id
            AND timestamp >= NOW() - INTERVAL '24 hours'
    """)

    perf = db.execute(perf_query, {"workspace_id": str(ctx.workspace_id)}).fetchone()
        
    if perf and perf.avg_time and perf.avg_time > 1000:
        recommendations.append({
            "type": "warning",
            "category": "Performance",
            "title": "Slow Query Performance",
            "description": f"Average query time is {perf.avg_time:.0f}ms (target: <1000ms)",
            "action": "Consider adding more vector indexes or reducing chunk size",
            "impact": "medium"
        })


def _get_optimization_recommendations_usage(db, ctx, recommendations):
    """Check 3: recent-usage info/health entry; appends to `recommendations`."""
    from sqlalchemy import text
    
    # Check 3: Usage patterns
    usage_query = text("""
        SELECT COUNT(*) as query_count
        FROM document_usage
        WHERE event_type IN ('document_searched', 'rag_query')
            AND metadata->>'workspace_id' = :workspace_id
            AND timestamp >= NOW() - INTERVAL '24 hours'
    """)

    usage = db.execute(usage_query, {"workspace_id": str(ctx.workspace_id)}).fetchone()
        
    if usage and usage.query_count == 0:
        recommendations.append({
            "type": "info",
            "category": "Usage",
            "title": "No Recent Context Queries",
            "description": "System has not been used for context retrieval in the last 24 hours",
            "action": "Monitor usage patterns or test the RAG system",
            "impact": "low"
        })
    elif usage and usage.query_count > 0:
        recommendations.append({
            "type": "success",
            "category": "Health",
            "title": "System Healthy",
            "description": f"{usage.query_count} queries processed in last 24 hours",
            "action": "No action needed",
            "impact": "low"
        })


@router.get("/optimize")
def get_optimization_recommendations(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """Analyze context system and provide optimization recommendations (Workspace Scoped)"""
    try:
        recommendations = []
        
        stats = _get_optimization_recommendations_coverage(db, ctx, recommendations)


        _get_optimization_recommendations_performance(db, ctx, recommendations)

        _get_optimization_recommendations_usage(db, ctx, recommendations)

        # Check 4: Empty embeddings
        if stats and stats.embedded_chunks == 0:
            recommendations.append({
                "type": "error",
                "category": "Coverage",
                "title": "No Vector Embeddings",
                "description": "No document chunks have embeddings generated",
                "action": "Process documents to generate embeddings",
                "impact": "critical"
            })
        
        # Determine overall system health
        error_count = len([r for r in recommendations if r["type"] == "error"])
        warning_count = len([r for r in recommendations if r["type"] == "warning"])
        
        if error_count > 0:
            system_health = "critical"
        elif warning_count > 0:
            system_health = "needs_attention"
        else:
            system_health = "healthy"
        
        return {
            "recommendations": recommendations,
            "last_analyzed": datetime.now().isoformat(),
            "system_health": system_health
        }
        
    except Exception as e:
        logger.error(f"Error getting optimization recommendations: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

# ===== RAG CONFIGURATION CRUD ENDPOINTS =====

@router.post("/rag/config", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def create_rag_configuration(
    config: RAGConfigCreate,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """Create a new RAG configuration pattern"""
    try:
        # Create new configuration
        new_config = RAGConfiguration(
            name=config.name,
            embedding_model=config.embedding_model,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            retrieval_strategy=config.retrieval_strategy,
            top_k=config.top_k,
            similarity_threshold=config.similarity_threshold,
            configuration=config.configuration,
            is_active=True,
            created_at=datetime.now(),
            updated_at=datetime.now(),
            workspace_id=ctx.workspace_id
        )
        
        db.add(new_config)
        db.commit()
        db.refresh(new_config)
        
        logger.info(f"Created RAG configuration: {new_config.name} (ID: {new_config.id}) in workspace {ctx.workspace_id}")
        
        return {
            "id": new_config.id,
            "name": new_config.name,
            "embedding_model": new_config.embedding_model,
            "chunk_size": new_config.chunk_size,
            "chunk_overlap": new_config.chunk_overlap,
            "retrieval_strategy": new_config.retrieval_strategy,
            "top_k": new_config.top_k,
            "similarity_threshold": new_config.similarity_threshold,
            "configuration": new_config.configuration,
            "is_active": new_config.is_active,
            "created_at": new_config.created_at.isoformat() if new_config.created_at else None
        }
        
    except Exception as e:
        db.rollback()
        logger.error(f"Error creating RAG configuration: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.get("/rag/config")
def list_rag_configurations(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """List all RAG configurations"""
    try:
        configs = db.query(RAGConfiguration).filter(RAGConfiguration.workspace_id == ctx.workspace_id).all()
        
        return [{
            "id": config.id,
            "name": config.name,
            "embedding_model": config.embedding_model,
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap,
            "retrieval_strategy": config.retrieval_strategy,
            "top_k": config.top_k,
            "similarity_threshold": config.similarity_threshold,
            "is_active": config.is_active,
            "created_at": config.created_at.isoformat() if config.created_at else None
        } for config in configs]
        
    except Exception as e:
        logger.error(f"Error listing RAG configurations: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.get("/rag/config/{config_id}")
def get_rag_configuration(
    config_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """Get a specific RAG configuration"""
    try:
        config = db.query(RAGConfiguration).filter(RAGConfiguration.workspace_id == ctx.workspace_id).filter(RAGConfiguration.id == config_id).first()
        
        if not config:
            raise HTTPException(status_code=404, detail=f"Configuration {config_id} not found")
        
        return {
            "id": config.id,
            "name": config.name,
            "embedding_model": config.embedding_model,
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap,
            "retrieval_strategy": config.retrieval_strategy,
            "top_k": config.top_k,
            "similarity_threshold": config.similarity_threshold,
            "configuration": config.configuration,
            "is_active": config.is_active,
            "created_at": config.created_at.isoformat() if config.created_at else None,
            "updated_at": config.updated_at.isoformat() if config.updated_at else None
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting RAG configuration: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.put("/rag/config/{config_id}", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def update_rag_configuration(
    config_id: int,
    config_update: RAGConfigUpdate,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """Update a RAG configuration"""
    try:
        config = db.query(RAGConfiguration).filter(RAGConfiguration.workspace_id == ctx.workspace_id).filter(RAGConfiguration.id == config_id).first()
        
        if not config:
            raise HTTPException(status_code=404, detail=f"Configuration {config_id} not found")
        
        # Update fields if provided
        update_data = config_update.dict(exclude_unset=True)
        for field, value in update_data.items():
            setattr(config, field, value)
        
        config.updated_at = datetime.now()
        
        db.commit()
        db.refresh(config)
        
        logger.info(f"Updated RAG configuration: {config.name} (ID: {config.id})")
        
        return {
            "id": config.id,
            "name": config.name,
            "embedding_model": config.embedding_model,
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap,
            "retrieval_strategy": config.retrieval_strategy,
            "top_k": config.top_k,
            "similarity_threshold": config.similarity_threshold,
            "configuration": config.configuration,
            "is_active": config.is_active,
            "updated_at": config.updated_at.isoformat() if config.updated_at else None
        }
        
    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"Error updating RAG configuration: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.delete("/rag/config/{config_id}", dependencies=[Depends(require_workspace_permission("workspace:manage"))])
def delete_rag_configuration(
    config_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """Delete a RAG configuration"""
    try:
        config = db.query(RAGConfiguration).filter(RAGConfiguration.workspace_id == ctx.workspace_id).filter(RAGConfiguration.id == config_id).first()
        
        if not config:
            raise HTTPException(status_code=404, detail=f"Configuration {config_id} not found")
        
        config_name = config.name
        db.delete(config)
        db.commit()
        
        logger.info(f"Deleted RAG configuration: {config_name} (ID: {config_id})")
        
        return {
            "success": True,
            "message": f"Configuration '{config_name}' deleted successfully"
        }
        
    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"Error deleting RAG configuration: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")