
"""
Context Engineering API Endpoints
=================================

Real RAG monitoring and configuration endpoints with David Kimaii's context engineering system.
"""

import logging
from datetime import datetime

from fastapi import APIRouter, HTTPException, Depends, Query
from sqlalchemy.orm import Session

from core.database.database import get_db
from modules.rag import get_rag_service, RAGService
from core.auth.hybrid import get_request_context_hybrid
from core.auth.dependencies import RequestContext

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/context", tags=["Context Engineering"])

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
    """Get the recent context queries of the workspace the request names"""
    try:
        return rag_service.get_recent_queries(db, limit, workspace_id=ctx.workspace_id)
        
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
