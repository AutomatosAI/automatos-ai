"""
Multimodal Knowledge Tools - Executor for PRD-19 Multimodal Knowledge Base
===========================================================================

Tool executor that wraps the multimodal knowledge API for use by agents.
Integrates with PRD-17 Tool Registry.

Provides:
- search_tables: Find structured data tables
- search_images: Find images and diagrams with AI descriptions
- search_formulas: Find mathematical formulas
- search_multimodal: Unified search across all types
"""

import logging
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
from sqlalchemy.orm import Session
from sqlalchemy import text

from core.security.surface import reads_only_the_shared
from core.team_access import normalize_team, metadata_team_filter_clause

logger = logging.getLogger(__name__)

# What search_multimodal searches when no type is named: the EXTRACTED knowledge.
# A document's own knowledge_items row is a catalog entry nothing embeds, so
# "document" never returned a result here; documents are searched through
# search_knowledge, over their embedded chunks (F081, Gerard's option A).
# An explicit "document" is still honoured.
DEFAULT_KB_TYPES = ("table", "image", "formula", "codegraph")
# PRD-289 §5.6: a room's turn reads an item no team limits and no person keeps.
ROOM_ITEMS_CLAUSE = ("AND COALESCE(ki.metadata->'team_access', '[]'::jsonb) = '[]'::jsonb "
                     "AND ki.visibility IS DISTINCT FROM 'private' AND ki.visibility IS DISTINCT FROM 'team'")


class MultimodalKnowledgeTools:
    """
    Executor for multimodal knowledge base tools.
    
    Wraps the knowledge_multimodal API to provide tool interface
    compatible with PRD-17 Tool Registry.
    """
    
    def __init__(self, db_session: Optional[Session] = None):
        """Initialize multimodal tools with database session"""
        self.db = db_session
        self.logger = logging.getLogger(f"{__name__}.MultimodalKnowledgeTools")

    async def _embed_query(self, query: str) -> Optional[str]:
        """Embed the query text into a pgvector literal for real semantic ranking.

        Replaces the broken ``WHERE content = :query`` exact-match subquery that
        returned NULL (and NULL similarity / NULL ordering) for any novel query.
        Returns ``None`` on failure so callers fail closed instead of running an
        unranked scan.
        """
        try:
            from core.llm.embedding_manager import create_embedding_manager
            embedding_manager = create_embedding_manager()
            embedding = await embedding_manager.generate_embedding(query)
            if not embedding:
                return None
            return '[' + ','.join(str(v) for v in embedding) + ']'
        except Exception as e:
            self.logger.error(f"Query embedding failed: {e}")
            return None

    def _scope(
        self,
        workspace_id: str,
        team: Optional[str] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """Build the mandatory workspace + optional team scoping clause shared by
        every multimodal tool (PRD-156 S1).

        One source of truth so the four tools never drift into a hand-rolled
        per-tool filter. ``knowledge_items`` has no ``team_access`` column — its
        scoping lives in ``metadata->'team_access'`` — so team filtering reuses
        ``core.team_access.metadata_team_filter_clause`` (the JSONB variant of
        the canonical PRD-124 clause). Team filter applies only when a team is
        supplied, mirroring ``modules/rag/service.py``. PRD-289 §5.6: in a room's turn,
        only items no team limits (in their metadata) and no person keeps (``visibility``).
        """
        clause = "AND ki.workspace_id = CAST(:workspace_id AS uuid)"
        params: Dict[str, Any] = {"workspace_id": str(workspace_id)}
        team_norm = normalize_team(team) if team else None
        if team_norm:
            clause += " " + metadata_team_filter_clause("ki.metadata", "team_access")
            params["team"] = team_norm
        if reads_only_the_shared():  # PRD-289 §5.6, PRD-299: what no team limits and no person keeps
            clause += " " + ROOM_ITEMS_CLAUSE
        return clause, params

    async def search_tables(
        self,
        query: str,
        limit: int = 5,
        workspace_id: Optional[str] = None,
        team: Optional[str] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Search for tables in the knowledge base.

        Args:
            query: Search query for tables
            limit: Maximum number of results
            workspace_id: Tenant scope (mandatory; fails closed if absent)
            team: Optional team scope (PRD-124)

        Returns:
            {
                "success": bool,
                "results": List[table items],
                "count": int
            }
        """
        try:
            self.logger.info(f"Searching tables: query='{query}', limit={limit}, workspace={workspace_id}")

            # PRD-156 S1: cross-tenant fail-closed — never run an unscoped scan.
            if not workspace_id:
                self.logger.warning("search_tables called without workspace_id — failing closed")
                return {"success": False, "error": "workspace_id is required for multimodal search", "results": [], "count": 0}

            # Query knowledge base for tables
            if not self.db:
                from core.database.database import SessionLocal
                self.db = SessionLocal()

            query_embedding = await self._embed_query(query)
            if query_embedding is None:
                return {"success": False, "error": "Failed to embed query", "results": [], "count": 0}

            scope_sql, params = self._scope(workspace_id, team)
            params.update({"query_embedding": query_embedding, "limit": limit})

            search_query = text(f"""
                SELECT
                    ki.id,
                    ki.title,
                    ki.content,
                    ki.summary,
                    kt.markdown_representation,
                    kt.csv_data,
                    kt.row_count,
                    kt.column_count,
                    ki.quality_score,
                    ki.created_at,
                    1 - (ki.embedding <=> CAST(:query_embedding AS vector)) as similarity
                FROM knowledge_items ki
                JOIN kb_tables kt ON kt.knowledge_item_id = ki.id
                JOIN kb_types kbt ON ki.kb_type_id = kbt.id
                WHERE kbt.type_name = 'table'
                    AND ki.status = 'active'
                    AND ki.embedding IS NOT NULL
                    {scope_sql}
                ORDER BY ki.embedding <=> CAST(:query_embedding AS vector)
                LIMIT :limit
            """)

            results = self.db.execute(search_query, params).fetchall()
            
            # Format results
            formatted_results = []
            for row in results:
                formatted_results.append({
                    "id": row.id,
                    "title": row.title,
                    "summary": row.summary or row.content[:200],
                    "markdown": row.markdown_representation,
                    "csv": row.csv_data,
                    "rows": row.row_count,
                    "columns": row.column_count,
                    "quality": row.quality_score,
                    "similarity": float(row.similarity) if row.similarity else 0.0,
                    "created_at": row.created_at.isoformat() if row.created_at else None
                })
            
            self.logger.info(f"Found {len(formatted_results)} tables")
            
            return {
                "success": True,
                "results": formatted_results,
                "count": len(formatted_results),
                "query": query
            }
            
        except Exception as e:
            self.logger.error(f"Error searching tables: {e}")
            return {
                "success": False,
                "error": str(e),
                "results": [],
                "count": 0
            }
    
    async def search_images(
        self,
        query: str,
        limit: int = 5,
        workspace_id: Optional[str] = None,
        team: Optional[str] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Search for images and visual content.

        Args:
            query: Search query for images
            limit: Maximum number of results
            workspace_id: Tenant scope (mandatory; fails closed if absent)
            team: Optional team scope (PRD-124)

        Returns:
            {
                "success": bool,
                "results": List[image items with descriptions],
                "count": int
            }
        """
        try:
            self.logger.info(f"Searching images: query='{query}', limit={limit}, workspace={workspace_id}")

            # PRD-156 S1: cross-tenant fail-closed — never run an unscoped scan.
            if not workspace_id:
                self.logger.warning("search_images called without workspace_id — failing closed")
                return {"success": False, "error": "workspace_id is required for multimodal search", "results": [], "count": 0}

            if not self.db:
                from core.database.database import SessionLocal
                self.db = SessionLocal()

            query_embedding = await self._embed_query(query)
            if query_embedding is None:
                return {"success": False, "error": "Failed to embed query", "results": [], "count": 0}

            scope_sql, params = self._scope(workspace_id, team)
            params.update({"query_embedding": query_embedding, "limit": limit})

            search_query = text(f"""
                SELECT
                    ki.id,
                    ki.title,
                    ki.content,
                    kimg.description,
                    kimg.detected_text,
                    kimg.width,
                    kimg.height,
                    kimg.format,
                    ki.quality_score,
                    ki.created_at,
                    1 - (ki.embedding <=> CAST(:query_embedding AS vector)) as similarity
                FROM knowledge_items ki
                JOIN kb_images kimg ON kimg.knowledge_item_id = ki.id
                JOIN kb_types kbt ON ki.kb_type_id = kbt.id
                WHERE kbt.type_name = 'image'
                    AND ki.status = 'active'
                    AND ki.embedding IS NOT NULL
                    {scope_sql}
                ORDER BY ki.embedding <=> CAST(:query_embedding AS vector)
                LIMIT :limit
            """)

            results = self.db.execute(search_query, params).fetchall()
            
            # Format results
            formatted_results = []
            for row in results:
                formatted_results.append({
                    "id": row.id,
                    "title": row.title,
                    "description": row.description,
                    "ocr_text": row.detected_text,
                    "width": row.width,
                    "height": row.height,
                    "format": row.format,
                    "quality": row.quality_score,
                    "similarity": float(row.similarity) if row.similarity else 0.0,
                    "created_at": row.created_at.isoformat() if row.created_at else None
                })
            
            self.logger.info(f"Found {len(formatted_results)} images")
            
            return {
                "success": True,
                "results": formatted_results,
                "count": len(formatted_results),
                "query": query
            }
            
        except Exception as e:
            self.logger.error(f"Error searching images: {e}")
            return {
                "success": False,
                "error": str(e),
                "results": [],
                "count": 0
            }
    
    async def search_formulas(
        self,
        query: str,
        limit: int = 5,
        workspace_id: Optional[str] = None,
        team: Optional[str] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Search for mathematical formulas.

        Args:
            query: Search query for formulas
            limit: Maximum number of results
            workspace_id: Tenant scope (mandatory; fails closed if absent)
            team: Optional team scope (PRD-124)

        Returns:
            {
                "success": bool,
                "results": List[formula items with LaTeX],
                "count": int
            }
        """
        try:
            self.logger.info(f"Searching formulas: query='{query}', limit={limit}, workspace={workspace_id}")

            # PRD-156 S1: cross-tenant fail-closed — never run an unscoped scan.
            if not workspace_id:
                self.logger.warning("search_formulas called without workspace_id — failing closed")
                return {"success": False, "error": "workspace_id is required for multimodal search", "results": [], "count": 0}

            if not self.db:
                from core.database.database import SessionLocal
                self.db = SessionLocal()

            query_embedding = await self._embed_query(query)
            if query_embedding is None:
                return {"success": False, "error": "Failed to embed query", "results": [], "count": 0}

            scope_sql, params = self._scope(workspace_id, team)
            params.update({"query_embedding": query_embedding, "limit": limit})

            search_query = text(f"""
                SELECT
                    ki.id,
                    ki.title,
                    ki.content,
                    kf.latex,
                    kf.ascii_math,
                    kf.variables,
                    kf.operators,
                    kf.formula_type,
                    kf.domain,
                    kf.complexity_level,
                    ki.quality_score,
                    ki.created_at,
                    1 - (ki.embedding <=> CAST(:query_embedding AS vector)) as similarity
                FROM knowledge_items ki
                JOIN kb_formulas kf ON kf.knowledge_item_id = ki.id
                JOIN kb_types kbt ON ki.kb_type_id = kbt.id
                WHERE kbt.type_name = 'formula'
                    AND ki.status = 'active'
                    AND ki.embedding IS NOT NULL
                    {scope_sql}
                ORDER BY ki.embedding <=> CAST(:query_embedding AS vector)
                LIMIT :limit
            """)

            results = self.db.execute(search_query, params).fetchall()
            
            # Format results
            formatted_results = []
            for row in results:
                formatted_results.append({
                    "id": row.id,
                    "title": row.title,
                    "latex": row.latex,
                    "ascii": row.ascii_math,
                    "variables": row.variables,
                    "operators": row.operators,
                    "formula_type": row.formula_type,
                    "domain": row.domain,
                    "complexity": row.complexity_level,
                    "quality": row.quality_score,
                    "similarity": float(row.similarity) if row.similarity else 0.0,
                    "created_at": row.created_at.isoformat() if row.created_at else None
                })
            
            self.logger.info(f"Found {len(formatted_results)} formulas")
            
            return {
                "success": True,
                "results": formatted_results,
                "count": len(formatted_results),
                "query": query
            }
            
        except Exception as e:
            self.logger.error(f"Error searching formulas: {e}")
            return {
                "success": False,
                "error": str(e),
                "results": [],
                "count": 0
            }
    
    async def search_multimodal(
        self,
        query: str,
        kb_types: List[str] = None,
        limit: int = 10,
        workspace_id: Optional[str] = None,
        team: Optional[str] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Unified search across the extracted knowledge types.

        Args:
            query: Search query
            kb_types: Knowledge types to search (default: DEFAULT_KB_TYPES — the
                extracted types; documents go through search_knowledge)
            limit: Maximum total results
            workspace_id: Tenant scope (mandatory; fails closed if absent)
            team: Optional team scope (PRD-124)

        Returns:
            {
                "success": bool,
                "results": List[items from all types],
                "count": int,
                "breakdown": Dict[type, count]
            }
        """
        try:
            self.logger.info(f"Multimodal search: query='{query}', types={kb_types}, limit={limit}, workspace={workspace_id}")

            # PRD-156 S1: cross-tenant fail-closed — never run an unscoped scan.
            if not workspace_id:
                self.logger.warning("search_multimodal called without workspace_id — failing closed")
                return {"success": False, "error": "workspace_id is required for multimodal search", "results": [], "count": 0, "breakdown": {}}

            if kb_types is None:
                kb_types = list(DEFAULT_KB_TYPES)
            else:
                # Normalize common aliases from older UI/tool prompts
                alias_map = {
                    "docs": "document",
                    "doc": "document",
                    "documents": "document",
                    "tables": "table",
                    "images": "image",
                    "img": "image",
                    "formulas": "formula",
                    # IMPORTANT: the DB kb_type for code is `codegraph`
                    "code": "codegraph",
                    "codebase": "codegraph",
                    "source": "codegraph",
                }
                normalized: List[str] = []
                for t in kb_types:
                    tt = (t or "").strip().lower()
                    if not tt:
                        continue
                    normalized.append(alias_map.get(tt, tt))
                kb_types = normalized or list(DEFAULT_KB_TYPES)
            
            if not self.db:
                from core.database.database import SessionLocal
                self.db = SessionLocal()

            query_embedding = await self._embed_query(query)
            if query_embedding is None:
                return {"success": False, "error": "Failed to embed query", "results": [], "count": 0, "breakdown": {}}

            scope_sql, params = self._scope(workspace_id, team)
            params.update({"query_embedding": query_embedding, "kb_types": kb_types, "limit": limit})

            # Search across all specified types
            search_query = text(f"""
                SELECT
                    ki.id,
                    ki.title,
                    ki.content,
                    ki.summary,
                    kbt.type_name as kb_type,
                    kbt.display_name as kb_type_display,
                    ki.quality_score,
                    ki.importance_score,
                    ki.created_at,
                    1 - (ki.embedding <=> CAST(:query_embedding AS vector)) as similarity
                FROM knowledge_items ki
                JOIN kb_types kbt ON ki.kb_type_id = kbt.id
                WHERE kbt.type_name = ANY(:kb_types)
                    AND ki.status = 'active'
                    AND ki.embedding IS NOT NULL
                    {scope_sql}
                ORDER BY ki.embedding <=> CAST(:query_embedding AS vector)
                LIMIT :limit
            """)

            results = self.db.execute(search_query, params).fetchall()
            
            # Format results
            formatted_results = []
            breakdown = {}
            
            for row in results:
                kb_type = row.kb_type
                if kb_type not in breakdown:
                    breakdown[kb_type] = 0
                breakdown[kb_type] += 1
                
                formatted_results.append({
                    "id": row.id,
                    "kb_type": kb_type,
                    "kb_type_display": row.kb_type_display,
                    "title": row.title,
                    "summary": row.summary or row.content[:200],
                    "content": row.content[:500],  # Truncate content
                    "quality": row.quality_score,
                    "importance": row.importance_score,
                    "similarity": float(row.similarity) if row.similarity else 0.0,
                    "created_at": row.created_at.isoformat() if row.created_at else None
                })
            
            self.logger.info(f"Found {len(formatted_results)} items across {len(breakdown)} types")
            
            return {
                "success": True,
                "results": formatted_results,
                "count": len(formatted_results),
                "breakdown": breakdown,
                "query": query,
                "kb_types_searched": kb_types
            }
            
        except Exception as e:
            self.logger.error(f"Error in multimodal search: {e}")
            return {
                "success": False,
                "error": str(e),
                "results": [],
                "count": 0,
                "breakdown": {}
            }


# Singleton instance
_instance: Optional[MultimodalKnowledgeTools] = None


def get_multimodal_knowledge_tools(db_session: Optional[Session] = None) -> MultimodalKnowledgeTools:
    """Get singleton instance of MultimodalKnowledgeTools"""
    global _instance
    if _instance is None:
        _instance = MultimodalKnowledgeTools(db_session)
    return _instance


