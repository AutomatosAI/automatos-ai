"""
Unified Multimodal Knowledge API
=================================

Advanced multimodal knowledge management system.
Provides unified API for all knowledge base types:
- Documents (text, PDF, DOCX)
- Code (CodeGraph integration)
- Tables (extracted from documents)
- Images (with AI descriptions)
- Formulas (LaTeX math)
- Diagrams and charts
- Knowledge graphs
- Custom types

Research Foundation:
Multimodal RAG concepts informed by RAG-Anything (MIT License, HKUDS 2024).
Implementation is original Automatos code built on Context Engineering framework.

Author: Automatos AI Team
Created: October 2025
"""

import asyncio
import logging
import os
import tempfile
from typing import Dict, List, Optional, Any
from pathlib import Path
from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Query, Body, Form
from sqlalchemy.orm import Session
from sqlalchemy import text
from pydantic import BaseModel, Field
import json

from api.knowledge_item_rows import ITEM_KINDS, formula_details, image_details, remove_item, table_details
from api.knowledge_item_search import matching_items
from core.database.database import get_db
from core.database.read_release import release_if_read_only
from modules.rag import (
    create_multimodal_processor,
    ContentModality,
    TableExtraction,
    ImageExtraction,
    FormulaExtraction
)
from core.llm import install_credentials
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.auth.dependencies import RequestContext
from core.workspaces.audit import AuditService

logger = logging.getLogger(__name__)

# The provider whose key the multimodal processor's vision calls use.
OPENAI_PROVIDER = "openai"
NOT_UTF8 = "This file is not UTF-8 text. Save it as UTF-8 and upload it again."

# Initialize router
router = APIRouter(prefix="/api/knowledge", tags=["📚 Knowledge Base"])

# ================================================================
# Request/Response Models
# ================================================================

class KnowledgeTypeInfo(BaseModel):
    """Information about a knowledge base type"""
    type_name: str
    display_name: str
    description: Optional[str]
    icon: Optional[str]
    count: int
    supports_search: bool
    supports_relationships: bool


class KnowledgeItemCreate(BaseModel):
    """Request to create a knowledge item"""
    kb_type: str = Field(..., description="Knowledge base type (document, table, image, etc.)")
    title: Optional[str] = Field(None, description="Item title")
    content: str = Field(..., description="Item content")
    summary: Optional[str] = Field(None, description="Brief summary")
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict)
    quality_score: float = Field(0.5, ge=0.0, le=1.0)
    importance_score: float = Field(0.5, ge=0.0, le=1.0)
    visibility: str = Field("system", description="public, private, system, team")
    owner_id: Optional[str] = None


class KnowledgeItemResponse(BaseModel):
    """Response with knowledge item details"""
    id: int
    kb_type: str
    title: Optional[str]
    content_preview: str  # First 500 chars
    summary: Optional[str]
    quality_score: float
    importance_score: float
    status: str
    created_at: datetime
    multimodal_count: int = 0
    relationship_count: int = 0


class KnowledgeSearchRequest(BaseModel):
    """Request for knowledge search"""
    query: str = Field(..., description="Search query")
    kb_types: Optional[List[str]] = Field(None, description="Filter by knowledge types")
    limit: int = Field(10, ge=1, le=100)
    min_quality: float = Field(0.0, ge=0.0, le=1.0)
    use_semantic: bool = Field(True, description="Use semantic (vector) search")
    use_fulltext: bool = Field(True, description="Use full-text search")


class KnowledgeSearchResult(BaseModel):
    """Search result item"""
    id: int
    kb_type: str
    title: Optional[str]
    content_snippet: str
    relevance_score: float
    quality_score: float
    created_at: datetime


class DocumentUploadResponse(BaseModel):
    """Response after document upload"""
    success: bool
    document_id: Optional[int]
    knowledge_items_created: int
    tables_extracted: int
    images_extracted: int
    formulas_extracted: int
    processing_time_ms: int
    message: str


# ================================================================
# API Endpoints
# ================================================================

@router.get("/types", response_model=List[KnowledgeTypeInfo])
def get_knowledge_types(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    Get all available knowledge base types with counts.
    
    Returns list of knowledge types and how many items exist for each.
    """
    try:
        query = text("""
            SELECT 
                kt.type_name,
                kt.display_name,
                kt.description,
                kt.icon,
                kt.supports_search,
                kt.supports_relationships,
                COUNT(ki.id) as count
            FROM kb_types kt
            LEFT JOIN knowledge_items ki ON kt.id = ki.kb_type_id AND ki.status = 'active' AND ki.workspace_id = :workspace_id
            WHERE kt.enabled = true
            GROUP BY kt.id, kt.type_name, kt.display_name, kt.description, kt.icon, kt.supports_search, kt.supports_relationships
            ORDER BY kt.display_name
        """)
        
        results = db.execute(query, {"workspace_id": ctx.workspace_id}).fetchall()
        
        types = [
            KnowledgeTypeInfo(
                type_name=row.type_name,
                display_name=row.display_name,
                description=row.description,
                icon=row.icon,
                count=row.count or 0,
                supports_search=row.supports_search,
                supports_relationships=row.supports_relationships
            )
            for row in results
        ]
        
        return types
        
    except Exception as e:
        logger.error(f"Error fetching knowledge types: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


def _create_knowledge_item_insert(db, ctx, item, kb_type_id):
    """Insert the knowledge_items row; returns the id/created_at row."""
    # Create knowledge item
    insert_query = text("""
        INSERT INTO knowledge_items 
        (kb_type_id, title, content, summary, metadata, quality_score, importance_score, visibility, owner_id, status, workspace_id)
        VALUES 
        (:kb_type_id, :title, :content, :summary, :metadata, :quality_score, :importance_score, :visibility, :owner_id, 'active', :workspace_id)
        RETURNING id, created_at
    """)

    result = db.execute(
        insert_query,
        {
            "kb_type_id": kb_type_id,
            "title": item.title,
            "content": item.content,
            "summary": item.summary,
            "metadata": json.dumps(item.metadata),
            "quality_score": item.quality_score,
            "importance_score": item.importance_score,
            "visibility": item.visibility,
            "owner_id": item.owner_id,
            "workspace_id": ctx.workspace_id
        }
    ).fetchone()
    return result


@router.post("/items", response_model=KnowledgeItemResponse, dependencies=[Depends(require_workspace_permission("knowledge:create"))])
def create_knowledge_item(
    item: KnowledgeItemCreate,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    Create a new knowledge item.
    
    Manually create a knowledge item of any type.
    For document uploads, use /upload endpoint instead.
    """
    try:
        # Get kb_type_id
        kb_type_query = text("SELECT id FROM kb_types WHERE type_name = :type_name")
        kb_type_row = db.execute(kb_type_query, {"type_name": item.kb_type}).fetchone()
        
        if not kb_type_row:
            raise HTTPException(status_code=400, detail=f"Invalid knowledge type: {item.kb_type}")
        
        kb_type_id = kb_type_row.id
        
        result = _create_knowledge_item_insert(db, ctx, item, kb_type_id)
        AuditService(db).add(ctx.workspace_id, None, "knowledge_item:created", resource_type="knowledge_item",
                             resource_id=result.id, resource_name=item.title)
        db.commit()
        
        return KnowledgeItemResponse(
            id=result.id,
            kb_type=item.kb_type,
            title=item.title,
            content_preview=item.content[:500],
            summary=item.summary,
            quality_score=item.quality_score,
            importance_score=item.importance_score,
            status="active",
            created_at=result.created_at,
            multimodal_count=0,
            relationship_count=0
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error creating knowledge item: {e}")
        db.rollback()
        raise HTTPException(status_code=500, detail="Internal server error")


def _plain_text(file_path: str) -> str:
    """The text of an uploaded .txt or .md file; 400 when it is not UTF-8, the one encoding read here."""
    try:
        content = Path(file_path).read_text(encoding='utf-8')
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail=NOT_UTF8) from exc
    # UTF-16 without its opening mark decodes, with a zero character beside each letter, which the database refuses
    if '\x00' in content:
        raise HTTPException(status_code=400, detail=NOT_UTF8)
    return content


def _extract_multimodal(processor: Any, file_path: str, file_extension: str, *, extract_tables: bool,
                        extract_images: bool, extract_formulas: bool) -> Dict[str, Any]:
    """The uploaded file's text, tables, images and formulas; tables and images only from a PDF."""
    if file_extension == '.pdf':
        return processor.process_pdf_multimodal(
            file_path, extract_tables=extract_tables, extract_images=extract_images, extract_formulas=extract_formulas)
    text_content = _plain_text(file_path)
    formulas = processor.formula_processor.extract_formulas_from_text(text_content) if extract_formulas else []
    return {'text': text_content, 'tables': [], 'images': [], 'formulas': formulas}


@router.post("/upload", response_model=DocumentUploadResponse, dependencies=[Depends(require_workspace_permission("knowledge:create"))])
async def upload_document_multimodal(
    file: UploadFile = File(...),
    title: Optional[str] = Form(None),
    description: Optional[str] = Form(None),
    team_access: Optional[str] = Form(None),
    extract_tables: bool = Form(True),
    extract_images: bool = Form(True),
    extract_formulas: bool = Form(True),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    Upload a document and extract all multimodal content.
    
    Automatically extracts:
    - Text content (chunked and embedded)
    - Tables (with multiple formats)
    - Images (with AI descriptions)
    - Formulas (LaTeX math)
    
    Creates knowledge items for each extracted element.
    """
    start_time = datetime.now()

    try:
        # PRD-156 S1 / PRD-124: persist team_access (comma-separated → normalized
        # list) into each knowledge_item's metadata so retrieval can scope it.
        # knowledge_items has no team_access column; empty list = visible to all.
        from core.team_access import normalize_teams
        team_access_list: List[str] = normalize_teams(team_access.split(",")) if team_access else []

        # Validate file type: a PDF is parsed, the others are read as text (a Word file is neither)
        if not file.filename:
            raise HTTPException(status_code=400, detail="No file provided")
        
        file_extension = Path(file.filename).suffix.lower()
        allowed_types = {
            '.pdf': {'application/pdf'},
            '.txt': {'text/plain', 'application/octet-stream'},
            '.md': {'text/markdown', 'text/plain', 'application/octet-stream'},
        }

        if file_extension not in allowed_types:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type: {file_extension}. Allowed: {', '.join(allowed_types.keys())}"
            )

        # Validate MIME type matches extension
        if file.content_type and file.content_type not in allowed_types[file_extension]:
            raise HTTPException(
                status_code=400,
                detail=f"MIME type mismatch: {file.content_type} not valid for {file_extension}"
            )
        
        # Save file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as temp_file:
            content = await file.read()
            temp_file.write(content)
            temp_file_path = temp_file.name
        
        try:
            # Initialize multimodal processor (skip OpenAI vision key when disallowed by install lock)
            from core.llm.model_policy_install import check_install_provider

            openai_allowed, _reason = check_install_provider("openai")
            openai_key = None
            if openai_allowed:
                # The install's own stored OpenAI key (install_credentials), or none
                stored = install_credentials.install_key(OPENAI_PROVIDER)
                openai_key = stored[1] if stored else None
            processor = create_multimodal_processor(openai_key)
            
            # Parsing, text recognition and the image descriptions hold their thread for as long as
            # they take, so they get one of their own, and the pool its connection back meanwhile
            release_if_read_only(db)
            results = await asyncio.to_thread(
                _extract_multimodal, processor, temp_file_path, file_extension,
                extract_tables=extract_tables, extract_images=extract_images, extract_formulas=extract_formulas,
            )
            
            # Create knowledge items
            knowledge_items_created = 0
            
            # Get kb_type_ids
            type_query = text("SELECT type_name, id FROM kb_types WHERE type_name IN ('document', 'table', 'image', 'formula')")
            type_rows = db.execute(type_query).fetchall()
            type_map = {row.type_name: row.id for row in type_rows}
            
            # 1. Create main document knowledge item
            if results['text']:
                doc_title = title or file.filename
                summary = results['text'][:500] + "..." if len(results['text']) > 500 else results['text']
                
                doc_query = text("""
                    INSERT INTO knowledge_items 
                    (kb_type_id, title, content, summary, metadata, status, source_type, source_id, workspace_id)
                    VALUES 
                    (:kb_type_id, :title, :content, :summary, :metadata, 'active', 'upload', :source_id, :workspace_id)
                    RETURNING id
                """)
                
                doc_result = db.execute(
                    doc_query,
                    {
                        "kb_type_id": type_map['document'],
                        "title": doc_title,
                        "content": results['text'],
                        "summary": summary,
                        "metadata": json.dumps({"filename": file.filename, "description": description, "team_access": team_access_list}),
                        "source_id": file.filename,
                        "workspace_id": ctx.workspace_id
                    }
                ).fetchone()
                
                document_id = doc_result.id
                knowledge_items_created += 1
            else:
                document_id = None
            
            # 2. Create table knowledge items
            for table in results['tables']:
                table_query = text("""
                    INSERT INTO knowledge_items 
                    (kb_type_id, parent_id, title, content, metadata, status, source_type, source_id, workspace_id)
                    VALUES 
                    (:kb_type_id, :parent_id, :title, :content, :metadata, 'active', 'extraction', :source_id, :workspace_id)
                    RETURNING id
                """)
                
                table_content = table.markdown
                table_title = table.caption or f"Table {table.row_count}x{table.column_count} from {file.filename}"
                
                table_result = db.execute(
                    table_query,
                    {
                        "kb_type_id": type_map['table'],
                        "parent_id": document_id,
                        "title": table_title,
                        "content": table_content,
                        "metadata": json.dumps({
                            "headers": table.headers,
                            "row_count": table.row_count,
                            "column_count": table.column_count,
                            "page_number": table.page_number,
                            "team_access": team_access_list
                        }),
                        "source_id": file.filename,
                        "workspace_id": ctx.workspace_id
                    }
                ).fetchone()
                
                # Store in kb_tables (workspace_id implied by knowledge_item, but schema says kb_tables also has workspace_id!)
                # Wait, schema DOES have workspace_id for kb_tables. Let's add it.
                kb_table_query = text("""
                    INSERT INTO kb_tables 
                    (knowledge_item_id, headers, row_count, column_count, markdown_representation, csv_data, json_data, caption, workspace_id)
                    VALUES 
                    (:knowledge_item_id, :headers, :row_count, :column_count, :markdown, :csv, :json_data, :caption, :workspace_id)
                """)
                
                db.execute(
                    kb_table_query,
                    {
                        "knowledge_item_id": table_result.id,
                        "headers": json.dumps(table.headers),
                        "row_count": table.row_count,
                        "column_count": table.column_count,
                        "markdown": table.markdown,
                        "csv": table.csv,
                        "json_data": json.dumps(table.json),
                        "caption": table.caption,
                        "workspace_id": ctx.workspace_id
                    }
                )
                
                knowledge_items_created += 1
            
            # 3. Create image knowledge items
            for image in results['images']:
                image_query = text("""
                    INSERT INTO knowledge_items 
                    (kb_type_id, parent_id, title, content, metadata, status, source_type, source_id, workspace_id)
                    VALUES 
                    (:kb_type_id, :parent_id, :title, :content, :metadata, 'active', 'extraction', :source_id, :workspace_id)
                    RETURNING id
                """)
                
                image_title = image.caption or f"Image from {file.filename} page {image.page_number}"
                image_content = image.description
                
                image_result = db.execute(
                    image_query,
                    {
                        "kb_type_id": type_map['image'],
                        "parent_id": document_id,
                        "title": image_title,
                        "content": image_content,
                        "metadata": json.dumps({
                            "width": image.width,
                            "height": image.height,
                            "format": image.format,
                            "page_number": image.page_number,
                            "team_access": team_access_list
                        }),
                        "source_id": file.filename,
                        "workspace_id": ctx.workspace_id
                    }
                ).fetchone()
                
                # Store in kb_images
                kb_image_query = text("""
                    INSERT INTO kb_images 
                    (knowledge_item_id, width, height, format, file_size_bytes, description, caption, detected_text, image_data, thumbnail_data, workspace_id)
                    VALUES 
                    (:knowledge_item_id, :width, :height, :format, :file_size_bytes, :description, :caption, :detected_text, :image_data, :thumbnail_data, :workspace_id)
                """)
                
                db.execute(
                    kb_image_query,
                    {
                        "knowledge_item_id": image_result.id,
                        "width": image.width,
                        "height": image.height,
                        "format": image.format,
                        "file_size_bytes": image.file_size_bytes,
                        "description": image.description,
                        "caption": image.caption,
                        "detected_text": image.detected_text,
                        "image_data": image.image_data,
                        "thumbnail_data": image.thumbnail_data,
                        "workspace_id": ctx.workspace_id
                    }
                )
                
                knowledge_items_created += 1
            
            # 4. Create formula knowledge items
            for formula in results['formulas']:
                formula_query = text("""
                    INSERT INTO knowledge_items 
                    (kb_type_id, parent_id, title, content, metadata, status, source_type, source_id, workspace_id)
                    VALUES 
                    (:kb_type_id, :parent_id, :title, :content, :metadata, 'active', 'extraction', :source_id, :workspace_id)
                    RETURNING id
                """)
                
                formula_title = f"{formula.domain.capitalize()} formula from {file.filename}"
                formula_content = formula.latex
                
                formula_result = db.execute(
                    formula_query,
                    {
                        "kb_type_id": type_map['formula'],
                        "parent_id": document_id,
                        "title": formula_title,
                        "content": formula_content,
                        "metadata": json.dumps({
                            "formula_type": formula.formula_type,
                            "domain": formula.domain,
                            "complexity": formula.complexity,
                            "team_access": team_access_list
                        }),
                        "source_id": file.filename,
                        "workspace_id": ctx.workspace_id
                    }
                ).fetchone()
                
                # Store in kb_formulas
                kb_formula_query = text("""
                    INSERT INTO kb_formulas 
                    (knowledge_item_id, latex, ascii_math, variables, operators, formula_type, domain, complexity_level, workspace_id)
                    VALUES 
                    (:knowledge_item_id, :latex, :ascii_math, :variables, :operators, :formula_type, :domain, :complexity_level, :workspace_id)
                """)
                
                db.execute(
                    kb_formula_query,
                    {
                        "knowledge_item_id": formula_result.id,
                        "latex": formula.latex,
                        "ascii_math": formula.ascii_math,
                        "variables": json.dumps(formula.variables),
                        "operators": json.dumps(formula.operators),
                        "formula_type": formula.formula_type,
                        "domain": formula.domain,
                        "complexity_level": formula.complexity,
                        "workspace_id": ctx.workspace_id
                    }
                )
                
                knowledge_items_created += 1
            
            AuditService(db).add(ctx.workspace_id, None, "knowledge_item:created", resource_type="knowledge_item",
                                 resource_id=document_id, resource_name=file.filename,
                                 details={"items": knowledge_items_created})
            db.commit()

            # Generate embeddings for all created knowledge items
            try:
                from core.llm.embedding_manager import create_embedding_manager
                embedding_manager = create_embedding_manager()

                # Collect all item IDs and their content for embedding
                items_to_embed = []

                # Main document
                if document_id and results['text']:
                    items_to_embed.append((document_id, results['text'][:8000]))

                # Tables - fetch IDs from recently inserted items
                for table in results['tables']:
                    table_content = table.markdown
                    if table_content:
                        # Get the knowledge_item for this table by querying recent inserts
                        item_query = text("""
                            SELECT id, content FROM knowledge_items
                            WHERE parent_id = :parent_id AND kb_type_id = :kb_type_id AND workspace_id = :workspace_id
                            ORDER BY created_at DESC
                        """)
                        table_items = db.execute(item_query, {
                            "parent_id": document_id,
                            "kb_type_id": type_map.get('table'),
                            "workspace_id": ctx.workspace_id
                        }).fetchall()
                        for ti in table_items:
                            items_to_embed.append((ti.id, ti.content[:8000] if ti.content else ''))

                # Images
                for image in results['images']:
                    if image.description:
                        image_query = text("""
                            SELECT id, content FROM knowledge_items
                            WHERE parent_id = :parent_id AND kb_type_id = :kb_type_id AND workspace_id = :workspace_id
                            ORDER BY created_at DESC
                        """)
                        image_items = db.execute(image_query, {
                            "parent_id": document_id,
                            "kb_type_id": type_map.get('image'),
                            "workspace_id": ctx.workspace_id
                        }).fetchall()
                        for ii in image_items:
                            items_to_embed.append((ii.id, ii.content[:8000] if ii.content else ''))

                # Formulas
                for formula in results['formulas']:
                    formula_query = text("""
                        SELECT id, content FROM knowledge_items
                        WHERE parent_id = :parent_id AND kb_type_id = :kb_type_id AND workspace_id = :workspace_id
                        ORDER BY created_at DESC
                    """)
                    formula_items = db.execute(formula_query, {
                        "parent_id": document_id,
                        "kb_type_id": type_map.get('formula'),
                        "workspace_id": ctx.workspace_id
                    }).fetchall()
                    for fi in formula_items:
                        items_to_embed.append((fi.id, fi.content[:8000] if fi.content else ''))

                # Deduplicate by item ID
                seen_ids = set()
                unique_items = []
                for item_id, content in items_to_embed:
                    if item_id not in seen_ids and content:
                        seen_ids.add(item_id)
                        unique_items.append((item_id, content))

                # Generate and store embeddings
                for item_id, content in unique_items:
                    try:
                        embedding = await embedding_manager.generate_embedding(content)
                        embedding_str = '[' + ','.join(str(v) for v in embedding) + ']'
                        update_query = text("""
                            UPDATE knowledge_items SET embedding = CAST(:embedding AS vector)
                            WHERE id = :item_id
                        """)
                        db.execute(update_query, {"embedding": embedding_str, "item_id": item_id})
                    except Exception as embed_err:
                        logger.warning(f"Failed to generate embedding for item {item_id}: {embed_err}")

                db.commit()
                logger.info(f"Generated embeddings for {len(unique_items)} knowledge items")

            except Exception as e:
                logger.warning(f"Embedding generation failed (non-fatal): {e}")

            # Calculate processing time
            processing_time_ms = int((datetime.now() - start_time).total_seconds() * 1000)
            
            return DocumentUploadResponse(
                success=True,
                document_id=document_id,
                knowledge_items_created=knowledge_items_created,
                tables_extracted=len(results['tables']),
                images_extracted=len(results['images']),
                formulas_extracted=len(results['formulas']),
                processing_time_ms=processing_time_ms,
                message=f"Successfully processed {file.filename} and created {knowledge_items_created} knowledge items"
            )
            
        finally:
            # Clean up temp file
            Path(temp_file_path).unlink(missing_ok=True)
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error uploading document: {e}")
        db.rollback()
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/search", response_model=List[KnowledgeSearchResult], dependencies=[Depends(require_workspace_permission("knowledge:read"))])
def search_knowledge(
    search: KnowledgeSearchRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    Search across all knowledge types.
    
    Finds the formulas, tables and images whose text holds the query, newest first.
    An empty query or ``*`` lists everything. ``kb_types`` narrows the kinds searched.
    """
    try:
        # PRD-157 S1: fail-closed workspace scope via the centralized choke point.
        # kb_formulas/kb_tables/kb_images are workspace assets (no team granularity);
        # the builder guarantees we never search without a resolved workspace.
        from modules.rag.retrieval_filters import build_retrieval_filters
        build_retrieval_filters(workspace_id=ctx.workspace_id)

        found = matching_items(db, ctx.workspace_id, search.query, search.kb_types, search.limit)
        return [KnowledgeSearchResult(**item) for item in found]

    except Exception as e:
        logger.error(f"Error searching knowledge: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/items/{item_id}")
def get_knowledge_item(
    item_id: int,
    type: str = Query(..., description="Knowledge type: table, formula, or image"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    Get a specific knowledge item with all its multimodal content.
    """
    try:
        # Query the appropriate table based on type
        if type == 'formula':
            return formula_details(db, ctx.workspace_id, item_id)
        elif type == 'table':
            return table_details(db, ctx.workspace_id, item_id)
        elif type == 'image':
            return image_details(db, ctx.workspace_id, item_id)
        else:
            raise HTTPException(status_code=400, detail=f"Invalid type: {type}")
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching knowledge item {item_id}: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.delete("/items/{item_id}", dependencies=[Depends(require_workspace_permission("knowledge:delete"))])
def delete_knowledge_item(
    item_id: int,
    type: str = Query(..., description="Knowledge type: table, formula, or image"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    Delete one extracted item. The document it was found in stays.
    """
    if type not in ITEM_KINDS:
        raise HTTPException(status_code=400, detail=f"Invalid type: {type}")
    try:
        if not remove_item(db, ctx.workspace_id, type, item_id):
            raise HTTPException(status_code=404, detail=f"{type.capitalize()} not found")
        AuditService(db).add(ctx.workspace_id, None, "knowledge_item:deleted", resource_type="knowledge_item",
                             resource_id=item_id, details={"type": type})
        db.commit()
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Error deleting %s %s", type, item_id)
        db.rollback()
        raise HTTPException(status_code=500, detail="Internal server error") from exc
    return {"success": True, "message": f"{type.capitalize()} deleted", "deleted_id": item_id}


@router.get("/stats")
def get_knowledge_stats(
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    Get statistics about the knowledge base.
    
    Returns counts, quality metrics, and usage stats for all knowledge types.
    """
    try:
        # Get direct counts from multimodal tables
        tables_count_query = text("SELECT COUNT(*) as count FROM kb_tables WHERE workspace_id = :workspace_id")
        formulas_count_query = text("SELECT COUNT(*) as count FROM kb_formulas WHERE workspace_id = :workspace_id")
        images_count_query = text("SELECT COUNT(*) as count FROM kb_images WHERE workspace_id = :workspace_id")
        
        tables_count = db.execute(tables_count_query, {"workspace_id": ctx.workspace_id}).fetchone().count
        formulas_count = db.execute(formulas_count_query, {"workspace_id": ctx.workspace_id}).fetchone().count
        images_count = db.execute(images_count_query, {"workspace_id": ctx.workspace_id}).fetchone().count
        
        stats = {
            "by_type": [
                {
                    "type": "table",
                    "display_name": "Tables",
                    "count": tables_count,
                    "avg_quality": 1.0,
                    "avg_importance": 1.0,
                    "last_created": None
                },
                {
                    "type": "formula",
                    "display_name": "Formulas",
                    "count": formulas_count,
                    "avg_quality": 1.0,
                    "avg_importance": 1.0,
                    "last_created": None
                },
                {
                    "type": "image",
                    "display_name": "Images",
                    "count": images_count,
                    "avg_quality": 1.0,
                    "avg_importance": 1.0,
                    "last_created": None
                }
            ],
            "totals": {
                "total_items": tables_count + formulas_count + images_count,
                "overall_quality": 1.0
            }
        }
        
        return stats
        
    except Exception as e:
        logger.error(f"Error getting knowledge stats: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

