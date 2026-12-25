"""
CodeGraph API Endpoints
=======================

REST API for code indexing and intelligent search.
"""

import logging
import asyncio
import json
from typing import Any, Dict, List, Optional, Sequence, Set
from fastapi import APIRouter, Depends, HTTPException, Query, Body, Request, Header
from sqlalchemy.orm import Session
from sqlalchemy import text
from pydantic import BaseModel, Field

from api.github_webhooks import require_github_signature
from core.database.database import get_db
from modules.codegraph import CodeGraphService
from modules.codegraph.codegraph_service import DEFAULT_BRANCH
from modules.codegraph.project_checks import repository_refusal
from core.auth.hybrid import get_request_context_hybrid
from core.auth.workspace_permission import require_workspace_permission
from core.auth.dependencies import RequestContext
from core.monitoring.automatos_logging import http_scope_var
from core.security.rate_limiter import check_rate_limit
from core.workspaces.audit_capture import record_new
from core.workspaces.audit_route import records
from config import config

logger = logging.getLogger(__name__)

# The provider whose key CodeGraph's embeddings call (OpenAI's embeddings API).
OPENAI_PROVIDER = "openai"
router = APIRouter(prefix="/api/code-graph", tags=["code-graph"])

# Request/Response Models
class IndexGitHubRequest(BaseModel):
    """Request to index a GitHub repository"""
    project_name: str = Field(..., description="Unique project name")
    github_url: str = Field(..., description="GitHub repository URL")
    branch: str = Field(default="main", description="Branch to index")
    auth_token: Optional[str] = Field(None, description="GitHub auth token for private repos")
    exclude_patterns: Optional[List[str]] = Field(
        None, description="Folders and files to leave out, kept for every later re-index; none given keeps the stored ones")


class IndexResponse(BaseModel):
    """Response from indexing operation"""
    project_id: int
    project_name: str
    total_files: int
    total_symbols: int
    duration_seconds: float
    status: str


class SearchResponse(BaseModel):
    """Response from search operations"""
    project: str
    query: str
    count: int
    results: List[dict]
    execution_time_ms: float
    prompt_block: Optional[str] = None


class ProjectResponse(BaseModel):
    """Project metadata response"""
    id: int
    name: str
    source_type: str
    source_url: Optional[str]
    branch: Optional[str]
    language: Optional[str]
    total_files: int
    total_symbols: int
    total_relationships: int
    last_indexed: Optional[str]
    index_duration_seconds: Optional[float]
    status: str
    auto_reindex: bool
    created_at: Optional[str]


# Helper functions
def get_openai_key() -> str:
    """
    Lazy load OpenAI API key from credentials or environment.
    
    Note: CodeGraph currently uses OpenAI embeddings API directly.
    Future: Will support multiple embedding providers via LLM service settings.
    """
    try:
        from core.llm import install_credentials
        # Try to get from LLM service settings first
        from core.llm.manager import get_provider_and_model_from_settings, get_credential_data

        provider, _ = get_provider_and_model_from_settings("codegraph")
        cred_data = get_credential_data(provider, service_name="codegraph")
        api_key = cred_data.get("api_key")

        if api_key:
            return api_key

        # Then the install's own stored OpenAI key (install_credentials), then the env key
        stored = install_credentials.install_key(OPENAI_PROVIDER)
        return stored[1] if stored else (config.OPENAI_API_KEY or "")
    except Exception:
        return config.OPENAI_API_KEY or ""


def get_codegraph_service(db: Session = Depends(get_db)) -> CodeGraphService:
    """
    Get CodeGraph service instance.
    
    Uses LLM service settings to determine API key source.
    Future: Will support multiple embedding providers based on codegraph.provider setting.
    """
    return CodeGraphService(db)


def _callers_scope() -> Optional[Dict[str, Any]]:
    """A copy of the request's scope, for background work that is still the caller's own. The request drops its
    caller from its scope when it ends, and an audit row written after that would name nobody."""
    scope = http_scope_var.get()
    return {**scope} if scope is not None else None


# Endpoints
@router.post("/index/github", response_model=IndexResponse, dependencies=[Depends(require_workspace_permission("knowledge:create"))])
async def index_github_repository(
    request: IndexGitHubRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    service: CodeGraphService = Depends(get_codegraph_service)
):
    """
    Index a GitHub repository
    
    **Example:**
    ```json
    {
        "project_name": "automatos-ai",
        "github_url": "https://github.com/AutomatosAI/automatos-ai.git",
        "branch": "main",
        "exclude_patterns": ["tests", "docs"]
    }
    ```
    
    **What it does:**
    - Clones the repository (shallow clone for speed)
    - Parses Python and TypeScript/JavaScript files
    - Extracts functions, classes, and symbols
    - Generates semantic embeddings
    - Stores in database for search
    """
    refusal = repository_refusal(request.github_url, request.branch)
    if refusal:  # checked before the project row is stored
        raise HTTPException(status_code=400, detail=refusal)

    # PRD-70 FIX-07: Rate limit git clone operations per workspace
    ws_id = str(getattr(ctx, "workspace_id", "global"))
    await check_rate_limit(ws_id, "git_clone")

    try:
        # Store a new project, or an existing one's status, at once so the UI can track it. What an existing
        # project is indexed from changes with its map, when the run has succeeded
        from core.database.database import SessionLocal
        existing = service.db.execute(
            text("SELECT id, status FROM codegraph_projects WHERE name = :name AND workspace_id = :ws LIMIT 1"),
            {"name": request.project_name, "ws": str(ctx.workspace_id)}
        ).fetchone()

        # Guard: reject if already indexing (prevents duplicate background tasks)
        if existing and existing.status == 'indexing':
            return {
                "project_id": existing.id,
                "project_name": request.project_name,
                "total_files": 0,
                "total_symbols": 0,
                "duration_seconds": 0.0,
                "status": "indexing",
            }

        if existing:
            project_id = existing.id
            service.db.execute(
                text("UPDATE codegraph_projects SET status = 'indexing', updated_at = NOW() WHERE id = :id"),
                {"id": project_id}
            )
        else:
            row = service.db.execute(
                text("""
                    INSERT INTO codegraph_projects (name, source_type, source_url, branch, status, exclude_patterns, workspace_id, created_at, updated_at)
                    VALUES (:name, 'github', :url, :branch, 'indexing', CAST(:excludes AS text[]), :ws, NOW(), NOW())
                    RETURNING id
                """),
                {"name": request.project_name, "url": request.github_url, "branch": request.branch,
                 "excludes": request.exclude_patterns or [], "ws": str(ctx.workspace_id)}
            ).fetchone()
            project_id = row[0] if row else 0
            record_new(service.db, "codegraph_projects", id=project_id)
        service.db.commit()

        # Capture request params for background task
        req_project_name = request.project_name
        req_github_url = request.github_url
        req_branch = request.branch
        req_auth_token = request.auth_token
        req_exclude_patterns = request.exclude_patterns
        req_workspace_id = ctx.workspace_id
        callers_scope = _callers_scope()

        # Store background tasks to prevent garbage collection
        background_tasks: set = getattr(router, '_background_tasks', set())
        if not hasattr(router, '_background_tasks'):
            router._background_tasks = background_tasks

        async def run_indexing():
            http_scope_var.set(callers_scope)  # in this task alone: the settings it stores are the caller's change
            logger.info(f"[CodeGraph] Background indexing started for {req_project_name}")
            db = SessionLocal()
            try:
                bg_service = CodeGraphService(db)
                result = await bg_service.index_github_project(
                    project_name=req_project_name,
                    github_url=req_github_url,
                    branch=req_branch,
                    auth_token=req_auth_token,
                    exclude_patterns=req_exclude_patterns,
                    workspace_id=req_workspace_id,
                )
                logger.info(
                    f"[CodeGraph] Indexing complete: {req_project_name} — "
                    f"{result.get('total_files', 0)} files, {result.get('total_symbols', 0)} symbols"
                )
            except Exception as e:
                logger.exception(f"[CodeGraph] Background indexing FAILED for {req_project_name}: {e}")
                try:
                    db.execute(
                        text("UPDATE codegraph_projects SET status = 'failed', updated_at = NOW() "
                             "WHERE id = :id AND status = 'indexing'"),
                        {"id": project_id}
                    )
                    db.commit()
                except Exception:
                    pass
            finally:
                db.close()
                background_tasks.discard(task)

        task = asyncio.create_task(run_indexing())
        background_tasks.add(task)

        # Return immediately — indexing runs in background
        return {
            "project_id": project_id,
            "project_name": request.project_name,
            "total_files": 0,
            "total_symbols": 0,
            "duration_seconds": 0.0,
            "status": "indexing",
        }

    except ValueError as e:
        logger.error(f"Validation error indexing GitHub repository: {e}", exc_info=True)
        raise HTTPException(status_code=400, detail="Invalid repository indexing parameters")
    except Exception as e:
        logger.error(f"Error indexing GitHub repository: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/search/symbols", response_model=SearchResponse)
async def search_symbols(
    project: str = Query(..., description="Project name"),
    q: str = Query(..., description="Search query"),
    symbol_type: Optional[str] = Query(None, description="Filter by symbol type (function, class, etc.)"),
    limit: int = Query(10, ge=1, le=50, description="Maximum results"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    service: CodeGraphService = Depends(get_codegraph_service)
):
    """
    Search for code symbols by name (exact/fuzzy matching)
    
    **Example:**
    ```
    GET /api/code-graph/search/symbols?project=automatos-ai&q=authenticate&limit=5
    ```
    
    **Search types:**
    - Exact match: `authenticate_user` finds `authenticate_user()`
    - Fuzzy match: `auth` finds `authenticate_user()`, `AuthService`, etc.
    - Qualified: `api.auth` finds symbols in `api/auth.py`
    """
    try:
        results = await service.search_symbols(
            project_name=project,
            query=q,
            symbol_type=symbol_type,
            limit=limit,
            workspace_id=ctx.workspace_id
        )
        
        return SearchResponse(**results, prompt_block=None)
        
    except ValueError as e:
        logger.error(f"Symbol search resource not found: {e}", exc_info=True)
        raise HTTPException(status_code=404, detail="Project or symbol not found")
    except Exception as e:
        logger.error(f"Error searching symbols: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/search/semantic", response_model=SearchResponse)
async def search_semantic(
    project: str = Query(..., description="Project name"),
    q: str = Query(..., description="Semantic search query"),
    limit: int = Query(10, ge=1, le=50, description="Maximum results"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    service: CodeGraphService = Depends(get_codegraph_service)
):
    """
    Semantic search using vector similarity
    
    **Example:**
    ```
    GET /api/code-graph/search/semantic?project=automatos-ai&q=user authentication flow
    ```
    
    **How it works:**
    - Converts your query to a vector embedding
    - Finds code with similar semantic meaning
    - Returns ranked results with relevance scores
    
    **Use cases:**
    - "How do I validate user input?" → finds validation functions
    - "Database connection setup" → finds DB initialization code
    - "Error handling patterns" → finds try/catch blocks
    """
    try:
        results = await service.semantic_search(
            project_name=project,
            query=q,
            limit=limit,
            workspace_id=ctx.workspace_id
        )
        
        return SearchResponse(**results)
        
    except ValueError as e:
        logger.error(f"Semantic search resource not found: {e}", exc_info=True)
        raise HTTPException(status_code=404, detail="Project not found for semantic search")
    except Exception as e:
        logger.error(f"Error performing semantic search: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/projects", response_model=List[ProjectResponse])
async def get_item(
    ctx: RequestContext = Depends(get_request_context_hybrid), 
    service: CodeGraphService = Depends(get_codegraph_service)
):
    """
    List all indexed projects
    
    Returns metadata for all projects including:
    - Indexing statistics
    - File and symbol counts
    - Last indexed timestamp
    - Project status
    """
    try:
        projects = service.list_projects(workspace_id=ctx.workspace_id)
        return [ProjectResponse(**p) for p in projects]
        
    except Exception as e:
        logger.error(f"Error listing projects: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/projects/{project_id}", response_model=ProjectResponse)
async def get_project(
    project_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    service: CodeGraphService = Depends(get_codegraph_service)
):
    """Get project details by ID"""
    try:
        projects = service.list_projects(workspace_id=ctx.workspace_id)
        project = next((p for p in projects if p["id"] == project_id), None)
        
        if not project:
            raise HTTPException(status_code=404, detail=f"Project {project_id} not found")
        
        return ProjectResponse(**project)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting project: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.delete("/projects/{project_id}", dependencies=[Depends(require_workspace_permission("knowledge:delete"))])
def delete_project(
    project_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    service: CodeGraphService = Depends(get_codegraph_service)
):
    """
    Delete a project and all associated data
    
    **Warning:** This permanently deletes:
    - All symbols and code snippets
    - All relationships and call graphs
    - All search history
    - File metadata
    
    This action cannot be undone.
    """
    try:
        result = service.delete_project(project_id, workspace_id=ctx.workspace_id)
        return result
        
    except ValueError as e:
        logger.error(f"Project not found for deletion: {e}", exc_info=True)
        raise HTTPException(status_code=404, detail="Project not found")
    except Exception as e:
        logger.error(f"Error deleting project: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/projects/{project_id}/reindex", dependencies=[Depends(require_workspace_permission("knowledge:update"))])
@records("code_project:reindex_started", "code_project", id="project_id")
async def reindex_project(
    project_id: int,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    service: CodeGraphService = Depends(get_codegraph_service)
):
    """
    Re-index an existing project (runs in background)
    
    **Use cases:**
    - Code has been updated
    - Need to refresh embeddings
    - Fix indexing errors
    
    **Note:** Returns immediately, indexing runs in background. The existing data is replaced only when
    the whole run has succeeded; until then, and when it fails, it stays as it is.
    """
    try:
        # Get project details
        projects = service.list_projects(workspace_id=ctx.workspace_id)
        project = next((p for p in projects if p["id"] == project_id), None)
        
        if not project:
            raise HTTPException(status_code=404, detail=f"Project {project_id} not found")
        
        if project["source_type"] != "github":
            raise HTTPException(
                status_code=400,
                detail="Re-indexing only supported for GitHub projects"
            )
        
        # Store project details for background task
        project_name = project["name"]
        github_url = project["source_url"]
        branch = project["branch"] or DEFAULT_BRANCH
        
        service.db.execute(
            text("UPDATE codegraph_projects SET status = 'indexing', updated_at = NOW() WHERE id = :id"),
            {"id": project_id}
        )
        service.db.commit()
        logger.info(f"[CodeGraph] Starting full re-index of project {project_id}")
        
        # Store background tasks to prevent garbage collection
        background_tasks: set = getattr(router, '_background_tasks', set())
        if not hasattr(router, '_background_tasks'):
            router._background_tasks = background_tasks
        
        async def run_indexing():
            from core.database.database import SessionLocal
            db = SessionLocal()
            try:
                bg_service = CodeGraphService(db)
                await bg_service.index_github_project(
                    project_name=project_name,
                    github_url=github_url,
                    branch=branch,
                    workspace_id=ctx.workspace_id,
                    # every file again: skipping the unchanged ones would leave out what a newer parser finds
                    replace_all=True,
                )
            except Exception as e:
                logger.exception(f"Background indexing failed for project {project_id}: {e}")
                try:
                    db.execute(
                        text("UPDATE codegraph_projects SET status = 'failed', updated_at = NOW() "
                             "WHERE id = :id AND status = 'indexing'"),
                        {"id": project_id}
                    )
                    db.commit()
                except Exception as update_error:
                    logger.exception(f"Failed to update project status: {update_error}")
            finally:
                db.close()
                background_tasks.discard(task)
        
        task = asyncio.create_task(run_indexing())
        background_tasks.add(task)
        
        return {
            "message": "Re-indexing started in background",
            "project_id": project_id,
            "status": "indexing"
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error starting re-indexing: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


class AutoReindexRequest(BaseModel):
    """Toggle push-driven auto-reindex for a project (PRD-183 S4, F022)."""
    enabled: bool


@router.patch("/projects/{project_id}/auto-reindex", dependencies=[Depends(require_workspace_permission("knowledge:update"))])
async def set_project_auto_reindex(
    project_id: int,
    request: AutoReindexRequest,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    service: CodeGraphService = Depends(get_codegraph_service),
):
    """Enable/disable push-driven auto-reindex for a project (PRD-183 S4, F022).

    The GitHub push webhook only reindexes projects whose ``auto_reindex`` is
    on. This is the setter that flag never had — without it the webhook could
    never match a project. Workspace-scoped: only the owning tenant can flip it.
    """
    result = service.set_auto_reindex(
        project_id, request.enabled, workspace_id=str(ctx.workspace_id)
    )
    if not result.get("success"):
        raise HTTPException(status_code=404, detail=result.get("error", "Project not found"))
    return result


@router.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "codegraph",
        "openai_configured": bool(get_openai_key())
    }


@router.get("/call-graph")
async def get_call_graph_api(
    project: str = Query(..., description="Project name"),
    symbol: str = Query(..., description="Qualified name of the root symbol"),
    depth: int = Query(1, ge=1, le=5, description="Depth of the call graph traversal"),
    direction: str = Query("outgoing", description="Traversal direction: 'outgoing', 'incoming', 'both'"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db)
):
    """
    Retrieve the call graph or dependency tree for a given symbol.
    Returns nodes and edges for visualization of code relationships.
    
    Example: /api/code-graph/call-graph?project=Automatos-ai&symbol=AgentFactory&depth=2
    """
    try:
        codegraph_service = CodeGraphService(db)
        call_graph = await codegraph_service.get_call_graph(project, symbol, depth, direction, workspace_id=ctx.workspace_id)
        return call_graph
    except ValueError as e:
        logger.error(f"Call graph resource not found: {e}", exc_info=True)
        raise HTTPException(status_code=404, detail="Symbol or project not found for call graph")
    except Exception as e:
        logger.error(f"Call graph error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error")


# ── PRD-62: Architecture Analysis (US-012) ─────────────────────────

@router.get("/projects/{project_id}/architecture")
async def get_architecture_analysis(
    project_id: int,
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """
    Get architecture analysis: Louvain module clusters, coupling metrics,
    hotspots, and circular dependencies.
    """
    try:
        from modules.codegraph.analysis import ArchitectureAnalyzer
        analyzer = ArchitectureAnalyzer(db)
        report = await analyzer.analyze(
            project_id=project_id,
            workspace_id=ctx.workspace_id,
        )
        return {
            "project_id": report.project_id,
            "project_name": report.project_name,
            "communities": report.communities,
            "metrics": report.metrics,
            "hotspots": report.hotspots,
            "cycles": report.cycles,
            "total_nodes": report.total_nodes,
            "total_edges": report.total_edges,
            "modularity_score": report.modularity_score,
        }
    except ValueError as e:
        logger.error(f"Architecture analysis resource not found: {e}", exc_info=True)
        raise HTTPException(status_code=404, detail="Project not found for architecture analysis")
    except Exception as e:
        logger.error(f"Architecture analysis error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


# ── PRD-62: Natural Language Code Queries (US-015) ──────────────────

class CodeQuestionRequest(BaseModel):
    """Request to ask a natural language question about code."""
    question: str = Field(..., min_length=1, description="Natural language question about the codebase")


@router.post("/projects/{project_id}/ask", dependencies=[Depends(require_workspace_permission("knowledge:read"))])
async def ask_code_question(
    project_id: int,
    body: CodeQuestionRequest,
    db: Session = Depends(get_db),
    ctx: RequestContext = Depends(get_request_context_hybrid),
):
    """
    Ask a natural language question about the codebase.
    Examples: "What functions call authenticate?", "Show me all API endpoints"
    """
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    try:
        from modules.codegraph.search import NLCodeSearch
        nl_search = NLCodeSearch(db)
        result = await nl_search.query(
            question=body.question,
            project_id=project_id,
            workspace_id=ctx.workspace_id,
        )
        return result
    except ValueError as e:
        logger.error(f"NL code query resource not found: {e}", exc_info=True)
        raise HTTPException(status_code=404, detail="Project not found for code question")
    except Exception as e:
        logger.error(f"NL code query error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


# ---------------------------------------------------------------------------
# PRD-165 S4: GitHub push webhook -> incremental reindex (honours auto_reindex)
# ---------------------------------------------------------------------------

def _norm_repo(url: Optional[str]) -> str:
    """Normalise a repo URL for loose matching (scheme / .git / trailing slash)."""
    if not url:
        return ""
    u = url.strip().lower()
    for prefix in ("https://", "http://", "git://", "ssh://", "git@"):
        if u.startswith(prefix):
            u = u[len(prefix):]
    u = u.replace("github.com:", "github.com/")
    if u.endswith(".git"):
        u = u[:-4]
    return u.rstrip("/")


def _push_targets(rows: Sequence[Any], repositories: Set[str], ref: Optional[str]) -> List[Any]:
    """The projects a push re-indexes: auto_reindex on, from one of ``repositories``, indexed from the
    branch pushed to. A delivery that names no ref counts for every branch."""
    return [
        row for row in rows
        if row.auto_reindex and _norm_repo(row.source_url) in repositories
        and (ref is None or ref == f"refs/heads/{row.branch or DEFAULT_BRANCH}")
    ]


@router.post("/webhook/github")
async def github_push_webhook(
    request: Request,
    x_hub_signature_256: str = Header(default=""),
    x_github_event: str = Header(default=""),
):
    """GitHub push webhook → reindex the projects that have auto_reindex on and follow the pushed branch.

    Signature-verified with GITHUB_WEBHOOK_SECRET as ``POST /api/github/webhook`` is
    (``require_github_signature``): with no secret configured every delivery is refused.
    Returns immediately; each reindex runs in the background (PRD-165 S4 / Q33).
    """
    body = await request.body()

    require_github_signature(body, x_hub_signature_256)

    if x_github_event and x_github_event != "push":
        return {"success": True, "ignored_event": x_github_event}

    try:
        payload = json.loads(body or b"{}")
    except (json.JSONDecodeError, ValueError):
        raise HTTPException(status_code=400, detail="Invalid JSON payload")

    repo = payload.get("repository") or {}
    candidates = {
        _norm_repo(repo.get("clone_url")),
        _norm_repo(repo.get("html_url")),
        _norm_repo(repo.get("git_url")),
        _norm_repo(repo.get("ssh_url")),
    }
    candidates.discard("")
    if not candidates:
        return {"success": True, "reindexed": [], "reason": "no repository url in payload"}

    from core.database.database import SessionLocal
    db = SessionLocal()
    try:
        rows = db.execute(text(
            "SELECT id, name, source_url, branch, workspace_id, auto_reindex "
            "FROM codegraph_projects WHERE source_type = 'github'"
        )).fetchall()
    finally:
        db.close()

    targets = _push_targets(rows, candidates, payload.get("ref"))
    if not targets:
        return {"success": True, "reindexed": [], "reason": "no matching auto_reindex project"}

    background_tasks: set = getattr(router, "_background_tasks", set())
    if not hasattr(router, "_background_tasks"):
        router._background_tasks = background_tasks

    async def _reindex(name: str, url: str, branch: Optional[str], wsid: str):
        from core.database.database import SessionLocal as _SL
        d = _SL()
        try:
            await CodeGraphService(d).index_github_project(
                project_name=name, github_url=url, branch=branch or DEFAULT_BRANCH, workspace_id=wsid,
            )
        except Exception:
            logger.exception("webhook reindex failed for %s", name)
        finally:
            d.close()

    reindexed = []
    for r in targets:
        task = asyncio.create_task(_reindex(r.name, r.source_url, r.branch, str(r.workspace_id)))
        background_tasks.add(task)
        task.add_done_callback(background_tasks.discard)
        reindexed.append(r.name)

    return {"success": True, "reindexed": reindexed, "count": len(reindexed)}
