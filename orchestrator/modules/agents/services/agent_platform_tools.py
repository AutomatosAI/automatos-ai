"""
Agent Platform Tools - Enable agents to use Automatos platform capabilities
===========================================================================

Gives agents access to:
1. RAG Service - Search knowledge base
2. Semantic Search - Find similar content
3. CodeGraph - Query codebase structure

NO web search - keep it within platform knowledge bases.

Uses ToolResultFormatter for consistent result formatting across all tools.
"""

import asyncio
import functools
import logging
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from sqlalchemy import text
from sqlalchemy.orm import Session

from modules.rag import RAGService
from modules.codegraph import CodeGraphService
from config import config
from services.contested_facts import PLACE_KEY
from services.past_work_schemas import chat_search_takes_a_scope  # F305 (night 9)
from services.deliverable_tag_schemas import chat_document_takes_tags  # 7 Oct

logger = logging.getLogger(__name__)

# The two names of the document search.
_DOCUMENT_SEARCH_TOOLS = ("search_knowledge", "semantic_search")

_DOCUMENT_NAMES_SQL = text(
    "SELECT id, filename, file_path, source_type FROM documents "
    "WHERE id = ANY(:ids) AND workspace_id = CAST(:workspace_id AS uuid)"
)
# Only the relationships between the symbols found: ranking uses no other.
_RELATIONSHIPS_BETWEEN_SQL = text("""
    SELECT from_symbol_id, to_symbol_id, relationship_type
    FROM codegraph_relationships
    WHERE project_id = :pid AND relationship_type != 'external_reference'
      AND from_symbol_id = ANY(:ids) AND to_symbol_id = ANY(:ids)
""")


def _document_id(chunk: Dict[str, Any]) -> Optional[int]:
    """The id of the ``documents`` row a passage came from (S3 Vectors calls it
    ``external_file_id``), or None when it names none."""
    metadata = chunk.get("metadata") or {}
    doc_id = chunk.get("document_id") or metadata.get("external_file_id") or metadata.get("document_id")
    try:
        return int(doc_id) if doc_id else None
    except (ValueError, TypeError):
        return None


def _as_result(place: int, chunk: Dict[str, Any], documents: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
    """A passage as ``ToolResultFormatter.format_documents`` reads it, under its document's real
    name: S3 Vectors stores the temporary one the file was read from. Its metadata says its
    place in the search's order, which ``similarity`` does not show once passages are reranked."""
    doc_id = _document_id(chunk)
    return {
        "content": chunk.get("content", ""),
        "source": documents.get(doc_id, {}).get("filename") or chunk.get("source_file", "knowledge-base"),
        "document_id": doc_id,
        "similarity": float(chunk.get("similarity", 0.0)),
        "metadata": {**(chunk.get("metadata") or {}), PLACE_KEY: place},
    }


def _routes_generate_document(execute_tool: Callable[..., Awaitable[Dict[str, Any]]]):
    """Send generate_document to its own handler, which reads its arguments at the boundary.

    F298 (night 8): the tool's code sat inside execute_tool, whose blanket except
    put "'str' object has no attribute 'get'" on #0249's card when the model sent
    ``data`` as text. modules/tools/execution/generate_document_tool.py now reads
    the arguments and answers every failure in plain words.
    """
    @functools.wraps(execute_tool)
    async def route(self, tool_name: str, parameters: Dict[str, Any], agent_id: int, card_id: Optional[int] = None) -> Dict[str, Any]:
        if tool_name != "generate_document":
            return await execute_tool(self, tool_name, parameters, agent_id)
        # Imported here: modules.tools imports this module (UnifiedToolExecutor).
        from modules.tools.execution.generate_document_tool import run_generate_document

        return await run_generate_document(self.db, parameters, agent_id, card_id=card_id)  # F341: the card's Deliverable

    return route


class AgentPlatformTools:
    """
    Provides platform research tools to agents during execution.
    Restricted to internal knowledge bases only.
    """
    
    def __init__(self, db_session: Session):
        self.db = db_session
        self.logger = logger

    @functools.cached_property
    def rag_service(self) -> RAGService:
        """Built on the first document search: most turns that hold these tools make none."""
        return RAGService()

    @functools.cached_property
    def code_graph(self) -> CodeGraphService:
        """Built on the first question about code."""
        return CodeGraphService(self.db)

    def _agent_scope(self, agent_id: int) -> Tuple[Optional[str], Optional[str]]:
        """The agent's workspace and team. (None, None) when they cannot be read: a search
        without a workspace finds nothing."""
        from core.models import Agent as AgentModel

        try:
            agent = self.db.query(AgentModel).filter(AgentModel.id == agent_id).first()
        except Exception:  # noqa: BLE001 — logged; the search then finds nothing
            self.logger.exception("The workspace of agent %s could not be read", agent_id)
            return None, None
        workspace_id = getattr(agent, "workspace_id", None)
        return (str(workspace_id) if workspace_id else None), getattr(agent, "team", None)

    def _document_names(self, chunks: List[Dict[str, Any]], workspace_id: Optional[str]) -> Dict[int, Dict[str, Any]]:
        """``{document id: its filename and source type}`` for the documents the passages came from."""
        ids = sorted({doc_id for doc_id in map(_document_id, chunks) if doc_id is not None})
        if not ids:
            return {}
        try:
            rows = self.db.execute(_DOCUMENT_NAMES_SQL, {"ids": ids, "workspace_id": workspace_id}).fetchall()
        except Exception:  # noqa: BLE001 — logged; the passages keep the names they carry
            self.logger.exception("The names of the documents found could not be read")
            return {}
        return {row[0]: {"filename": row[1], "source_type": row[3]} for row in rows}

    async def _note_payoff(self, workspace_id: Optional[str], documents: Dict[int, Dict[str, Any]]) -> None:
        """F188 (night 6): the owner's own documents answering is onboarding's payoff; a
        workspace at boom moves on (its own session, off the loop)."""
        from core.security.surface import widget_turn

        if not workspace_id or widget_turn():
            return
        if any(document["source_type"] != "agent_output" for document in documents.values()):
            from services.onboarding_state import note_payoff

            await asyncio.to_thread(note_payoff, workspace_id, "its own documents answered a question")

    async def _search_documents(self, tool_name: str, parameters: Dict[str, Any], agent_id: int) -> Dict[str, Any]:
        """search_knowledge and semantic_search: the passages the agent's workspace and team may read."""
        from core.team_access import retrieval_team
        from modules.tools.formatting.result_formatter import ToolResultFormatter

        limit = parameters.get("limit", 5)
        workspace_id, agent_team = self._agent_scope(agent_id)
        found = await self.rag_service.retrieve_context(
            query=parameters.get("query", ""),
            top_k=limit,
            workspace_id=workspace_id,
            team=retrieval_team(agent_team),  # F155: a widget key's lock wins
        )
        documents = self._document_names(found.chunks, workspace_id)
        if tool_name == "search_knowledge":
            await self._note_payoff(workspace_id, documents)
        formatted = ToolResultFormatter.format_documents(
            [_as_result(place, chunk, documents) for place, chunk in enumerate(found.chunks[:limit])])
        self.logger.debug("%s returned %d results", tool_name, len(formatted))
        # Nothing found is still a success.
        return ToolResultFormatter.standardize_result({"success": True, "results": formatted}, tool_name)

    def _by_importance(self, results: List[Dict[str, Any]], project_name: str,
                       workspace_id: Optional[str]) -> List[Dict[str, Any]]:
        """PRD-62: the symbols found, the structurally important ones first (PageRank over the
        relationships between them). As they were found when the ranking fails."""
        try:
            from modules.codegraph.ranking import PageRankRanker

            project = self.db.execute(
                text("SELECT id FROM codegraph_projects WHERE name = :n AND workspace_id = :w"),
                {"n": project_name, "w": workspace_id},
            ).fetchone()
            if not project:
                return results
            ids = [symbol["id"] for symbol in results if symbol.get("id") is not None]
            rows = self.db.execute(_RELATIONSHIPS_BETWEEN_SQL, {"pid": project.id, "ids": ids}).fetchall() if ids else []
            relationships = [
                {"from_symbol_id": row.from_symbol_id, "to_symbol_id": row.to_symbol_id,
                 "relationship_type": row.relationship_type}
                for row in rows
            ]
            return PageRankRanker().rank_symbols(results, relationships, token_budget=2048)
        except Exception:  # noqa: BLE001 — logged; the search's own order stands
            self.logger.exception("Ranking the symbols found by importance failed; their order stands")
            return results

    @chat_search_takes_a_scope  # F305: search_knowledge's scope 'past_work'
    @chat_document_takes_tags  # 7 Oct: generate_document's tags for its Deliverable
    def get_available_tools(self) -> List[Dict[str, Any]]:
        """Get list of available tools for function calling"""
        from core.models.core import DOCUMENT_TEMPLATE_FORMATS
        from modules.tools.registry.tool_registry import (
            GENERATE_DOCUMENT_DESCRIPTION,
            GENERATE_DOCUMENT_FORMAT_DESCRIPTION,
        )

        return [
            {
                "name": "search_knowledge",
                "description": "Search the Automatos knowledge base for documentation, guides, and information about the platform",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Search query - describe what you want to find"
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Maximum number of results (default: 5)",
                            "default": 5
                        }
                    },
                    "required": ["query"]
                }
            },
            {
                "name": "semantic_search",
                "description": "Find semantically similar content across all platform documents",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Concept or topic to find similar content for"
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Maximum results (default: 5)",
                            "default": 5
                        }
                    },
                    "required": ["query"]
                }
            },
            {
                "name": "search_codebase",
                "description": "Search indexed codebase for symbols (functions, classes, methods) by name or semantic similarity. Results are ranked by structural importance (PageRank).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Search query — symbol name or natural language description"
                        },
                        "project_name": {
                            "type": "string",
                            "description": "CodeGraph project name to search in"
                        },
                        "search_type": {
                            "type": "string",
                            "enum": ["fuzzy", "semantic"],
                            "default": "fuzzy",
                            "description": "Search type: fuzzy (name matching) or semantic (meaning-based)"
                        },
                        "symbol_type": {
                            "type": "string",
                            "enum": ["function", "class", "method", "interface", "all"],
                            "default": "all",
                            "description": "Filter by symbol type"
                        },
                        "file_type": {
                            "type": "string",
                            "description": "Filter by file extension (e.g., 'py', 'ts', 'js')"
                        },
                        "limit": {
                            "type": "integer",
                            "default": 10,
                            "description": "Max results to return"
                        }
                    },
                    "required": ["query"]
                }
            },
            {
                "name": "get_call_graph",
                "description": "Get the call graph for a symbol, showing what it calls and what calls it.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "symbol": {
                            "type": "string",
                            "description": "Symbol name to get call graph for"
                        },
                        "project_name": {
                            "type": "string",
                            "description": "CodeGraph project name"
                        },
                        "depth": {
                            "type": "integer",
                            "default": 2,
                            "description": "How many levels deep to traverse (max 5)"
                        },
                        "direction": {
                            "type": "string",
                            "enum": ["outgoing", "incoming", "both"],
                            "default": "both",
                            "description": "Direction to traverse"
                        }
                    },
                    "required": ["symbol", "project_name"]
                }
            },
            {
                "name": "analyze_architecture",
                "description": "Get high-level architecture overview of an indexed codebase: modules, key classes, dependency patterns, top-referenced symbols.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "project_name": {
                            "type": "string",
                            "description": "CodeGraph project name"
                        },
                        "focus_path": {
                            "type": "string",
                            "description": "Optional directory path to focus analysis on"
                        }
                    },
                    "required": ["project_name"]
                }
            },
            {
                "name": "find_dependencies",
                "description": "Find all symbols that depend on a given symbol, or that a symbol depends on.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "symbol": {
                            "type": "string",
                            "description": "Symbol name to find dependencies for"
                        },
                        "project_name": {
                            "type": "string",
                            "description": "CodeGraph project name"
                        },
                        "direction": {
                            "type": "string",
                            "enum": ["dependents", "dependencies", "both"],
                            "default": "both",
                            "description": "dependents = who uses this, dependencies = what this uses"
                        }
                    },
                    "required": ["symbol", "project_name"]
                }
            },

            {
                "name": "generate_document",
                "description": GENERATE_DOCUMENT_DESCRIPTION,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": {
                            "type": "string",
                            "description": "Document title"
                        },
                        "format": {
                            "type": "string",
                            "enum": list(DOCUMENT_TEMPLATE_FORMATS),
                            "description": GENERATE_DOCUMENT_FORMAT_DESCRIPTION,
                        },
                        "template_name": {
                            "type": "string",
                            "description": "Template to use (e.g. 'Basic Report', 'Invoice', 'Branded Letter'). Omit for auto-selection."
                        },
                        "template_id": {
                            "type": "string",
                            "description": "UUID of a specific template to fill (from platform_list_templates). Takes precedence over template_name."
                        },
                        "data": {
                            "type": "object",
                            "description": "Data to populate the template. For block templates, supply the data.* fields the template references (see platform_get_template_schema). For a social template, supply its variables by name (platform_get_template_schema lists them); one left out takes its default."
                        }
                    },
                    "required": ["title", "format", "data"]
                }
            },
        ]

    @_routes_generate_document
    async def execute_tool(
        self,
        tool_name: str,
        parameters: Dict[str, Any],
        agent_id: int
    ) -> Dict[str, Any]:
        """
        Execute a platform tool on behalf of an agent.
        
        Args:
            tool_name: Name of the tool to execute
            parameters: Tool parameters
            agent_id: ID of the requesting agent
            
        Returns:
            Tool execution results
        """
        # Import once at function start to avoid UnboundLocalError when exceptions happen
        from modules.tools.formatting.result_formatter import ToolResultFormatter

        self.logger.info(f"🔧 Agent {agent_id} calling tool: {tool_name}")
        self.logger.debug(f"  Parameters: {parameters}")
        
        try:
            if tool_name in _DOCUMENT_SEARCH_TOOLS:
                return await self._search_documents(tool_name, parameters, agent_id)

            elif tool_name == "search_codebase":
                query = parameters.get("query", "")
                file_type = parameters.get("file_type")
                project_name = parameters.get("project_name")
                search_type = (parameters.get("search_type") or "fuzzy").lower()
                symbol_type = parameters.get("symbol_type")
                if symbol_type == "all":
                    symbol_type = None
                limit = parameters.get("limit", 10)
                # fetch headroom for PageRank re-ranking, then cap at requested limit
                fetch_limit = max(limit, 20)

                # Resolve workspace_id from agent (CodeGraph projects are workspace-scoped)
                workspace_id, _team = self._agent_scope(agent_id)

                # If project_name not provided, pick the most recently indexed project, an active one first: one
                # being indexed again, or whose last run failed, still has its map
                if not project_name and workspace_id:
                    try:
                        row = self.db.execute(
                            text(
                                """
                                SELECT name
                                FROM codegraph_projects
                                WHERE workspace_id = :workspace_id AND last_indexed IS NOT NULL
                                ORDER BY (status = 'active') DESC, last_indexed DESC, updated_at DESC NULLS LAST
                                LIMIT 1
                                """
                            ),
                            {"workspace_id": workspace_id},
                        ).fetchone()
                        if row and row[0]:
                            project_name = row[0]
                            self.logger.info(f"  📂 Resolved CodeGraph project: '{project_name}' for workspace {workspace_id}")
                        else:
                            self.logger.warning(f"  ⚠️ No indexed CodeGraph project found for workspace {workspace_id}")
                    except Exception as e:
                        self.logger.warning(f"  ⚠️ Failed to look up CodeGraph project: {e}", exc_info=True)
                        project_name = None

                # No hardcoded fallback — fail gracefully if no project found
                if not project_name:
                    return ToolResultFormatter.standardize_result(
                        {
                            "success": False,
                            "error": (
                                "No CodeGraph project found for this workspace. "
                                "Please index a codebase first via the CodeGraph UI, "
                                "or specify a project_name in your query."
                            ),
                        },
                        tool_name
                    )
                
                if not self.code_graph:
                    self.logger.warning(f"  ⚠️ CodeGraphService not available (missing API key)")
                    return ToolResultFormatter.standardize_result(
                        {"success": False, "error": "Codebase search unavailable - missing API key"},
                        tool_name
                    )
                
                self.logger.info(
                    f"  🔍 Searching codebase ({search_type}): '{query}' in project '{project_name}'"
                )
                try:
                    if search_type == "semantic":
                        # Route to the working pgvector path (was unreachable before).
                        result_dict = await self.code_graph.semantic_search(
                            project_name=project_name,
                            query=query,
                            limit=fetch_limit,
                            workspace_id=workspace_id,
                        )
                    else:
                        result_dict = await self.code_graph.search_symbols(
                            project_name=project_name,
                            query=query,
                            symbol_type=symbol_type,
                            limit=fetch_limit,
                            workspace_id=workspace_id,
                        )
                    # search returns a dict with 'results' key
                    results = result_dict.get("results", []) if isinstance(result_dict, dict) else []

                except Exception as e:
                    # Project might not exist or name mismatch - return helpful message
                    self.logger.warning(f"  ⚠️ CodeGraph search failed: {str(e)}")
                    return ToolResultFormatter.standardize_result(
                        {
                            "success": False,
                            "error": (
                                f"Codebase search unavailable - no indexed CodeGraph project found for this workspace "
                                f"(requested '{project_name}'). Please index the codebase first."
                            ),
                        },
                        tool_name
                    )
                
                results = self._by_importance(results, project_name, workspace_id)

                # Convert to raw format for formatter. No content-length filter:
                # the old <50-char gate hid short symbols (one-liners, signatures)
                # that are valid hits agents need to act on.
                raw_results = []
                for r in results:
                    raw_results.append({
                        "symbol_name": r.get("name", "Unknown"),
                        "file_path": r.get("file_path", "Unknown"),
                        "symbol_type": r.get("symbol_type", "symbol"),
                        "line_number": r.get("line_number", 0),
                        "code": r.get("code_snippet", ""),
                        "docstring": r.get("docstring", ""),
                        "signature": r.get("signature", ""),
                        "score": r.get("score", 0.8),
                        "importance_rank": r.get("importance_rank", 0.0),
                    })
                    if len(raw_results) >= limit:
                        break
                
                # Use unified formatter
                formatted = ToolResultFormatter.format_code(raw_results)
                
                self.logger.info(f"  ✅ Found {len(formatted)} code results")
                return ToolResultFormatter.standardize_result(
                    {"success": True, "results": formatted},
                    tool_name
                )
            
            elif tool_name == "get_call_graph":
                symbol = parameters.get("symbol", "")
                project_name = parameters.get("project_name", "")
                depth = min(parameters.get("depth", 2), 5)
                direction = parameters.get("direction", "both")

                workspace_id, _team = self._agent_scope(agent_id)
                self.logger.info(f"  Getting call graph for '{symbol}' in '{project_name}'")
                try:
                    result = await self.code_graph.get_call_graph(
                        project_name=project_name,
                        symbol=symbol,
                        depth=depth,
                        direction=direction,
                        workspace_id=workspace_id,
                    )
                    return ToolResultFormatter.standardize_result(
                        {"success": True, "results": [result]}, tool_name
                    )
                except Exception as e:
                    return ToolResultFormatter.standardize_result(
                        {"success": False, "error": str(e)}, tool_name
                    )

            elif tool_name == "analyze_architecture":
                project_name = parameters.get("project_name", "")
                focus_path = parameters.get("focus_path")

                workspace_id, _team = self._agent_scope(agent_id)
                self.logger.info(f"  Analyzing architecture of '{project_name}'")
                try:
                    # Look up project ID from name
                    row = self.db.execute(
                        text("SELECT id FROM codegraph_projects WHERE name = :n AND workspace_id = :w"),
                        {"n": project_name, "w": workspace_id}
                    ).fetchone()
                    if not row:
                        return ToolResultFormatter.standardize_result(
                            {"success": False, "error": f"Project '{project_name}' not found"}, tool_name
                        )
                    result = await self.code_graph.analyze_architecture(
                        project_id=row.id,
                        workspace_id=workspace_id,
                        focus_path=focus_path,
                    )
                    return ToolResultFormatter.standardize_result(
                        {"success": True, "results": [result]}, tool_name
                    )
                except Exception as e:
                    return ToolResultFormatter.standardize_result(
                        {"success": False, "error": str(e)}, tool_name
                    )

            elif tool_name == "find_dependencies":
                symbol = parameters.get("symbol", "")
                project_name = parameters.get("project_name", "")
                direction = parameters.get("direction", "both")

                workspace_id, _team = self._agent_scope(agent_id)
                self.logger.info(f"  Finding dependencies for '{symbol}' in '{project_name}'")
                try:
                    row = self.db.execute(
                        text("SELECT id FROM codegraph_projects WHERE name = :n AND workspace_id = :w"),
                        {"n": project_name, "w": workspace_id}
                    ).fetchone()
                    if not row:
                        return ToolResultFormatter.standardize_result(
                            {"success": False, "error": f"Project '{project_name}' not found"}, tool_name
                        )
                    result = await self.code_graph.find_dependencies(
                        project_id=row.id,
                        symbol_name=symbol,
                        direction=direction,
                        workspace_id=workspace_id,
                    )
                    return ToolResultFormatter.standardize_result(
                        {"success": True, "results": [result]}, tool_name
                    )
                except Exception as e:
                    return ToolResultFormatter.standardize_result(
                        {"success": False, "error": str(e)}, tool_name
                    )

            else:
                self.logger.error(f"  ❌ Unknown tool: {tool_name}")
                return ToolResultFormatter.standardize_result(
                    {"success": False, "error": f"Unknown tool: {tool_name}"},
                    tool_name
                )
                
        except Exception as e:
            self.logger.error(f"  ❌ Tool execution failed: {e}")
            return ToolResultFormatter.standardize_result(
                {"success": False, "error": str(e)},
                tool_name
            )
    
    def format_tool_results_for_prompt(
        self,
        tool_results: List[Dict[str, Any]]
    ) -> str:
        """
        Format tool results into a context section for agent prompt.
        Uses ToolResultFormatter for consistent formatting.
        
        Args:
            tool_results: Results from tool executions
            
        Returns:
            Formatted context string
        """
        if not tool_results:
            return ""

        # Lazy import to avoid circular dependency at module import time
        from modules.tools.formatting.result_formatter import ToolResultFormatter
        
        context_parts = ["## Research Results from Your Tool Calls:", ""]
        
        for idx, result in enumerate(tool_results, 1):
            tool_name = result.get("metadata", {}).get("tool") or result.get("tool", "Unknown")
            
            if not result.get("success"):
                context_parts.append(f"### Tool Call {idx}: {tool_name} - FAILED")
                context_parts.append(f"Error: {result.get('error', 'Unknown error')}")
                context_parts.append("")
                continue
            
            # Use unified formatter for LLM context
            llm_context = ToolResultFormatter.format_for_llm(result, tool_name, max_chars=1500)
            context_parts.append(f"### Tool Call {idx}:")
            context_parts.append(llm_context)
            context_parts.append("")
        
        context_parts.append("---")
        context_parts.append("")
        
        return "\n".join(context_parts)
    
    def create_tool_enabled_prompt(
        self,
        base_task: str,
        initial_context: Optional[str] = None
    ) -> str:
        """
        Create a prompt that enables tool use for research.
        
        Args:
            base_task: The task description
            initial_context: Optional initial context from RAG
            
        Returns:
            Tool-enabled prompt
        """
        
        tools = self.get_available_tools()
        
        prompt_parts = [
            f"# Task: {base_task}",
            "",
            "## Available Research Tools:",
            "",
            "You have access to these platform tools to help you research:",
            ""
        ]
        
        for tool in tools:
            prompt_parts.append(f"### `{tool['name']}`")
            prompt_parts.append(f"{tool['description']}")
            prompt_parts.append(f"Parameters: {', '.join(tool['parameters']['properties'].keys())}")
            prompt_parts.append("")
        
        prompt_parts.extend([
            "## How to Use Tools:",
            "",
            "Call tools using this JSON format:",
            '```',
            '{"action": "search_knowledge", "params": {"query": "your search query"}}',
            '```',
            "",
            "You can call multiple tools to gather comprehensive information.",
            ""
        ])
        
        if initial_context:
            prompt_parts.extend([
                "## Initial Context Provided:",
                "",
                initial_context,
                "",
                "Use the tools above to find additional information if needed.",
                ""
            ])
        
        prompt_parts.extend([
            "## Instructions:",
            "1. If you need more information, call the research tools",
            "2. Use the results to provide accurate, detailed responses",
            "3. Cite your sources (which tool and what you found)",
            "4. Do NOT say 'I don't have information' - use the tools to find it!",
            "",
            "Begin working on the task now."
        ])
        
        return "\n".join(prompt_parts)

