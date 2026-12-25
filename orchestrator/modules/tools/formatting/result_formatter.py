"""
Unified Tool Result Formatter
=============================

SINGLE SOURCE OF TRUTH for formatting tool results.
All services use this - NO MORE DUPLICATION.
"""

import json
import logging
from typing import Dict, List, Any, Optional

from modules.tools.formatting import board_page, document_brand_note, generated_document_summary, tickets_by_number
from modules.tools.formatting.approval_view import carries_the_approval_view
from modules.tools.formatting.card_digest import carries_the_question, params_digest
from modules.tools.formatting.dashboard_draft import hands_over_the_dashboard_draft, keeps_the_draft_from_the_model
from modules.tools.formatting.document_text import DOCUMENT_SEARCH_TOOLS
from modules.tools.partner.answer import reads_a_partner_answer_whole  # PRD-275
from modules.tools.telemetry.answer import reads_a_telemetry_answer_whole  # PRD-311 W3
from modules.tools.untrusted_output import fences_external_tool_output  # PRD-295 S0.3

logger = logging.getLogger(__name__)


class ToolResultFormatter:
    """
    Unified formatter for all tool results.
    Ensures consistent structure across chatbot, agents, and workflows.
    """
    
    @staticmethod
    def _clean_document_filename(filename: str) -> str:
        """Clean document filename by removing hash prefixes."""
        if not filename:
            return 'Document'
        # Remove path components
        filename = filename.split('/')[-1]
        # Check for hash prefix pattern (32-64 char hex string followed by underscore)
        if '_' in filename:
            parts = filename.split('_', 1)
            if len(parts) > 1:
                first_part = parts[0]
                # Check if it looks like a hash (hexadecimal, 32-64 chars)
                if 32 <= len(first_part) <= 64 and all(c in '0123456789abcdef' for c in first_part.lower()):
                    return parts[1]
        
        return filename
    
    @staticmethod
    def _extract_useful_content(content: str, max_chars: int = 800) -> str:
        """Extract useful content from document chunk."""
        if not content:
            return ''
        
        excerpt = content.strip()
        
        # Smart truncation at sentence/paragraph boundary
        if len(excerpt) > max_chars:
            truncated = excerpt[:max_chars]
            last_period = truncated.rfind('.')
            last_newline = truncated.rfind('\n\n')
            cut_point = max(last_period, last_newline)
            
            if cut_point > max_chars // 2:
                excerpt = truncated[:cut_point + 1].strip()
                if not excerpt.endswith('.'):
                    excerpt += '.'
            else:
                excerpt = truncated.strip()
            excerpt += '...'
        
        return excerpt
    
    @staticmethod
    def _detect_content_type(filename: str) -> str:
        """Detect content type from filename for proper rendering."""
        if not filename:
            return 'text'
        
        filename_lower = filename.lower()
        if filename_lower.endswith('.md'):
            return 'markdown'
        elif filename_lower.endswith('.pdf'):
            return 'pdf'
        elif filename_lower.endswith('.json'):
            return 'json'
        elif filename_lower.endswith(('.py', '.js', '.ts', '.tsx', '.jsx')):
            return 'code'
        elif filename_lower.endswith('.txt'):
            return 'text'
        else:
            return 'text'
    
    @staticmethod
    def format_documents(raw_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Format document results consistently.
        
        Input: List of raw document dicts from RAG/agent_platform_tools
        Output: Standardized format for frontend/LLM
        """
        formatted = []
        
        for r in raw_results:
            # Handle different input formats
            raw_filename = (
                r.get('title') or 
                r.get('filename') or 
                r.get('source') or 
                r.get('source_file') or 
                'Document'
            )
            
            clean_name = ToolResultFormatter._clean_document_filename(raw_filename)
            
            # Extract content from various possible keys
            content = r.get('content') or r.get('text') or r.get('excerpt') or ''
            # PRD-136: 4000 chars per doc gives Auto enough material to synthesize.
            # The 500-char cap was a UI-preview bleed-through that crippled RAG.
            useful_excerpt = ToolResultFormatter._extract_useful_content(content, max_chars=4000)
            
            # Extract similarity/relevance score
            similarity = (
                r.get('similarity') or 
                r.get('relevance') or 
                r.get('score') or 
                0.0
            )
            if isinstance(similarity, str):
                try:
                    similarity = float(similarity)
                except Exception:
                    similarity = 0.0
            
            formatted.append({
                'filename': clean_name,
                'similarity': float(similarity),
                'excerpt': useful_excerpt,
                'source': clean_name,
                'content': content,  # Full content for LLM
                'title': clean_name,  # Alias for consistency
                'document_id': r.get('document_id'),
                'metadata': r.get('metadata', {}),
            })
        
        return formatted
    
    @staticmethod
    def format_code(raw_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Format code search results consistently.

        Input: List of raw code symbol dicts from CodeGraph
        Output: Standardized format for frontend/LLM
        """
        formatted = []

        for r in raw_results:
            file_path = (
                r.get('file') or
                r.get('file_path') or
                r.get('path') or
                ''
            )
            # Detect language from file extension
            lang = r.get('language', '')
            if not lang and file_path:
                ext = file_path.split('.')[-1].lower() if '.' in file_path else ''
                lang_map = {'py': 'python', 'ts': 'typescript', 'tsx': 'typescript',
                           'js': 'javascript', 'jsx': 'javascript', 'go': 'go',
                           'rs': 'rust', 'java': 'java', 'rb': 'ruby'}
                lang = lang_map.get(ext, ext or 'python')

            formatted.append({
                'symbol_name': (
                    r.get('symbol') or
                    r.get('symbol_name') or
                    r.get('name') or
                    'Unknown'
                ),
                'symbol_type': (
                    r.get('type') or
                    r.get('symbol_type') or
                    'code'
                ),
                'file_path': file_path,
                'line_number': (
                    r.get('line_number') or
                    r.get('line') or
                    0
                ),
                'code': (
                    r.get('code') or
                    r.get('code_snippet') or
                    r.get('content') or
                    ''
                ),
                'language': lang,
                'docstring': (
                    r.get('docstring') or
                    r.get('description') or
                    ''
                ),
                'signature': r.get('signature', ''),
                'explanation': r.get('explanation', ''),
            })

        return formatted
    
    @staticmethod
    def format_database(result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Format database query results consistently.
        Input: Raw database query result
        Output: Standardized format
        """
        return {
            'success': result.get('success', False) or result.get('status') == 'success',
            'sql': result.get('sql', ''),
            'row_count': result.get('row_count', 0),
            'data': result.get('data', []),
            'columns': result.get('columns', []),
            'execution_time_ms': result.get('execution_time_ms', 0),
            'pandas_ai': result.get('pandas_ai'),  # Optional insight
            'notes': result.get('notes') or [],  # F460: F301's notes reach the model
        }
    
    @staticmethod
    def standardize_result(
        raw_result: Dict[str, Any],
        tool_name: str
    ) -> Dict[str, Any]:
        """
        Standardize any tool result to common structure.
        
        Always returns:
        {
            "success": bool,
            "status": "success" | "error",
            "results": List[Dict],  # Always plural, always a list
            "metadata": Dict,
            "error": Optional[str]
        }
        """
        # Extract success status (handle multiple formats)
        success = (
            raw_result.get('success') or 
            raw_result.get('status') == 'success' or
            (raw_result.get('status') and 'error' not in raw_result.get('status', '').lower())
        )
        
        # Extract results (handle both singular and plural)
        raw_results = raw_result.get('results') or raw_result.get('result') or []

        # Composio returns payload under `data` (not `results`). If we don't normalize this,
        # the LLM sees "0 items" and assumes nothing happened.
        if (not raw_results) and (tool_name == "composio_execute" or tool_name.startswith("composio_")):
            data = raw_result.get("data")
            if isinstance(data, list):
                raw_results = data
            elif isinstance(data, dict):
                # Common API shapes: {"items":[...]}, {"messages":[...]}, {"threads":[...]} etc.
                for k in ("results", "items", "messages", "emails", "threads", "data"):
                    v = data.get(k)
                    if isinstance(v, list):
                        raw_results = v
                        break
                if not raw_results:
                    # Preserve structured payload as a single result item
                    raw_results = [data]
            elif data is not None:
                raw_results = [data]

        if not isinstance(raw_results, list):
            raw_results = [raw_results] if raw_results else []
        
        # Format based on tool type
        formatted_results = raw_results
        if raw_results:
            if tool_name in DOCUMENT_SEARCH_TOOLS:
                formatted_results = ToolResultFormatter.format_documents(raw_results)
            elif tool_name in ['search_codebase', 'search_code']:
                formatted_results = ToolResultFormatter.format_code(raw_results)
            elif tool_name in ['query_database', 'smart_query_database']:
                return ToolResultFormatter.format_database(raw_result)
        
        # Return standardized structure
        return {
            "success": success,
            "status": "success" if success else "error",
            "results": formatted_results,
            "metadata": {
                "tool": tool_name,
                "count": len(formatted_results),
                "original_keys": list(raw_result.keys()),
            },
            "error": raw_result.get('error') if not success else None,
            # Preserve original data for backward compatibility
            **{k: v for k, v in raw_result.items() if k not in ['success', 'status', 'results', 'result', 'error']}
        }
    
    @staticmethod
    def _mission_oversight(risk_class: Optional[str]) -> Dict[str, Any]:
        """PRD-181 S5: resolve the AI-Act oversight tier + rationale for a mission
        approval card. A mission awaiting approval is human-in-the-loop by
        definition, so an absent/monitor-only risk signal is floored to the
        dominant 'ask' class (external side-effect) — the card must never imply
        'no human oversight' on a plan a human is being asked to approve.
        """
        try:
            from modules.policy.ai_act import OversightTier, oversight_for_risk
            from modules.policy.policy_document import RISK_EXTERNAL

            mapping = oversight_for_risk(risk_class)
            if mapping.tier != OversightTier.HUMAN_IN_THE_LOOP:
                mapping = oversight_for_risk(RISK_EXTERNAL)
            return mapping.to_dict()
        except Exception:
            # Fail-safe: still describe human oversight even if the module import
            # hiccups — never emit a card that implies no oversight.
            return {
                "risk_class": risk_class or "unknown",
                "tier": "human_in_the_loop",
                "rationale": "This plan requires human approval before it runs.",
                "requires_approval": True,
            }

    @staticmethod
    @carries_the_approval_view  # PRD-268 US-C20a: ApprovalView@1 (target, preview, the rule that asked)
    @carries_the_question  # PRD-256 FX-008: the approval card shows what it approves
    @hands_over_the_dashboard_draft  # PRD-300 US-206: Auto's dashboard draft rides the tool-data frame
    def format_for_frontend(result: Dict[str, Any], tool_name: str) -> Dict[str, Any]:
        """
        Format tool result specifically for frontend artifact viewer.

        Returns structure expected by frontend components.
        """
        standardized = ToolResultFormatter.standardize_result(result, tool_name)
        
        frontend_data = {}
        
        if tool_name in DOCUMENT_SEARCH_TOOLS:
            # Group chunks by document_id (not filename — filenames from S3 Vectors can be temp names)
            docs_by_id = {}
            for doc in standardized['results']:
                source = doc.get('filename', doc.get('source', 'Unknown'))
                content = doc.get('content', '')
                excerpt = doc.get('excerpt', '')
                similarity = doc.get('similarity', 0.0)
                document_id = doc.get('document_id')

                # Group by document_id when available, fall back to filename
                group_key = document_id if document_id else source

                if group_key not in docs_by_id:
                    docs_by_id[group_key] = {
                        'source': source,
                        'document_id': document_id,
                        'chunks': [],
                        'max_similarity': 0.0,
                        'title': source.replace('.md', '').replace('.pdf', '').replace('-', ' ').replace('_', ' ').title()
                    }

                docs_by_id[group_key]['chunks'].append({
                    'content': content,
                    'excerpt': excerpt,
                    'similarity': similarity,
                })
                docs_by_id[group_key]['max_similarity'] = max(
                    docs_by_id[group_key]['max_similarity'],
                    similarity
                )

            # Sort by relevance and convert to list
            grouped_docs = sorted(
                docs_by_id.values(),
                key=lambda d: d['max_similarity'],
                reverse=True
            )

            # The matched passages stand in for the whole text, which with_whole_text adds
            # once the documents out of the reader's scope are gone.
            frontend_data['documents'] = []
            for doc in grouped_docs:
                document_id = doc.get('document_id')
                full_content = "\n\n".join(c['content'] for c in doc['chunks'])

                frontend_data['documents'].append({
                    'filename': doc['source'],
                    'title': doc['title'],
                    'document_id': document_id,
                    'relevance': int(doc['max_similarity'] * 100),
                    'chunk_count': len(doc['chunks']),
                    'preview': doc['chunks'][0].get('excerpt') or doc['chunks'][0].get('content', '')[:200] if doc['chunks'] else '',
                    'download_url': f"/api/documents/{document_id}/download" if document_id else None,
                    'full_content': full_content,
                    'content': full_content,
                    'has_full_content': bool(document_id and full_content),
                    'content_type': ToolResultFormatter._detect_content_type(doc['source']),
                    'chunks': doc['chunks'],
                })
        
        elif tool_name in ['search_codebase', 'search_code']:
            frontend_data['code_snippets'] = standardized['results']
            logger.info(f"[FrontendData] search_codebase: {len(standardized['results'])} code snippets")
        
        elif tool_name in ['query_database', 'smart_query_database']:
            # Frontend expects database_results as an array with pandas_ai inside
            status = result.get('status')
            db_result = {
                'database': result.get('database', 'Database'),
                'status': status,
                'sql': result.get('sql', ''),
                'row_count': result.get('row_count', 0),
                'execution_time_ms': result.get('execution_time_ms', 0),
                'data': result.get('data', []),
                'columns': result.get('columns', []),
                # Smart NL2SQL extras (when present)
                'explanation': result.get('explanation'),
                'rephrased_query': result.get('rephrased_query'),
                'visualization': result.get('visualization'),
                'follow_up_questions': result.get('follow_up_questions'),
                # Clarification flow (when present)
                'clarifications': result.get('clarifications'),
                'clarification_answers': result.get('clarification_answers'),
                'original_query': result.get('original_query'),
                'message': result.get('message'),
            }
            
            # Include PandasAI visualization inside the result
            pandas_ai = result.get('pandas_ai', {})
            if pandas_ai:
                db_result['pandas_ai'] = pandas_ai
            
            # Frontend expects an array of results
            frontend_data['database_results'] = [db_result]

        elif tool_name == "execute_command":
            # Create terminal widget data for command execution
            logger.info(f"[TerminalWidget] Creating terminal widget for command: {result.get('command', 'N/A')}")
            frontend_data['terminal_output'] = {
                'command': result.get('command', ''),
                'output': result.get('output', result.get('stdout', '')),
                'stderr': result.get('stderr', ''),
                'exitCode': result.get('exit_code', result.get('returncode', 0)),
                'executionTime': result.get('execution_time_ms', 0),
                'workingDirectory': result.get('cwd', result.get('working_directory', '')),
            }
            logger.info(f"[TerminalWidget] Added terminal_output to frontend_data")

        elif tool_name == "composio_execute" or tool_name.startswith("composio_"):
            # Schema-driven widget type detection (PRD-38 Enhancement)
            # Instead of hardcoding "GMAIL" or "OUTLOOK", we detect from response structure
            from modules.tools.formatting.schema_detector import ResponseTypeDetector, GenericDataExtractor

            action = result.get("action", "")
            raw_data = result.get("data", {})
            response_schema = result.get("response_schema")  # May be passed from executor

            logger.info(f"[SchemaDetector] Composio action: {action}, has_schema: {bool(response_schema)}")

            # Detect widget type using schema-driven approach
            # This works for Gmail, Outlook, Yahoo, or ANY email provider
            widget_type = ResponseTypeDetector.detect(
                response_schema=response_schema,
                result=raw_data,
                action_name=action
            )
            logger.info(f"[SchemaDetector] Detected widget type: {widget_type}")

            # Extract data based on detected type (generic, not provider-specific)
            if widget_type == "email":
                emails = GenericDataExtractor.extract_emails(raw_data)
                if emails:
                    frontend_data["emails"] = emails
                    logger.info(f"[SchemaDetector] Extracted {len(emails)} emails for widget")
                    for i, e in enumerate(emails[:2]):
                        logger.info(f"[SchemaDetector] Email {i+1}: subject='{str(e.get('subject', 'N/A'))[:50]}', from='{e.get('from', 'N/A')}'")
                else:
                    logger.warning(f"[SchemaDetector] Email type detected but no valid emails extracted")

            elif widget_type == "data":
                columns, rows = GenericDataExtractor.extract_table_data(raw_data)
                if rows:
                    frontend_data["table_data"] = {
                        "columns": columns,
                        "rows": rows,
                        "row_count": len(rows)
                    }
                    logger.info(f"[SchemaDetector] Extracted table with {len(columns)} columns, {len(rows)} rows")

            elif widget_type == "file":
                # File data - pass through for FileWidget
                frontend_data["files"] = raw_data.get("files") or raw_data.get("data") or [raw_data]
                logger.info(f"[SchemaDetector] Extracted file data for widget")

            elif widget_type == "calendar":
                # Calendar events - pass through for future CalendarWidget
                frontend_data["events"] = raw_data.get("events") or raw_data.get("items") or raw_data.get("data")
                logger.info(f"[SchemaDetector] Extracted calendar data for widget")

            # Always include generic API results for fallback display
            frontend_data["api_results"] = standardized["results"]
            frontend_data["api_metadata"] = standardized.get("metadata", {})
            frontend_data["detected_type"] = widget_type  # Let frontend know what was detected

        elif tool_name == "generate_document":
            # PRD-63: Document Generation — provide download widget data
            # Raw result is {"success": True, "results": [{"filename": ..., "download_url": ..., "size_kb": ...}]}
            doc_result = (result.get('results') or [{}])[0] if isinstance(result.get('results'), list) else result
            frontend_data['generated_document'] = {
                'filename': doc_result.get('filename', 'document'),
                'format': doc_result.get('format', 'pdf'),
                'download_url': doc_result.get('download_url', ''),
                'preview_url': doc_result.get('preview_url'),
                'size_kb': doc_result.get('size_kb', 0),
                'title': doc_result.get('title', doc_result.get('filename', 'Document')),
                'content': doc_result.get('content', ''),
                # PRD-242 S4: delivery links + template attribution ride to the widget.
                'deliverable_id': doc_result.get('deliverable_id'),
                'app_url': doc_result.get('app_url'),
                'share_url': doc_result.get('share_url'),
                'template_id': doc_result.get('template_id'),
                'template_name': doc_result.get('template_name'),
            }
            logger.info(f"[FrontendData] generate_document: {frontend_data['generated_document']['filename']}")

        elif tool_name == "widget_open_callback_form":
            # PRD-008-A.2: pass the widget signal straight through so the
            # SSE bridge in api/widgets/chat.py can convert it to an
            # `event: open-callback-form` event for the SDK.
            passthrough = result.get("frontend_data") or {}
            frontend_data.update(passthrough)

        elif tool_name == "platform_create_mission":
            # PRD-163 S4: an auto-created mission that's awaiting approval surfaces
            # an in-chat approval card. (raw_result fallback covers wrapped results.)
            mres = result if result.get("mission_id") else (result.get("raw_result") or {})
            if mres.get("awaiting_approval") and mres.get("mission_id"):
                # PRD-181 S5 (EU-AI-Act Art.14): the card carries the autonomy risk
                # tier + the oversight rationale so a human approver sees the risk
                # classification and WHY they are in the loop. A mission that
                # reached AWAITING_APPROVAL is human-in-the-loop by definition, so
                # an absent/low risk signal is floored to the dominant "ask" class.
                oversight = ToolResultFormatter._mission_oversight(mres.get("risk_class"))
                frontend_data["mission_approval"] = {
                    "mission_id": str(mres.get("mission_id")),
                    "goal": mres.get("goal", ""),
                    "state": mres.get("state"),
                    "task_count": mres.get("task_count", 0),
                    "tasks": mres.get("tasks", []),
                    # S5 — AI-Act oversight fields.
                    "risk_class": oversight["risk_class"],
                    "risk_tier": oversight["tier"],
                    "oversight_rationale": oversight["rationale"],
                    "requires_approval": True,
                }

        # PRD-193 S3 (P2-12): a confirmation ask that carries a grant surfaces
        # the in-chat tool-approval card — the human's affordance beside the
        # S15 prose (which stays the model's view). Result-shape driven, not a
        # tool_name branch: any gated action (direct platform_* call or the
        # platform_execute meta-dispatch) gets the card when the S1 gate
        # attached a grant. Mirrors the mission_approval payload above.
        if result.get("requires_confirmation") and result.get("grant_id") is not None:
            frontend_data["tool_approval"] = {
                "grant_id": result.get("grant_id"),
                "action": result.get("action") or tool_name,
                "message": result.get("message", ""),
                "permission_level": result.get("permission_level"),
                # The human must see exactly what they are approving — a
                # key/value digest of the model-provided params, never a raw
                # dump of server plumbing.
                "params": ToolResultFormatter._tool_params_digest(result.get("params")),
                # AI-Act oversight fields (attached by the S1 gate; floored
                # fail-safe here so the card never implies "no oversight").
                "risk_class": result.get("risk_class") or "unknown",
                "risk_tier": result.get("risk_tier") or "human_in_the_loop",
                "oversight_rationale": result.get("oversight_rationale") or (
                    "This action requires human approval before it runs."
                ),
                "requires_approval": True,
            }

        return frontend_data

    # PRD-193 S3: the gated call's digest, now in card_digest (the approval view reads it too).
    _tool_params_digest = staticmethod(params_digest)
    
    @staticmethod
    @fences_external_tool_output  # PRD-295 S0.3: fence external connector outputs before model context
    @document_brand_note.the_documents_brand_check_is_read  # brand kit at generation: banned words, last
    @generated_document_summary.summarises_generated_documents
    @tickets_by_number.names_tickets_by_number  # 7 Oct: the model reads a ticket by its board number only
    @board_page.reads_a_board_page_whole  # F442: a board page the chat would cut, as whole lines
    @reads_a_partner_answer_whole  # PRD-275: a partner tool's answer is already cut to its pack's caps
    @reads_a_telemetry_answer_whole  # PRD-311 W3: native telemetry payloads pass through whole (fenced outside)
    @keeps_the_draft_from_the_model  # PRD-300 US-206: the draft is for the screen; the model wrote it
    def format_for_llm(result: Dict[str, Any], tool_name: str, max_chars: int = 20000) -> str:
        """
        Format tool result for LLM context (truncated summary).

        Full data goes to frontend, summary goes to LLM.
        """
        # Workspace tools return structured data directly from the worker.
        # Bypass standardizer (which expects "results" key) and pass data as-is.
        if tool_name.startswith("workspace_"):
            if not result.get("success"):
                return f"Tool {tool_name} failed: {result.get('error', 'Unknown error')}"
            ws_data = {k: v for k, v in result.items() if k != "success"}
            try:
                ws_json = json.dumps(ws_data, default=str, indent=2)
            except Exception:
                ws_json = str(ws_data)
            llm_text = f"Tool: {tool_name}\nStatus: success\n\n{ws_json}"
            return llm_text[:max_chars]

        # PRD-008-A.2: widget UI tools return a short llm_context that the
        # agent uses to confirm to the shopper. Pass it through verbatim.
        if tool_name == "widget_open_callback_form":
            if not result.get("success"):
                return f"Tool {tool_name} failed: {result.get('error', 'Unknown error')}"
            return result.get("llm_context") or "Callback form opened in shopper's chat panel."

        # Platform tools return data under custom keys (agents, recipes, etc.)
        # Bypass standardizer which only looks for "results"/"result" keys.
        if tool_name.startswith("platform_"):
            if not result.get("success"):
                return f"Tool {tool_name} failed: {result.get('error', 'Unknown error')}"
            platform_data = {k: v for k, v in result.items() if k != "success"}
            try:
                platform_json = json.dumps(platform_data, default=str, indent=2)
            except Exception:
                platform_json = str(platform_data)
            llm_text = f"Tool: {tool_name}\nStatus: success\n\n{platform_json}"
            return llm_text[:max_chars]

        standardized = ToolResultFormatter.standardize_result(result, tool_name)

        if not standardized['success']:
            return f"Tool {tool_name} failed: {standardized.get('error', 'Unknown error')}"

        summary_parts = [f"Tool: {tool_name}"]
        summary_parts.append(f"Status: {standardized['status']}")
        from modules.tools.formatting.llm_summary_parts import count_lines, tool_lines  # F383; F460: count_lines

        summary_parts.extend(count_lines(tool_name, standardized))
        # Add preview of results
        results = standardized['results'][:4]  # Top 4 to fit token limits
        # F383: each branch's lines live in llm_summary_parts (a search's sources carry their document id).

        summary_parts.extend(tool_lines(tool_name, standardized, results))

        full_summary = "\n".join(summary_parts)
        
        # Truncate if too long
        if len(full_summary) > max_chars:
            full_summary = full_summary[:max_chars] + "..."
        
        return full_summary

