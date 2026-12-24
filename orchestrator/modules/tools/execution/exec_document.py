"""
The generate_document tool's executor.
Extracted from unified_executor.py.
"""

from typing import Any, Dict, Optional
from uuid import UUID

from modules.tools.execution.document_brand_check import a_documents_banned_words_are_said


@a_documents_banned_words_are_said  # brand kit at generation (night 9b): banned words said to the agent
async def execute_generate_document(
    executor,
    tool_name: str,
    parameters: Dict[str, Any],
    agent_id: int,
    workspace_id: Optional[UUID] = None,
    trace_id: Optional[str] = None,
    caller_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    PRD-63: Generate a polished document via DocumentGenerationService.

    Routes to AgentPlatformTools.execute_tool which handles workspace
    resolution, template selection, and file generation. F341 (night 10): the
    card the call works (``caller_context``, server-built) goes with it, so the
    document is that card's Deliverable. F349: a session's ticket also gets a copy
    in its folder, which the session can open (``session_document_folder``).
    """
    from modules.tools.execution.generate_document_tool import card_of
    from modules.tools.execution.session_document_folder import with_session_copy

    card_id = card_of(caller_context)
    result = await executor.platform_tools.execute_tool(
        tool_name="generate_document",
        parameters=parameters,
        agent_id=agent_id,
        **({"card_id": card_id} if card_id is not None else {}),
    )
    return await with_session_copy(result, caller_context, workspace_id)
