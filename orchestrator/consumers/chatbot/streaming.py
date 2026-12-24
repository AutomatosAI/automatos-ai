"""
Streaming Handler - SSE Response Formatting
============================================

Handles:
- Formatting AI SDK Data Stream format
- Word-boundary-aware chunking for smooth streaming
- Widget-related SSE events (memory, workflow)
- PRD-264 EUAI-09 (Art. 50(2)): every assistant message is marked machine-readable as
  AI-generated: the frame that opens it (``chat-id``) and the frame that closes it
  (``finish``) carry ``"ai_generated": true``. The chat text itself is not recorded
  anywhere for detection (EUAI-10): the mark rides in the payload only.
"""

import json
import logging
from typing import Dict, Any, AsyncGenerator, Iterator, List, Mapping, Optional, Union
import asyncio

from consumers.chatbot import on_screen
from modules.tools.execution.card_raised import WAITING, streams_the_wait

logger = logging.getLogger(__name__)

# PRD-264 EUAI-09: the payload field that marks an assistant message as AI-generated.
AI_GENERATED_FIELD = "ai_generated"
_AI_GENERATED = f'"{AI_GENERATED_FIELD}":true'

# How a finished answer is typed out: groups of words, a pause after each, longer at a sentence's end.
MIN_WORDS, MAX_WORDS = 3, 8
SENTENCE_ENDS = (".", "!", "?")
SENTENCE_PAUSE, SHORT_PAUSE, PAUSE = 0.025, 0.008, 0.012
TYPING_SECONDS = 0.5   # pauses after which the rest is sent at once: the model has finished, nobody should wait


def _word_groups(words: List[str]) -> Iterator[List[str]]:
    """``words`` in groups of three to eight, a group ending with its sentence where it can."""
    group: List[str] = []
    for word in words:
        group.append(word)
        if len(group) == MAX_WORDS or (len(group) >= MIN_WORDS and word.endswith(SENTENCE_ENDS)):
            yield group
            group = []
    if group:
        yield group


def _pause_after(group: List[str]) -> float:
    if group[-1].endswith(SENTENCE_ENDS):
        return SENTENCE_PAUSE
    return SHORT_PAUSE if len(group) <= MIN_WORDS else PAUSE


class StreamingHandler:
    """
    Handles SSE formatting for chat responses.
    Formats the AI SDK Data Stream.
    """

    # ==========================================================================
    # AI SDK DATA STREAM FORMAT (0:"text"\n, d:{json}\n, e:{json}\n)
    # ==========================================================================

    def format_aisdk_text(self, text: str) -> str:
        """Format text chunk for AI SDK Data Stream."""
        escaped = json.dumps(text)
        return f'0:{escaped}\n'

    def format_aisdk_data(self, event_type: Union[str, Mapping[str, Any]], data: Dict[str, Any] = None) -> str:
        """Format data event for AI SDK Data Stream.

        PRD-266 US-007b: a mapping that carries its own ``type`` is the frame itself, so the
        agent-info frame is ``d:{"type": "agent-info", "agent": {…}}``, the shape
        ``frontend/lib/chat/hooks.ts`` reads (it was ``d:{"type": {…}}``). A string is the
        event's type and ``data`` its payload, as every other caller passes them.
        """
        if isinstance(event_type, Mapping) and "type" in event_type:
            return f'd:{json.dumps(dict(event_type))}\n'
        payload = {"type": event_type}
        if data:
            payload["data"] = data
        return f'd:{json.dumps(payload)}\n'

    def format_aisdk_progress(self, text: str) -> str:
        """PRD-238 S4: a progress line from inside a long-running tool call."""
        return self.format_aisdk_data("progress", {"text": text})

    def format_aisdk_reasoning(self, delta: str) -> str:
        """PRD-238 S1: a reasoning delta — the thinking channel, never the answer."""
        return self.format_aisdk_data("reasoning", {"delta": delta})

    def format_aisdk_narration(self, text: str, retracted: bool = False) -> str:
        """F186: the text just streamed was not the answer. The round ended in
        tool calls, so it is narration and belongs with the progress lines; or,
        ``retracted``, the loop nudged it (F108) and the retry replaces it.
        FX-017: ``text`` is the round's answer; the frame carries what that round
        streamed, and a retraction whose replacement is blank is held (``""``)."""
        said = on_screen.retracted(text) if retracted else on_screen.narrated(text)
        return "" if said is None else self.narration_frame(said, retracted)

    def narration_frame(self, said: str, retracted: bool = False) -> str:
        """The narration frame for ``said``, the exact text a round streamed."""
        return self.format_aisdk_data("narration", {"text": said, **({"retracted": True} if retracted else {})})

    def format_aisdk_limit_reached(self, limit: str, value: int, message: str) -> str:
        """Format a limit_reached event so the user is told an agent stopped
        because it hit a cap (instead of silently bailing). Carries limit/value
        under the AI SDK data envelope like every other data event."""
        return self.format_aisdk_data(
            "limit_reached",
            {"limit": limit, "value": value, "message": message},
        )

    def format_aisdk_chat_id(self, chat_id: str, message_id: Optional[str] = None) -> str:
        """Format chat-id data event: the assistant message's first frame, marked AI-generated.

        ``message_id``, when given, is the id the turn's reply is saved under (``reply_id``), so a
        client that only streams the turn through can name the saved reply later.
        """
        message = f'"messageId":"{message_id}",' if message_id else ""
        return f'd:{{"type":"chat-id","chatId":"{chat_id}",{message}{_AI_GENERATED}}}\n'

    def format_aisdk_tool_data(self, tool_data: Dict[str, Any]) -> str:
        """Format tool-data event for AI SDK."""
        return f'd:{{"type":"tool-data","data":{json.dumps(tool_data)}}}\n'

    def format_aisdk_tool_start(
        self,
        tool_call_id: str,
        tool_name: str,
        tool_input: Optional[Dict[str, Any]] = None
    ) -> str:
        """Format tool-start event for AI SDK (tool lifecycle UI)."""
        return self.format_aisdk_data(
            "tool-start",
            {
                "toolCallId": tool_call_id,
                "toolName": tool_name,
                "input": tool_input or {},
            },
        )

    @streams_the_wait  # P256-FIX-RVW-22: an ask's frame says it waits (the loop's event, card_raised)
    def format_aisdk_tool_end(
        self,
        tool_call_id: str,
        tool_name: str,
        success: bool,
        error: Optional[str] = None,
        duration_ms: Optional[int] = None,
        summary: Optional[str] = None,
        skipped: bool = False,
        waiting: bool = False,
    ) -> str:
        """Format tool-end event for AI SDK (tool lifecycle UI).

        PRD-238 S3: ``summary`` is the one-line result headline the activity
        trail shows; ``skipped`` marks a de-duplicated call so the client can
        close its chip instead of spinning forever. P256-FIX-RVW-22: ``waiting``
        marks an ask for the owner's click (``success`` stays false): the trail
        draws it as waiting, never as a failure.
        """
        payload: Dict[str, Any] = {
            "toolCallId": tool_call_id,
            "toolName": tool_name,
            "success": bool(success),
        }
        if error:
            payload["error"] = error
        if duration_ms is not None:
            payload["durationMs"] = int(duration_ms)
        if summary:
            payload["summary"] = summary
        if skipped:
            payload["skipped"] = True
        if waiting:
            payload[WAITING] = True
        return self.format_aisdk_data("tool-end", payload)

    def format_aisdk_usage(self, prompt_tokens: int, completion_tokens: int, total_tokens: int) -> str:
        """Format usage data event."""
        usage_data = {
            "promptTokens": prompt_tokens,
            "completionTokens": completion_tokens,
            "totalTokens": total_tokens
        }
        return f'd:{{"type":"usage","data":{json.dumps(usage_data)}}}\n'

    def format_aisdk_finish(self, reason: str = "stop") -> str:
        """Format finish event: the assistant message's last frame, marked AI-generated."""
        return f'd:{{"type":"finish","finishReason":"{reason}",{_AI_GENERATED}}}\n'

    def format_aisdk_error(self, error: str, code: Optional[str] = None) -> str:
        """Format error event for AI SDK. PRD-239 S4: ``code`` is the stable
        classification the client can branch on (``turn_errors``)."""
        payload: Dict[str, Any] = {"message": error}
        if code:
            payload["code"] = code
        return f'e:{json.dumps(payload)}\n'

    # ==========================================================================
    # WIDGET SSE EVENTS (US-015)
    # ==========================================================================

    def format_aisdk_memory_injected(
        self,
        memories: List[Dict[str, Any]],
        total_matched: int,
    ) -> str:
        """Format memory-injected event for AI SDK Data Stream."""
        return self.format_aisdk_data(
            "memory-injected",
            {
                "memories": memories,
                "totalMatched": total_matched,
            },
        )

    def format_aisdk_memory_stored(
        self,
        memory: Dict[str, Any],
        reason: str,
    ) -> str:
        """Format memory-stored event for AI SDK Data Stream."""
        return self.format_aisdk_data(
            "memory-stored",
            {
                "memory": memory,
                "reason": reason,
            },
        )

    def format_aisdk_workflow_update(
        self,
        workflow_id: str,
        status: str,
        current_step: Optional[str] = None,
        progress: Optional[float] = None,
    ) -> str:
        """Format workflow-update event for AI SDK Data Stream."""
        payload: Dict[str, Any] = {
            "workflowId": workflow_id,
            "status": status,
        }
        if current_step is not None:
            payload["currentStep"] = current_step
        if progress is not None:
            payload["progress"] = progress
        return self.format_aisdk_data("workflow-update", payload)

    async def stream_text_aisdk(self, text: str) -> AsyncGenerator[str, None]:
        """A finished text, typed out a few words at a time. The pauses add up to at most
        ``TYPING_SECONDS``: a short answer is typed to its end, and the rest of a long one follows
        in one frame."""
        if not text:
            return
        words, sent, typed = text.split(' '), 0, 0.0
        for group in _word_groups(words):
            if typed >= TYPING_SECONDS:
                yield self.format_aisdk_text(' '.join(words[sent:]))
                return
            sent += len(group)
            yield self.format_aisdk_text(' '.join(group) + (' ' if sent < len(words) else ''))
            typed += _pause_after(group)
            await asyncio.sleep(_pause_after(group))


# Module-level instance
_streaming_handler = None

def get_streaming_handler() -> StreamingHandler:
    """Get or create the global StreamingHandler instance."""
    global _streaming_handler
    if _streaming_handler is None:
        _streaming_handler = StreamingHandler()
    return _streaming_handler
