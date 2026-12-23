"""PRD-234 S3 — read an agent run's outcome honestly.

``AgentFactory.execute_with_prompt`` answers a dict; a refusal or failure is
``{"status": "error", "error": "…"}``. The heartbeat tick used to pull the
"result text" out of that dict with a fallback of ``str(exec_result)`` and file
it as a green ``llm_analysis`` finding — so a failing agent reported healthy
forever. This is the one place that decides what a run's dict means.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

from services.tool_call_markup import as_written

# A check that failed on an exception is stored with one fixed sentence for its kind, never the exception's
# text: members read the stored checks through the heartbeat routes, and the exception is in the server log.
# An agent run that answers a failure keeps the factory's own sentence, which is worded for the owner
# (out of credit, the provider's status).
TICK_STOPPED = "The heartbeat stopped on an error before it finished."
RUN_FAILED = "The agent's run failed."
MODEL_UNREACHED = "The model could not be reached, so a basic review ran instead."
FAILED_CHECK_SAYS = {"error": TICK_STOPPED, "exec_error": RUN_FAILED, "llm_error": MODEL_UNREACHED}


def failed_check(check: str) -> Dict[str, str]:
    """A failed check as a run stores it: its name (``error``, ``exec_error``, ``llm_error``) and its sentence."""
    return {"check": check, "detail": FAILED_CHECK_SAYS[check]}


def read_exec_outcome(exec_result: Any) -> Tuple[str, bool, str]:
    """``(text, is_error, error_detail)`` for a factory result."""
    if not isinstance(exec_result, dict):
        text = as_written(str(exec_result or ""))[:500]
        return text, False, ""
    if str(exec_result.get("status") or "").lower() == "error":
        detail = exec_result.get("error") or exec_result.get("result") or exec_result.get("message") or "agent execution failed"
        return "", True, str(detail)[:500]
    text: Any = (
        exec_result.get("result")
        or exec_result.get("response")
        or exec_result.get("output")
        or exec_result.get("content")
        or ""
    )
    if isinstance(text, dict):
        text = text.get("result") or text.get("response") or str(text)
    return as_written(str(text or ""))[:1000], False, ""  # PRD-315 2.3: before it is cut, while a call is whole


def tokens_of(exec_result: Any) -> int:
    if not isinstance(exec_result, dict):
        return 0
    try:
        return int(exec_result.get("tokens_used") or 0)
    except (TypeError, ValueError):
        return 0
