"""PRD-299 wave 4 (playbooks): analyse, cancel and rerun one run of a Playbook.

Each finds the Playbook and the run as ``playbook_run_key_rules`` reads them, then calls what the run's own routes
call:

- **analyse** (``POST .../learn`` and ``.../assess-quality``): ``PlaybookLearningService.analyze_execution`` and
  ``PlaybookQualityService.assess_quality``, which store the result on the Playbook. Quality uses this call's own
  learning result when both run; no caller gives it one. Only a finished run, never a widget-born one. On a server
  key's turn the result reads as ``playbook_learning_key_view`` gives it (R1, R5); on a turn that reads Playbooks
  as a visitor (``playbook_key_reads``: a key without playbooks:read) the result is stored and the answer gives
  the ids, the run's status and one fixed sentence only;
- **cancel** (``POST .../cancel``): ``services.run_cancel.cancel_playbook_run``, which stops the run, its card and
  its session step tickets. Recorded as the server key's (``sdk:<key id>``) on a key's turn, else as the agent's
  that called it (``agent:<id>``), else Auto's. A finished run is answered so and left as it is;
- **rerun** (``POST .../rerun``): ``api.playbook_run_start.start_rerun``, under the workspace's approval policy. A
  key's rerun is ``triggered_by`` api_key and carries the key's mark; a tool's is ``platform_action``. On a key's
  turn its overrides are bounded first, and the answer never gives the policy's ceiling or the cost estimate.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from fastapi import HTTPException
from sqlalchemy.orm import Session

from modules.tools.discovery import playbook_run_key_rules as rules

logger = logging.getLogger(__name__)

ANALYSES = ("learning", "quality")
ANALYSES_UNKNOWN = "analyses is a list of 'learning', 'quality' or both."
ANALYSIS_FAILED = "The run could not be analysed just now. Nothing was stored. Try again."
ANALYSIS_STORED = ("The run was analysed and the result stored on the Playbook. Reading it takes a key that holds "
                   "playbooks:read.")
CANCEL_FAILED = "The run could not be cancelled just now. Try again."
RERUN_FAILED = "The rerun could not be started just now. Nothing was started. Try again."
ALREADY_FINISHED = "This run had already finished ({status}); nothing changed."
KEY_CANCEL_REASON = "Cancelled by a server key."
TOOL_CANCEL_REASON = "Cancelled from a platform action."
POLICY_ASKS = ("The workspace's approval policy asks a person before this rerun starts: it waits in the approvals "
               "inbox. Nothing has run yet.")
TOOL_RUN = "platform_action"


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def _server_key_turn() -> bool:
    from core.security.surface import server_key_turn

    return server_key_turn()


def _which(params: Dict[str, Any]) -> Tuple[Optional[List[str]], Optional[str]]:
    said = params.get("analyses")
    if said is None:
        return list(ANALYSES), None
    if not isinstance(said, list) or not said or len(set(map(str, said))) != len(said) \
            or any(item not in ANALYSES for item in said):
        return None, ANALYSES_UNKNOWN
    return [name for name in ANALYSES if name in said], None


def _analysed(db: Session, workspace_id: Any, run: Any, which: List[str]) -> Dict[str, Any]:
    from core.services.playbook_learning_service import PlaybookLearningService
    from core.services.playbook_quality_service import PlaybookQualityService

    learning = PlaybookLearningService(db=db).analyze_execution(run.execution_id) if "learning" in which else None
    quality = (PlaybookQualityService(db=db).assess_quality(run.execution_id, learnings=learning,
                                                            workspace_id=workspace_id)
               if "quality" in which else None)
    return {"learning": learning, "quality": quality}


def _analysis_answer(playbook: Any, run: Any, result: Dict[str, Any]) -> Dict[str, Any]:
    from modules.tools.discovery.playbook_key_reads import seen_as_a_visitor
    from modules.tools.discovery.playbook_learning_key_view import learning_as_a_key_reads, quality_as_a_key_reads

    if seen_as_a_visitor():
        return {"success": True, "playbook_id": playbook.id, "execution_id": run.execution_id,
                "status": run.status, "message": ANALYSIS_STORED}
    learning, quality = result["learning"], result["quality"]
    if _server_key_turn():
        learning = learning_as_a_key_reads(learning) if learning is not None else None
        quality = quality_as_a_key_reads(quality) if quality is not None else None
    answer = {"success": True, "playbook_id": playbook.id, "execution_id": run.execution_id}
    return {**answer, **({"learning": learning} if learning is not None else {}),
            **({"quality": quality} if quality is not None else {})}


async def analyze_playbook_execution(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """platform_analyze_playbook_execution (see the module)."""
    which, said = _which(params or {})
    if said:
        return _failed(said)
    named = rules.found(db, workspace_id, params or {})
    if named.error:
        return _failed(named.error)
    refusal = rules.analysis_refusal(named.run)
    if refusal:
        return _failed(refusal)
    try:
        result = _analysed(db, workspace_id, named.run, which)
    except ValueError:
        db.rollback()
        return _failed(rules.RUN_NOT_FOUND)
    except Exception:  # noqa: BLE001 — logged; the caller reads a plain sentence
        db.rollback()
        logger.exception("[playbook-runs] run %s could not be analysed", named.run.execution_id)
        return _failed(ANALYSIS_FAILED)
    return _analysis_answer(named.playbook, named.run, result)


def _canceller(params: Dict[str, Any]) -> Tuple[str, str]:
    """Who the cancel is recorded as, and the reason the run stores (see the module)."""
    from core.security.surface import server_key_principal

    principal = server_key_principal()
    if principal:
        return principal, KEY_CANCEL_REASON
    agent = str(params.get("_agent_id") or "")
    return (f"agent:{agent}" if agent.isdigit() else "agent:auto"), TOOL_CANCEL_REASON


def _already_finished(run: Any) -> Dict[str, Any]:
    return {"success": True, "execution_id": run.execution_id, "status": run.status, "already_finished": True,
            "message": ALREADY_FINISHED.format(status=run.status)}


async def cancel_playbook_execution(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """platform_cancel_playbook_execution (see the module)."""
    from services.run_cancel import FINISHED_RUN_STATUSES, cancel_playbook_run

    named = rules.found(db, workspace_id, params or {})
    if named.error:
        return _failed(named.error)
    run = named.run
    if run.status in FINISHED_RUN_STATUSES:
        return _already_finished(run)
    by, reason = _canceller(params or {})
    try:
        if not cancel_playbook_run(db, run, by=by, reason=reason):  # it ended since it was read
            return _already_finished(run)
    except Exception:  # noqa: BLE001 — logged; the caller reads a plain sentence
        db.rollback()
        logger.exception("[playbook-runs] run %s could not be cancelled", run.execution_id)
        return _failed(CANCEL_FAILED)
    return {"success": True, "execution_id": run.execution_id, "status": "cancelled"}


def _refusal_of(exc: HTTPException) -> str:
    """The route's refusal as the action answers it: not-found in the action's words, the rest in the route's."""
    if exc.status_code == 404:
        return rules.RUN_NOT_FOUND
    detail = exc.detail
    if isinstance(detail, dict):
        return str(detail.get("detail") or detail.get("error") or RERUN_FAILED)
    return str(detail or RERUN_FAILED)


def _rerun_answer(rerun: Any) -> Dict[str, Any]:
    outcome = rerun.outcome
    if outcome.launched:
        return {"success": True, "status": "started", "execution_id": outcome.execution_id,
                "rerun_of": rerun.original.execution_id, "step_overrides_applied": bool(rerun.step_overrides)}
    message = POLICY_ASKS if _server_key_turn() else outcome.message
    return {"success": True, "status": "awaiting_approval", "approval_id": outcome.grant_id,
            "rerun_of": rerun.original.execution_id, "message": message}


async def rerun_playbook_execution(db: Session, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """platform_rerun_playbook_execution (see the module)."""
    from api.playbook_run_start import start_rerun
    from core.auth.server_key_gate import API_KEY_FILER

    params = params or {}
    named = rules.found(db, workspace_id, params)
    if named.error:
        return _failed(named.error)
    overrides = params.get("step_overrides")
    a_key = _server_key_turn()
    problem = rules.overrides_problem(db, named.playbook, overrides) if a_key else None
    if problem:
        return _failed(problem)
    try:
        rerun = await start_rerun(db, workspace_id, named.playbook.template_id, named.run.execution_id, overrides,
                                  triggered_by=API_KEY_FILER if a_key else TOOL_RUN, run_mark=rules.run_mark())
    except HTTPException as exc:
        db.rollback()
        return _failed(_refusal_of(exc))
    except Exception:  # noqa: BLE001 — logged; the caller reads a plain sentence
        db.rollback()
        logger.exception("[playbook-runs] a rerun of %s could not be started", named.run.execution_id)
        return _failed(RERUN_FAILED)
    return _rerun_answer(rerun)


__all__ = ["ALREADY_FINISHED", "ANALYSES_UNKNOWN", "ANALYSIS_STORED", "KEY_CANCEL_REASON", "POLICY_ASKS", "TOOL_CANCEL_REASON",
           "analyze_playbook_execution", "cancel_playbook_execution", "rerun_playbook_execution"]
