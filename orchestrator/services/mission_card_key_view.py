"""What a server key reads on a Mission's card and its step cards: why it stopped, as one fixed sentence.

A Mission's card copies its run's stop detail into ``error_message`` and
``blocked_reason`` (services/orchestration_board_bridge.py), and a step's card copies
its step's failure detail there. That text can name the person who cancelled it,
carry the words a person wrote when they turned its plan down, or quote the budget
the owner set. A person who reads the board keeps it. A server key reading the
ticket list or one ticket gets one sentence per kind of stop instead, chosen from
the Mission's run state and stop reason, never from the text: through the REST
routes (``as_the_caller_reads``) and through the ticket tools a key calls
(``stop_fields_this_turn_reads``) alike.

The ticket tools answer ``blocked_reason`` too (14 Dec 2026), as the REST routes always
have: a card that waits says what it waits for (an approval and its grant number, a host
that is offline). Without it a key that assigned a ticket saw it turn Blocked and could
not read why.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Set
from uuid import UUID

from sqlalchemy.orm import Session

from core.auth.server_key_gate import is_server_key
from core.models.orchestration import OrchestrationRun, OrchestrationTask
from core.models.orchestration_enums import RunState, StopReason

MISSION_CARD_SOURCE = "orchestration"
STEP_CARD_SOURCE = "orchestration_task"
SENTENCE_CARD_SOURCES = (MISSION_CARD_SOURCE, STEP_CARD_SOURCE)
ERROR_MESSAGE, BLOCKED_REASON = "error_message", "blocked_reason"
STOP_TEXT_FIELDS = (ERROR_MESSAGE, BLOCKED_REASON)

CANCELLED = "The Mission was cancelled."
PLAN_NOT_APPROVED = "The Mission's plan was not approved, so it did not run."
PAUSED_AT_BUDGET = "The Mission paused at its budget."
PAUSED = "The Mission is paused."
FAILED = "The Mission failed."
STOPPED = "The Mission stopped."
# A card can carry a text while its Mission goes on: a step waits for a host, or failed and is being replanned.
WAITING_FOR_A_PERSON = "The Mission is waiting for a person."
NOT_STOPPED = "The Mission has not stopped; this card is waiting."
_WAITS_FOR_A_PERSON = frozenset({RunState.AWAITING_APPROVAL.value, RunState.AWAITING_HUMAN.value})
_GOES_ON = frozenset({RunState.PENDING.value, RunState.PLANNING.value, RunState.RUNNING.value,
                      RunState.REPLANNING.value, RunState.VERIFYING.value})


def stop_sentence(run: Optional[OrchestrationRun]) -> str:
    """The fixed sentence for why a Mission's run stopped or waits, from its state alone. A run that
    goes on is never said to have stopped: its card's text is why the card waits."""
    state = getattr(run, "state", None)
    if state == RunState.FAILED.value:
        return FAILED
    if state == RunState.CANCELLED.value:
        # A run that never started was turned down, expired or called off before approval.
        return CANCELLED if getattr(run, "started_at", None) else PLAN_NOT_APPROVED
    if state == RunState.PAUSED.value:
        at_budget = getattr(run, "stop_reason", None) == StopReason.BUDGET_EXHAUSTED.value
        return PAUSED_AT_BUDGET if at_budget else PAUSED
    if state in _WAITS_FOR_A_PERSON:
        return WAITING_FOR_A_PERSON
    return NOT_STOPPED if state in _GOES_ON else STOPPED


def as_the_caller_reads(db: Session, ctx: Any, served: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The served tickets as this caller reads them: unchanged for a person; for a server
    key, the non-empty ``error_message`` and ``blocked_reason`` of a Mission's card or of
    one of its step cards read as the fixed sentence for the Mission's run (other cards
    and other fields stay as they are)."""
    if not is_server_key(ctx):
        return served
    cards = [t for t in served if t.get("source_type") in SENTENCE_CARD_SOURCES]
    if not cards:
        return served
    sentences = _sentences(db, ctx.workspace_id, cards)
    return [_with_stop_sentence(t, sentences[t.get("id")])
            if t.get("source_type") in SENTENCE_CARD_SOURCES else t for t in served]


def stop_fields_this_turn_reads(db: Session, workspace_id: Any, cards: Iterable[Any]) -> Dict[Any, Dict[str, Any]]:
    """By card id, the stop fields the ticket tools answer on this turn for ``cards`` (board rows):
    ``error_message`` always (None when the card has none), and ``blocked_reason`` only when the card
    has one. Each is the stored text, except on a server key's turn, where a Mission's card or step
    card reads its run's fixed sentence for either, as the key reads it through the REST routes."""
    from core.security.surface import server_key_turn

    cards = list(cards)
    told = [_as_served(card) for card in cards
            if card.source_type in SENTENCE_CARD_SOURCES and (card.error_message or _blocked_reason(card))
            ] if server_key_turn() else []
    sentences = _sentences(db, workspace_id, told) if told else {}
    return {card.id: _stop_fields(card, sentences.get(card.id)) for card in cards}


def stop_texts_this_turn_reads(db: Session, workspace_id: Any, cards: Iterable[Any]) -> Dict[Any, Optional[str]]:
    """By card id, the ``error_message`` alone of ``stop_fields_this_turn_reads``."""
    fields = stop_fields_this_turn_reads(db, workspace_id, cards)
    return {card_id: read[ERROR_MESSAGE] for card_id, read in fields.items()}


def _blocked_reason(card: Any) -> Optional[str]:
    """A board row's ``blocked_reason``; None on a partial row that carries none."""
    return getattr(card, BLOCKED_REASON, None)


def _as_read(stored: Optional[str], sentence: Optional[str]) -> Optional[str]:
    """A stored stop text as the turn reads it: ``sentence`` when the turn reads one for the card and
    there is a text for it to stand in for, else the text as stored."""
    return sentence if stored and sentence else stored


def _stop_fields(card: Any, sentence: Optional[str]) -> Dict[str, Any]:
    """One card's stop fields as the turn reads them; ``blocked_reason`` is left out when the card has none."""
    reason = _as_read(_blocked_reason(card), sentence)
    return {ERROR_MESSAGE: _as_read(card.error_message, sentence), **({BLOCKED_REASON: reason} if reason else {})}


def _as_served(card: Any) -> Dict[str, Any]:
    """A board row's fields the sentence is chosen from, named as the REST routes serve them."""
    return {"id": card.id, "source_type": card.source_type, "orchestration_run_id": card.orchestration_run_id,
            "orchestration_task_id": card.orchestration_task_id}


def _sentences(db: Session, workspace_id: Any, cards: List[Dict[str, Any]]) -> Dict[Any, str]:
    """By card id, the fixed sentence for the run of each Mission card and step card in ``cards``."""
    run_of = {**_step_cards_runs(db, cards), **{
        t.get("id"): t.get("orchestration_run_id") for t in cards if t.get("source_type") == MISSION_CARD_SOURCE}}
    runs = _runs_by_id(db, workspace_id, set(run_of.values()))
    return {t.get("id"): stop_sentence(runs.get(str(run_of.get(t.get("id"))))) for t in cards}


def _with_stop_sentence(ticket: Dict[str, Any], sentence: str) -> Dict[str, Any]:
    """The card with each stored stop text replaced by its run's sentence."""
    return {**ticket, **{f: sentence for f in STOP_TEXT_FIELDS if ticket.get(f)}}


def _step_cards_runs(db: Session, cards: List[Dict[str, Any]]) -> Dict[Any, Optional[str]]:
    """Each step card's Mission run id as text (None when its step is gone), by the card's id."""
    steps = [t for t in cards if t.get("source_type") == STEP_CARD_SOURCE]
    wanted = [UUID(str(t["orchestration_task_id"])) for t in steps if t.get("orchestration_task_id")]
    rows = (db.query(OrchestrationTask.id, OrchestrationTask.run_id)
            .filter(OrchestrationTask.id.in_(wanted)).all()) if wanted else []
    run_by_step = {str(task_id): str(run_id) for task_id, run_id in rows}
    return {t.get("id"): run_by_step.get(str(t.get("orchestration_task_id"))) for t in steps}


def _runs_by_id(db: Session, workspace_id: Any, run_ids: Set[Optional[str]]) -> Dict[str, OrchestrationRun]:
    """The cards' runs in this workspace, by id as text."""
    wanted = [UUID(str(r)) for r in run_ids if r]
    if not wanted:
        return {}
    rows = (db.query(OrchestrationRun)
            .filter(OrchestrationRun.id.in_(wanted), OrchestrationRun.workspace_id == workspace_id)
            .all())
    return {str(r.id): r for r in rows}
