"""The workflow card (PRD-320 US-204 and US-208): what ``platform_draft_workflow`` and ``platform_offer_workflow_start`` leave on
their reply.

The part is ``{type: "workflow_card@1", kind: "draft", id}`` or ``{…, kind: "start", id, facts}``. It carries an id and never a
file, a change or a warning: the card reads those from the server as they are when it is drawn, so nothing that a model wrote can
stand where they do, and a draft that was replaced or saved says so. The last card of a turn is the one it carries.

Stdlib only: the chat's seams import it."""
from __future__ import annotations

import json
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple
from uuid import UUID

DRAFT_WORKFLOW, OFFER_START = "platform_draft_workflow", "platform_offer_workflow_start"
BOOTSTRAP_SITE_PDLC = "platform_bootstrap_site_pdlc"
WORKFLOW_CARD_PART = "workflow_card@1"
CARD_KEY = "workflow_card"  # the tool's answer: frontend_data.workflow_card
DRAFT, START = "draft", "start"
MAX_BYTES = 16 * 1024
_KINDS = {DRAFT_WORKFLOW: DRAFT, BOOTSTRAP_SITE_PDLC: DRAFT, OFFER_START: START}

Part = Dict[str, Any]


def card_part(action: str, card: Any) -> Optional[Part]:
    """The part of the card that an answer of ``action`` carries, or None when it is not one."""
    kind = _KINDS.get(action)
    if kind is None or not isinstance(card, Mapping) or card.get("kind") != kind:
        return None
    try:
        part: Part = {"type": WORKFLOW_CARD_PART, "kind": kind, "id": str(UUID(str(card.get("id"))))}
        if kind == START:
            facts = card.get("facts")
            part["facts"] = json.loads(json.dumps(facts, allow_nan=False)) if isinstance(facts, Mapping) else {}
        size = len(json.dumps(part, ensure_ascii=False).encode("utf-8"))
    except (TypeError, ValueError):
        return None
    return part if size <= MAX_BYTES and "\\u0000" not in json.dumps(part) else None


def workflow_card(outcomes: Sequence[Any], answer_of: Any) -> Tuple[Part, ...]:
    """The one card of a turn: the last that a call handed over, or none. ``answer_of`` reads a call's successful answer."""
    found = []
    for action, _params, result in outcomes:
        answer = answer_of(result) if str(action).strip() in _KINDS else None
        frontend = answer.get("frontend_data") if isinstance(answer, Mapping) else None
        part = card_part(str(action).strip(), frontend.get(CARD_KEY)) if isinstance(frontend, Mapping) else None
        found += [part] if part else []
    return (found[-1],) if found else ()


__all__ = ["CARD_KEY", "DRAFT", "DRAFT_WORKFLOW", "OFFER_START", "START", "WORKFLOW_CARD_PART", "card_part", "workflow_card"]
