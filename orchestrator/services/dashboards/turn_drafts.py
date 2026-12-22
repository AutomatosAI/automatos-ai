"""PRD-300 (13 Dec 2026): the drafts Auto handed over earlier in the same chat turn, so several changes stack.

The owner says "make it a line chart and full width"; Auto makes two calls of ``platform_change_dashboard`` in one
turn. The second must start from the first's draft, not from the saved version or the change the page sent with the
sentence, or the first change is lost. A read in the same turn must answer that draft too, so read, change, read
agree.

So the chat turn keeps the latest draft handed over for each dashboard (``drafts_after``, on each tool call's
frontend data: the draft tool's and the change tool's, the same ``dashboard_draft`` frame). It lives in that turn's
local state only, is never stored, and is never shared across turns, people or workspaces: each call's tool caller
context carries it under ``TURN_DRAFTS_KEY`` as a read-only mapping, ``{dashboard id as text: TurnDraft}``. A draft
of a new dashboard (no id) is not kept: there is nothing to change by id yet.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping, Optional

from services.dashboards.access import as_uuid
from services.dashboards.held import HeldDashboard

# The key of a turn's tool caller context that carries them (``build_tool_caller_context``).
TURN_DRAFTS_KEY = "dashboard_turn_drafts"
# The frontend data's draft and its keys (``modules/tools/formatting/dashboard_draft.py``, ``_drafted``).
DRAFT_KEY = "dashboard_draft"
DRAFT_ID_KEY, DRAFT_DOCUMENT_KEY, DRAFT_TITLE_KEY, DRAFT_SAID_KEY = "dashboard_id", "document", "title", "described_as"
NO_DRAFTS: Mapping[str, "TurnDraft"] = MappingProxyType({})


@dataclass(frozen=True)
class TurnDraft:
    """A draft handed over this turn: its dashboard's id (as text), document, title and sentence. Its ``repr``
    leaves the document out."""

    id: str
    document: Mapping[str, Any] = field(repr=False)
    title: Optional[str] = None
    described_as: Optional[str] = None

    def held(self) -> HeldDashboard:
        """The draft as the change waiting on the screen, which a read answers marked unsaved."""
        return HeldDashboard(id=self.id, document=self.document)


def _draft_in(frontend_data: Any) -> Optional[TurnDraft]:
    """The draft a tool call's frontend data hands over for a dashboard that has an id, or None."""
    draft = frontend_data.get(DRAFT_KEY) if isinstance(frontend_data, Mapping) else None
    if not isinstance(draft, Mapping) or not isinstance(draft.get(DRAFT_DOCUMENT_KEY), Mapping):
        return None
    named = as_uuid(draft.get(DRAFT_ID_KEY)) if draft.get(DRAFT_ID_KEY) is not None else None
    if named is None:
        return None
    title, said = draft.get(DRAFT_TITLE_KEY), draft.get(DRAFT_SAID_KEY)
    return TurnDraft(id=str(named), document=draft[DRAFT_DOCUMENT_KEY],
                     title=title if isinstance(title, str) else None,
                     described_as=said if isinstance(said, str) else None)


def drafts_after(drafts: Mapping[str, TurnDraft], frontend_data: Any, succeeded: bool) -> Mapping[str, TurnDraft]:
    """The turn's drafts after one tool call: a successful call that handed a dashboard's draft over replaces that
    dashboard's; anything else leaves them as they were. A new read-only mapping; ``drafts`` is not changed."""
    draft = _draft_in(frontend_data) if succeeded else None
    if draft is None:
        return drafts
    return MappingProxyType({**drafts, draft.id: draft})


def turn_drafts_in(caller_context: Any) -> Mapping[str, TurnDraft]:
    """The drafts a turn's tool caller context carries; none when it carries none."""
    drafts = caller_context.get(TURN_DRAFTS_KEY) if isinstance(caller_context, Mapping) else None
    return drafts if isinstance(drafts, MappingProxyType) else NO_DRAFTS


def drafted_for(drafts: Any, dashboard_id: Any) -> Optional[TurnDraft]:
    """The latest draft handed over this turn for ``dashboard_id`` (compared as ids), or None."""
    named = as_uuid(dashboard_id)
    if named is None or not isinstance(drafts, Mapping):
        return None
    draft = drafts.get(str(named))
    return draft if isinstance(draft, TurnDraft) else None


__all__ = ["NO_DRAFTS", "TURN_DRAFTS_KEY", "TurnDraft", "drafted_for", "drafts_after", "turn_drafts_in"]
