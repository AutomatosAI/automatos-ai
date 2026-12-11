"""F091 (night 3): a confirmation card names what it acts on, and never asks
about something that is not there.

Night 3's delete card named no document, and #503 was an id Auto had made up:
the owner was asked to approve deleting a document that did not exist. Before
a gated call stages its card, the ids in its parameters are looked up in the
workspace. A document, agent or ticket that is not there fails the call back
to the model — nothing is asked, nothing is done — and one that is there is
named on the card.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import text

from core.security.room_turn import current_room_turn

logger = logging.getLogger(__name__)

# param → (table, the column that names a row, what the owner calls it). Fixed
# here, never taken from the call, so the table and column are safe to format.
_TARGETS: Dict[str, Tuple[str, str, str]] = {
    "document_id": ("documents", "filename", "document"),
    "agent_id": ("agents", "name", "agent"),
    "task_id": ("board_tasks", "title", "ticket"),
    "playbook_id": ("workflow_recipes", "name", "playbook"),  # F185: the delete card named none
}
SCHEDULED_TASKS = "agent_scheduled_tasks"
DOCUMENTS = "documents"
# Where an action's id points when it is not the default table above.
_ACTION_TARGETS: Dict[str, Dict[str, Tuple[str, str, str]]] = {
    "platform_cancel_scheduled_task": {"task_id": (SCHEDULED_TASKS, "description", "scheduled task")},
    "platform_update_scheduled_task_status": {"task_id": (SCHEDULED_TASKS, "description", "scheduled task")},
}
NAME_CHARS = 80
COULD_NOT_NAME = "What this call acts on could not be read, so nothing was asked or done. Try again."
TICKETS = "board_tasks"
AGENTS = "agents"
TICKET = "ticket"
# PRD-268 K8: a person's follow-up is theirs alone. No card names its reason and no generic
# call acts on it: to every other caller its id names no scheduled task.
_A_FOLLOW_UP = text(
    "SELECT 1 FROM agent_scheduled_tasks "
    "WHERE id = :id AND workspace_id = CAST(:ws AS uuid) AND deliver_as = :follow_up"
)


@dataclass(frozen=True)
class Target:
    param: str
    ident: Any
    noun: str
    name: Optional[str] = None
    # PRD-252 R4: a ticket as messages name it, "ticket #0042".
    label: Optional[str] = None
    # PRD-256 FX-009: why it names nothing the call can act on, in the tool's own words.
    why: Optional[str] = None

    @property
    def called(self) -> str:
        """"ticket #0042"; "ticket 612" for a ticket known only by its id (a '#'
        means a ticket's number); "document #716" for anything else."""
        if self.label:
            return self.label
        return f"{self.noun} {self.ident}" if self.noun == TICKET else f"{self.noun} #{self.ident}"


def resolve_targets(db: Any, workspace_id: Any, params: Any,
                    action: Optional[str] = None) -> Tuple[List[Target], List[Target]]:
    """``(found, missing)`` for the id parameters of ``action``'s call, in this
    workspace. A lookup that errors counts as found-without-a-name: it is not a
    verdict."""
    if not isinstance(params, dict):
        return [], []
    from modules.tools.discovery.mission_targets import mission_targets
    from modules.tools.discovery.team_key_writes import member_targets
    from modules.tools.discovery.end_user_key_writes import card_targets as end_user_card

    from modules.tools.discovery.governance_key_writes import blueprint_targets
    from modules.tools.discovery.social_plan_cards import plan_card_targets
    from modules.tools.discovery.social_post_tool_key_rules import card_targets as social_post_card
    from modules.tools.discovery.knowledge_key_cards import knowledge_card_targets

    found, missing = mission_targets(db, workspace_id, params, action)  # FX-009: a mission, as its tool reads it
    found = [*found, *_named_on_a_keys_card(action, params)]  # PRD-299 W3: a key's outside call names its subject
    named, gone = plan_card_targets(db, workspace_id, action, params)  # PRD-299 W4: a Socials plan or topic
    found, missing = [*found, *named], [*missing, *gone]
    found = [*found, *member_targets(db, workspace_id, params, action)]  # PRD-299: a key's removal names its member
    found = [*found, *end_user_card(db, workspace_id, params, action)]  # PRD-299 W4: an end user's delete, erase
    named, gone = blueprint_targets(db, workspace_id, params, action)  # PRD-299: a key's blueprint card
    found, missing = [*found, *named], [*missing, *gone]
    named, gone = social_post_card(db, workspace_id, params, action)  # PRD-299 W4: a Socials post's delete
    found, missing = [*found, *named], [*missing, *gone]
    named, gone = knowledge_card_targets(db, workspace_id, params, action)  # PRD-299 W4: a code project, the graph
    found, missing = [*found, *named], [*missing, *gone]
    named, gone = _named_by_its_category(db, workspace_id, params, action)  # PRD-299 W4: a post, a site's pages
    found, missing = [*found, *named], [*missing, *gone]
    targets = {**_TARGETS, **_ACTION_TARGETS.get(action or "", {})}
    for param, (table, label, noun) in targets.items():
        raw = params.get(param)
        if raw in (None, ""):
            continue
        ident = _row_id(db, workspace_id, table, raw)
        if ident is None:
            missing.append(Target(param, raw, noun))
            continue
        try:
            row = db.execute(
                text(f"SELECT {label} FROM {table} WHERE id = :id AND workspace_id = CAST(:ws AS uuid)"),
                {"id": ident, "ws": str(workspace_id)},
            ).first()
            hidden = row is not None and _hidden(db, workspace_id, table, ident)
            why = _not_a_keys(db, workspace_id, table, ident) if row is not None else None
        except Exception:  # noqa: BLE001 — cannot tell: stage the card as before
            logger.warning("[subject-targets] could not look up %s %s", noun, ident, exc_info=True)
            found.append(Target(param, ident, noun))
            continue
        if row is None or hidden or why:
            missing.append(Target(param, ident, noun, why=why))
        else:
            name = str(row[0])[:NAME_CHARS] if row[0] is not None else None
            found.append(Target(param, ident, noun, name, _ticket_called(db, workspace_id, table, ident)))
    from modules.tools.discovery.agent_config_cards import named_on_the_card as agent_config_named
    from modules.tools.discovery.catalogue_key_cards import named_on_a_keys_card
    from modules.tools.discovery.knowledge_write_cards import named_on_the_card as knowledge_named

    found, missing = knowledge_named(db, workspace_id, params, action, found, missing)  # PRD-299 W4: knowledge
    found, missing = named_on_a_keys_card(db, workspace_id, params, action, found, missing)  # PRD-299 W3
    return agent_config_named(db, workspace_id, params, action, found, missing)  # PRD-299 W4: persona, plugins


def _named_on_a_keys_card(action: Optional[str], params: Dict[str, Any]) -> List[Target]:
    """PRD-299 Wave 3: on a server key's turn, what the card for a key's call that reaches outside the install
    names, when its parameters name no row (a repository and a code project, a business site). Each category's
    own module says it; empty on every other turn and for every other action."""
    from modules.tools.discovery.codegraph_key_writes import card_targets as code_graph_card
    from modules.tools.discovery.intake_key_writes import card_targets as site_scan_card

    return [*code_graph_card(action or "", params), *site_scan_card(action or "", params)]


def _named_by_its_category(db: Any, workspace_id: Any, params: Dict[str, Any],
                           action: Optional[str]) -> Tuple[List[Target], List[Target]]:
    """PRD-299 Wave 4: what a card names when its category's own module says it from a row its parameters name
    by an id this table does not read (a blog post's status change; a key's read of a site's pages)."""
    from modules.tools.discovery.blog_status_key_writes import card_targets as post_status_card
    from modules.tools.discovery.intake_scrape_key_writes import card_targets as site_pages_card

    found: List[Target] = []
    missing: List[Target] = []
    for namer in (post_status_card, site_pages_card):
        try:
            named, gone = namer(db, workspace_id, params, action)
        except Exception:  # noqa: BLE001 — logged; a card that cannot name what it asks about is not raised
            logger.exception("[subject-targets] could not name what %s acts on; nothing asked", action)
            named, gone = [], [Target("", None, "item", why=COULD_NOT_NAME)]
        found, missing = [*found, *named], [*missing, *gone]
    return found, missing


def names_a_ticket(action: Optional[str], param: str) -> bool:
    """Whether ``param`` of ``action``'s call names a board ticket (a scheduled task's
    ``task_id`` does not, P256-FIX-N13-7)."""
    entry = {**_TARGETS, **_ACTION_TARGETS.get(action or "", {})}.get(param)
    return entry is not None and entry[0] == TICKETS


def _row_id(db: Any, workspace_id: Any, table: str, raw: Any) -> Optional[int]:
    """The row a parameter names: its id, or for a ticket the ticket the ticket tools
    will act on (#0042, "0042" and 42 are its number, PRD-252 R4 and Gerard, 7 Oct),
    so the card names the ticket the call will change. None when it names no row."""
    from services.ticket_refs import ticket_id_named

    if table == TICKETS:
        return ticket_id_named(db, workspace_id, raw)[0]
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _a_follow_up(db: Any, workspace_id: Any, table: str, ident: int) -> bool:
    """Whether the scheduled task ``ident`` is a person's follow-up (PRD-268 K8)."""
    if table != SCHEDULED_TASKS:
        return False
    from services.scheduled_task_steps import DELIVER_FOLLOW_UP

    found = db.execute(_A_FOLLOW_UP, {"id": ident, "ws": str(workspace_id), "follow_up": DELIVER_FOLLOW_UP})
    return found.first() is not None


def _a_rooms_elsewhere(db: Any, workspace_id: Any, table: str, ident: int) -> bool:
    """Outside a room's turn, whether the scheduled task ``ident`` is a room's (PRD-289 §5.11: its members' alone,
    changed in the room or through a route; in the room's own turn ``room_schedules`` keeps a cancel to it)."""
    if table != SCHEDULED_TASKS or current_room_turn() is not None:
        return False
    from services.rooms.later_work_changes import a_rooms_task

    return a_rooms_task(db, workspace_id, ident)


def _a_document_the_key_may_not_read(db: Any, workspace_id: Any, table: str, ident: int) -> bool:
    """On a server key's turn (PRD-299 Wave 2), whether the document ``ident`` is one the key may not read: one
    a team limits or a person keeps (services/document_key_access.py). Nothing is asked about it."""
    from core.security.surface import server_key_turn

    if table != DOCUMENTS or not server_key_turn():
        return False
    from core.models import Document
    from services.document_key_access import reachable_clause

    found = db.query(Document.id).filter(Document.id == ident, Document.workspace_id == workspace_id,
                                         reachable_clause())
    return found.first() is None


def _not_a_keys(db: Any, workspace_id: Any, table: str, ident: int) -> Optional[str]:
    """On a server key's turn (PRD-299 Wave 2), why the agent ``ident`` is not the key's to act on: a
    protected one (``core.security.server_key_agents``), so nobody is asked about it. None otherwise."""
    from core.security.surface import server_key_turn

    if table != AGENTS or not server_key_turn():
        return None
    from core.security.server_key_agents import PROTECTED, key_agent_refusal

    refusal = key_agent_refusal(db, workspace_id, ident)
    return refusal[1] if refusal is not None and refusal[0] == PROTECTED else None


def _hidden(db: Any, workspace_id: Any, table: str, ident: int) -> bool:
    """Whether a row that exists names nothing this call may name: a person's follow-up, a room's task, or on a
    server key's turn (PRD-299 W2) a document the key may not read or a Playbook it may not change."""
    from core.security.playbook_key_targets import out_of_a_keys_reach

    return (_a_follow_up(db, workspace_id, table, ident) or _a_rooms_elsewhere(db, workspace_id, table, ident)
            or _a_document_the_key_may_not_read(db, workspace_id, table, ident)
            or out_of_a_keys_reach(db, workspace_id, table, ident))


def _ticket_called(db: Any, workspace_id: Any, table: str, ident: int) -> Optional[str]:
    if table != TICKETS:
        return None
    from services.ticket_numbers import ticket_label_for

    return ticket_label_for(db, workspace_id, ident)


# Params that identify WHAT an action will act on, in the order a person reads them. An approval
# card that says only "cancel a scheduled task" gives the operator nothing to decide on (night 1,
# 2026-09-18: the card named neither the id nor the title of the schedule it would cancel).
SUBJECT_PARAMS: Tuple[str, ...] = (
    "title", "name", "task_id", "agent_id", "document_id", "mission_id",
    "report_id", "id", "app_name", "query", "playbook_name",
)


def subject_line(params: Dict[str, Any]) -> str:
    """" on <what this will act on>", or "" when nothing identifies it: the card's subject
    when no looked-up target names one."""
    if not isinstance(params, dict):
        return ""
    named = [
        f"{key}={params[key]!r}"
        for key in SUBJECT_PARAMS
        if params.get(key) not in (None, "", [], {})
    ]
    return f" on {', '.join(named[:3])}" if named else ""


def named_subject(found: List[Target]) -> str:
    """ " on 'christmas-box-2026.csv' (document #716)", or "" when nothing is named."""
    parts = [f"'{t.name}' ({t.called})" if t.name else t.called for t in found]
    return f" on {', '.join(parts)}" if parts else ""


def missing_targets_error(action: str, missing: List[Target]) -> Dict[str, Any]:
    """The call's result when it names something that is not in the workspace (or, FX-009,
    names something its tool would refuse: the tool's own refusal)."""
    what = ", ".join(f"no {t.called}" for t in missing)
    told = " ".join(t.why for t in missing if t.why)
    return {
        "success": False,
        "error": told or (
            f"{what[0].upper()}{what[1:]} in this workspace — nothing was asked or done. "
            f"Look it up first (list or search), then call {action} with a real id."
        ),
        "missing_targets": [{"param": t.param, "id": t.ident, "kind": t.noun} for t in missing],
    }
