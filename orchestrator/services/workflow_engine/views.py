"""What the screens read: workflows, one workflow with its picture, runs, and one run with what it waits for.

Text that came from a ticket, a pull request or an agent is given as what a step ``found``, apart from what a card ``covers``,
which code wrote (rule 3)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Collection, Dict, List, Mapping, Optional, Tuple
from uuid import UUID

from sqlalchemy import func
from sqlalchemy.orm import Query, Session, defer

from core.auth.a_person import only_a_person
from core.models.approval_grants import ApprovalGrant, GrantStatus
from core.models.core import Agent
from core.models.workflow_definitions import DRAFT_OPEN, OPEN_STATES, PAUSED, WorkflowDefinition, WorkflowDraft, WorkflowRun, WorkflowVersion
from services.pdlc.approvals import get_approval_policy
from services.workflow_engine import approvals, by_itself, by_ticket, cards, changed, confirm, control, drafts, journal, people, repeat, standing, store, words
from services.workflow_engine.answers import said_yes
from services.workflow_engine.approval_independence import solo_workspace_warnings
from services.workflow_engine.format import Graph, MissingFact, rules, transform
from services.workflow_engine.format.asks import asks as approval_asks
from services.workflow_engine.checks import checks_to_read
from services.workflow_engine.compare import compare, follow
from services.workflow_engine.format.edit import editable
from services.workflow_engine.format.graph import signed
from services.workflow_engine.format.spec import ROLES, Body, Catalogue, Step
from services.workflow_engine.format.values import in_text, look_up
from services.workflow_engine.moving import COPY, Moving
from services.workflow_engine.origin import kept_elsewhere, module_is_off
from services.workflow_engine.people import People
from services.workflow_engine.picture import draw
from services.workflow_engine.picture.say import Say, kind_in_words

View = Dict[str, Any]
# What a step's entry shows as it is. The rest of an entry is the engine's own.
ITEMS_SHOWN = 50
_ENTRY = ("state", "began", "ended", "why", "since", "stuck", "error", "again_at")


# --- workflows --------------------------------------------------------------------------------------------------------------

def workflows(db: Session, workspace_id: UUID, *, archived: bool) -> List[View]:
    found = store.definitions(db, workspace_id, archived=archived)
    counts = dict(db.query(WorkflowRun.definition_id, func.count(WorkflowRun.id)).filter(
        WorkflowRun.workspace_id == workspace_id, WorkflowRun.state.in_(OPEN_STATES)).group_by(WorkflowRun.definition_id).all())
    latest = {run.definition_id: run for run in _rows(db).filter(WorkflowRun.workspace_id == workspace_id).order_by(
        WorkflowRun.definition_id, WorkflowRun.started_at.desc()).distinct(WorkflowRun.definition_id)}
    waiting = store.waiting(db, workspace_id, found)
    return [{
        "id": str(one.id), "name": one.name, "title": one.title, "version": one.latest_version, "waits": one.id in waiting, "updated_at": one.updated_at,
        "archived": one.archived_at is not None, "open_runs": counts.get(one.id, 0),
        "last_run": run_row(latest[one.id]) if one.id in latest else None,
    } for one in found]


def _approval_addresses(db: Session, workspace_id: UUID, body: Body) -> Dict[str, Optional[int]]:
    sources = [
        src
        for step in body.get("steps", ())
        if "approval" in step
        for ask in approval_asks(step["approval"])
        for src in ask.who
    ]
    addrs = people.addresses_in(sources)
    return people.find(db, workspace_id, addrs) if addrs else {}


def _approval_warnings_for(
    db: Session,
    workspace_id: UUID,
    body: Body,
    members: people.Members,
    checks: Any,
    policy_info: Dict[str, Any],
) -> List[str]:
    return solo_workspace_warnings(
        body,
        members,
        workspace_policy=policy_info["policy"],
        has_explicit_policy=not policy_info["is_default"],
        checks=checks,
        org_lock=policy_info["org_lock"],
        addresses=_approval_addresses(db, workspace_id, body),
    )


def workflow(db: Session, workspace_id: UUID, definition_id: UUID, number: Optional[int] = None, *, viewer: Optional[int] = None) -> View:
    found = store.definition(db, workspace_id, definition_id)
    shown, every = store.version(db, found, number), store.versions(db, found)
    names = people.names(db, {one for each in every for one in (each.saved_by, *confirm.let_run_by(each)) if one is not None})
    body, checks, runs = store.body_of(shown), checks_to_read(db, workspace_id), store.may_run(db, found)
    members, policy_info = people.members_of(db, workspace_id), get_approval_policy(db, workspace_id)
    approval_warnings = _approval_warnings_for(db, workspace_id, body, members, checks, policy_info)
    if runs is None:
        runs_approval_warnings: List[str] = []
    elif runs.version == shown.version:
        runs_approval_warnings = approval_warnings
    else:
        runs_approval_warnings = _approval_warnings_for(db, workspace_id, store.body_of(runs), members, checks, policy_info)
    return {
        "id": str(found.id), "name": found.name, "title": found.title, "archived": found.archived_at is not None,
        "version": shown.version, "latest_version": found.latest_version, "source": shown.source, "picture": draw(body, checks),
        "edits": editable(
            body,
            checks=checks,
            org_lock=policy_info["org_lock"],
            workspace_policy=policy_info["policy"],
            has_explicit_policy=not policy_info["is_default"],
        ),
        "approval_warnings": approval_warnings,
        "runs_approval_warnings": runs_approval_warnings,
        "approval_policy": policy_info,
        "drafts": [draft_row(one) for one in drafts.drafts(db, workspace_id, found.id)],
        "versions": [{"version": one.version, "note": one.note, "saved_at": one.saved_at, "saved_by": names.get(one.saved_by),
                      "digest": one.digest, "waits": confirm.waits(one, store.body_of(one), checks),
                      "let_run_by": words.listed([names.get(who, "someone who has left") for who in confirm.let_run_by(one)]) or None, "let_run_at": one.confirmed_at, "came_from": one.came_from} for one in every],
        "runs_version": runs.version if runs else None, "by_itself": by_itself.view(db, found, viewer),
        "kept_elsewhere": kept_elsewhere(db, workspace_id, found), "module_is_off": module_is_off(db, found),
        # What a start asks for. While a newer version waits, that is not what the picture says.
        "runs_head": (draw(store.body_of(runs), checks)["head"]) if runs else None,
        "waiting": _waiting(db, found, shown, runs, viewer) if confirm.waits(shown, body, checks) else None,
    }


def _waiting(db: Session, found: WorkflowDefinition, shown: WorkflowVersion, runs: Optional[WorkflowVersion], viewer: Optional[int]) -> View:
    """What the second person has to see before they say that this version may run: what it changes in the one that runs now."""
    since = runs if runs is not None and runs.version < shown.version else None
    checks, members = checks_to_read(db, found.workspace_id), people.members_of(db, found.workspace_id)
    seen, wrote = compare(store.body_of(since) if since else None, store.body_of(shown), checks), store.wrote(db, found, shown, checks)
    why = confirm.why_not(members, shown, wrote, viewer)
    return {"since": since.version if since else None, "changes": seen["changes"], "warnings": seen["warnings"], "may": why is None, "why_not": why,
            "written_by": confirm.names_of(db, wrote), "alone": why is None and wrote == [viewer],
            "said_yes": confirm.names_of(db, confirm.said_yes(shown)) if shown.yeses else None}


# --- drafts -----------------------------------------------------------------------------------------------------------------

def draft_row(found: WorkflowDraft) -> View:
    return {"id": str(found.id), "definition_id": str(found.definition_id) if found.definition_id else None, "based_on": found.based_on or None,
            "title": found.title, "note": found.note, "by_auto": found.by_auto, "created_at": found.created_at, "state": found.state}


def before_and_after(db: Session, found: WorkflowDraft) -> Tuple[Optional[Body], Body]:
    """The version that a draft changes, or nothing for a new workflow, and what the draft makes of it."""
    old = None
    if found.definition_id is not None and found.based_on:
        old = store.body_of(store.version(db, store.definition(db, found.workspace_id, found.definition_id), found.based_on))
    return old, store.body_in(found.source)


def draft(db: Session, workspace_id: UUID, draft_id: UUID) -> View:
    """One draft: its picture with what is new, changed and gone, the list in words, and each way in which it asks for less."""
    found = drafts.draft(db, workspace_id, draft_id)
    latest = store.definition(db, workspace_id, found.definition_id).latest_version if found.definition_id is not None else None
    old, body = before_and_after(db, found)
    made_for = people.names(db, {found.made_for} if found.made_for is not None else set()).get(found.made_for)
    checks = checks_to_read(db, workspace_id)
    policy_info = get_approval_policy(db, workspace_id)
    compared = compare(old, body, checks)
    solo_warnings = solo_workspace_warnings(
        body,
        people.members_of(db, workspace_id),
        workspace_policy=policy_info["policy"],
        has_explicit_policy=not policy_info["is_default"],
        checks=checks,
        org_lock=policy_info["org_lock"],
        addresses=_approval_addresses(db, workspace_id, body),
    )
    return {
        **draft_row(found), "source": found.source, "made_for": made_for, "closed": drafts.why_closed(found),
        "replaced_by": str(found.replaced_by) if found.replaced_by else None, "saved_version": found.saved_version,
        "out_of_date": latest if found.state == DRAFT_OPEN and found.based_on and latest != found.based_on else None,
        "edits": editable(
            body,
            checks=checks,
            org_lock=policy_info["org_lock"],
            workspace_policy=policy_info["policy"],
            has_explicit_policy=not policy_info["is_default"],
        ) if found.state == DRAFT_OPEN else {},
        "approval_warnings": solo_warnings,
        **compared,
    }


def _simulate_transforms(body: Body, given: Mapping[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """Run deterministic ``transform`` steps during what-if simulation when their inputs are known."""
    graph = Graph(body)
    known: Dict[str, Any] = {k: v for k, v in given.items() if "." not in k}
    effective: Dict[str, Any] = dict(given)
    transformed: Dict[str, Dict[str, Any]] = {}
    skipped: set[str] = set()
    for one in graph.order:
        step = graph.steps[one]
        after = step.get("after", [])
        if after and all(dep in skipped for dep in after):
            skipped.add(one)
            continue
        if "when" in step:
            try:
                if not rules.holds(step["when"], lambda p: look_up(p, {**effective, **known})):
                    skipped.add(one)
                    continue
            except (MissingFact, KeyError, ValueError, TypeError):
                continue
        if "transform" not in step:
            continue
        try:
            outputs = transform.evaluate_step(step["transform"], step["gives"], known)
        except (transform.TransformError, transform.TransformCompileError, ValueError, TypeError):
            continue
        known[one] = outputs
        transformed[one] = outputs
        for k, v in outputs.items():
            effective[f"{one}.{k}"] = v
    return effective, transformed


def path(body: Body, checks: Catalogue, given: Mapping[str, Any]) -> View:
    """The way that a case takes. Deterministic ``transform`` steps execute and feed downstream ``when:`` rules."""
    say = Say(body, checks)
    effective, transformed = _simulate_transforms(body, given)
    questions, case, ran = follow(body, checks, effective)
    return {
        "ran": [step["id"] for step in body["steps"] if step["id"] in ran],
        "skipped": [step["id"] for step in body["steps"] if step["id"] not in ran],
        "transformed": transformed,
        "questions": [
            {
                "path": one.path,
                "label": say.name(one.path),
                "values": [{"value": value, "says": in_text(value)} for value in one.values],
                "taken": case[one.path],
            }
            for one in questions
        ],
    }


# --- runs -------------------------------------------------------------------------------------------------------------------

def _rows(db: Session) -> Query:
    """Runs without what only the page of one run shows, because a list reads many."""
    return db.query(WorkflowRun).options(defer(WorkflowRun.record), defer(WorkflowRun.facts), defer(WorkflowRun.agents))


def run_row(run: WorkflowRun) -> View:
    return {
        "id": str(run.id), "definition_id": str(run.definition_id), "version": run.version, "title": run.title, "about": run.about,
        "state": run.state, "outcome": run.outcome, "started_at": run.started_at, "ended_at": run.ended_at,
        "waiting_since": run.waiting_since, "waits": run.waits, "stuck": any(wait.get("stuck") for wait in run.waits),
    }


def runs(db: Session, workspace_id: UUID, *, definition_id: Optional[UUID], is_open: bool, limit: int, offset: int) -> List[View]:
    """Open runs with the longest wait first, or ended ones with the latest first."""
    query = _rows(db).filter(WorkflowRun.workspace_id == workspace_id)
    query = query.filter(WorkflowRun.state.in_(OPEN_STATES) if is_open else WorkflowRun.state.notin_(OPEN_STATES))
    if definition_id is not None:
        query = query.filter(WorkflowRun.definition_id == definition_id)
    first = WorkflowRun.waiting_since.asc().nullslast() if is_open else WorkflowRun.ended_at.desc()
    return [run_row(run) for run in query.order_by(first, WorkflowRun.started_at.desc(), WorkflowRun.id).offset(offset).limit(limit)]


def run(db: Session, workspace_id: UUID, run_id: UUID, reader: Optional[int]) -> View:
    """One run on its picture. It reads no Mission, so it opens the same after the Mission is gone. ``reader`` is the person
    who looks, if a person does: each card says whether it is theirs."""
    found = db.query(WorkflowRun).filter(WorkflowRun.id == run_id, WorkflowRun.workspace_id == workspace_id).first()
    if found is None:
        raise control.NoRun("There is no such run here.")
    version = db.get(WorkflowVersion, (found.definition_id, found.version))
    moving = Moving(db, found, None, store.body_of(version), datetime.now(timezone.utc))  # nothing is moved: it is only read
    return _Run(moving, reader).view(db.get(WorkflowDefinition, found.definition_id).latest_version)


class _Run:
    def __init__(self, moving: Moving, reader: Optional[int]) -> None:
        self.moving, self.run, self.reader, self.db = moving, moving.run, reader, moving.db
        self.is_open = self.run.state in OPEN_STATES
        self.cards = cards.cards_of(self.db, self.run, moving.all_steps())
        self.names = people.names(self.db, self._everyone())
        self.agents = dict(self.db.query(Agent.id, Agent.name).filter(Agent.id.in_(list(self.run.agents.values()))).all())

    def _everyone(self) -> Collection[int]:
        entries = journal.steps(self.run).values()
        found = {self.run.started_by, *(entry.get("said_by") for entry in entries), *(entry.get("acts_for") for entry in entries)}
        found |= {one["by"] for entry in entries for one in entry.get("approvals", [])}
        found |= {cards.answered_by(card) for card in self.cards} | {people.person_in(card.revoked_by) for card in self.cards} | set(self.moving.members.roles if self._is_admin() else ())
        return {one for one in found if one is not None}

    def _is_admin(self) -> bool:
        return self.reader is not None and People(self.moving.members, {}).fits(self.reader, f"role:{ROLES[1]}")

    def view(self, latest_version: int) -> View:
        run, facts = self.run, self.moving.body["facts"]
        return {
            **run_row(run), "latest_version": latest_version, "mission_id": str(run.mission_id) if run.mission_id else None,
            "started_by": self._name(run.started_by), "because": run.because, "picture": draw(self.moving.body, self.moving.checks),
            "facts": [{"label": words.plain(name), "value": run.facts.get(name)} for name in facts],
            "steps": {one: self._step(one) for one in self.moving.graph.order},
            "cards": self._open_cards(), "changed": changed.listed(self.moving),
            "paused_because": self._paused() if run.state == PAUSED else None,
            "people": self._people(),
        }

    def _paused(self) -> str:
        """Why, and what a pause cannot hold up: people sign a change on its own card."""
        asked = [self.moving.step(one)["title"] for one, entry in journal.steps(self.run).items() if entry.get("unsettled") and entry.get("state") not in journal.OVER
                 and signed(self.moving.step(one), self.moving.checks)]
        why = self.run.record.get(journal.PAUSED_BECAUSE) or "Paused"
        return f"{why}. {words.listed(asked)}: the change can still be signed and made. Stop the run to take it back" if asked else why

    def _name(self, person: Optional[int]) -> Optional[str]:
        return self.names.get(person, "someone who has left") if person is not None else None

    def _people(self) -> List[View]:
        """Whom an owner or admin can name as a stand-in."""
        return [{"id": one, "name": self._name(one)} for one in sorted(self.moving.members.roles)] if self._is_admin() else []

    def _step(self, one: str) -> View:
        entry = self.moving.entry(one)
        step = self.moving.step(one)
        return {**{name: entry[name] for name in _ENTRY if name in entry}, "by": self._by(one, entry), "found": self._found(one),
                "approvals": [self._yes(yes) for yes in entry.get("approvals", [])], "tickets": self._tickets(step),
                "items": self._items(one, entry) if "items" in entry else None,
                "repeat": self._repeat(one, step, entry) if "repeat" in step else None}

    def _repeat(self, one: str, step: Step, entry: Mapping[str, Any]) -> View:
        """Live attempt counter and collapsible per-attempt history for a bounded ``repeat`` step."""
        rep = step["repeat"]
        max_attempts = int(entry.get("max_attempts") or rep["max_attempts"])
        current = int(entry.get("attempt") or 0)
        by_num: Dict[int, Dict[str, Any]] = {
            int(item["attempt"]): {"attempt": int(item["attempt"]), "state": item.get("state"), "error": item.get("error") or None, "steps": {}}
            for item in (entry.get("attempts") or ())
            if isinstance(item, Mapping) and "attempt" in item
        }
        for key in repeat.attempt_entries(self.run, one):
            parsed = repeat.parse_attempt_key(key)
            if parsed is None or COPY in key:
                continue
            _, att_num, inner_id = parsed
            bucket = by_num.setdefault(att_num, {"attempt": att_num, "state": journal.WORKING, "error": None, "steps": {}})
            inner_entry = self.moving.entry(key)
            bucket["steps"][inner_id] = {
                "title": self.moving.step(key)["title"],
                **{name: inner_entry[name] for name in _ENTRY if name in inner_entry},
                "by": self._by(key, inner_entry),
                "found": self._found(key),
            }
        return {
            "attempt": current,
            "max_attempts": max_attempts,
            "attempts": [by_num[num] for num in sorted(by_num)],
        }

    def _items(self, one: str, entry: Mapping[str, Any]) -> View:
        """How far a step is that is done once for each thing in a list. Those that failed or wait come first, and say why."""
        copies = [(number, self.moving.entry(copy)) for number, copy in enumerate(self.moving.copies(one))]
        rows = [{"item": in_text(entry["items"][number]), "state": copy.get("state"), "why": copy.get("why"),
                 "found": self._found(f"{one}{COPY}{number}")} for number, copy in copies]
        order = {journal.FAILED: 0, journal.WAITING: 1, journal.WORKING: 2, journal.STOPPED: 3, None: 5}
        return {"of": len(rows), "done": sum(row["state"] == journal.DONE for row in rows), "failed": sum(row["state"] == journal.FAILED for row in rows),
                "rows": sorted(rows, key=lambda row: order.get(row["state"], 4))[:ITEMS_SHOWN]}

    def _tickets(self, step: Step) -> List[View]:
        """What each ticket of an approval said last, and what it is short of. And each standing rule, while it is asked for."""
        return [{"says": said.says, "short_of": said.why, "at": said.reading.at if said.reading else None,
                 "set_by": words.listed(said.reading.gave["set_by"]) if said.reading and said.reading.answered else "",
                 "found": [{"label": words.plain(name), "value": said.reading.gave["gave"][name]} for name in self.moving.checks[said.ask.check].gives
                           if name in said.reading.gave["gave"]] if said.reading and said.reading.answered else []}
                for said in (by_ticket.last_said(self.moving, step) if "approval" in step else ())] + [
            {"says": said.says, "short_of": said.why, "at": None, "set_by": "", "found": []}
            for said in (standing.said(self.moving, step, approvals.covers(self.moving, step["id"])) if self._is_asked(step) else ())]

    def _is_asked(self, step: Step) -> bool:
        """An approval that is being asked for now. What a rule says at another time is of no use to anybody."""
        return "approval" in step and self.is_open and self.moving.state(step["id"]) == journal.WAITING

    def _by(self, one: str, entry: Mapping[str, Any]) -> Optional[str]:
        """Who or what did the step."""
        akey = repeat.agent_key(one)
        if akey in self.run.agents:
            return self.agents.get(self.run.agents[akey], "an agent that is no longer here")
        return self._name(entry.get("said_by") or entry.get("acts_for"))

    def _found(self, one: str) -> List[View]:
        """What a check, an agent or a person answered. An approval has its own list, and a wait finds nothing."""
        step, entry = self.moving.step(one), self.moving.entry(one)
        if "approval" in step or "wait" in step:
            return []
        if "items" in entry:  # each has a row of its own (``_items``)
            return []
        if entry.get("missed"):
            nobody = words.listed([words.all_of(source) for source in entry["missed"]])
            return [{"label": "told", "value": entry["gave"]["told"] or "nobody"}, {"label": "no one here is", "value": nobody}]
        gave = entry.get("answer") or entry.get("so_far") or entry.get("gave") or {}
        return [{"label": words.plain(name), "value": value} for name, value in self._as_written(one, gave) if not (name == "by" and "people" in step)]

    def _of_each(self, one: str) -> List[View]:
        """All that a step found that is done once for each thing in a list, one line for each. Somebody has to answer on it."""
        items = self.moving.entry(one).get("items")
        if items == []:
            return [{"label": "done for", "value": "nothing, because the list was empty"}]
        return [{"label": in_text(item), "value": self._in_one_line(copy)} for item, copy in zip(items or (), self.moving.copies(one))]

    def _in_one_line(self, copy: str) -> str:
        found, entry = self._found(copy), self.moving.entry(copy)
        if entry.get("state") != journal.DONE:
            return str(entry.get("why") or "not done")
        return in_text(found[0]["value"]) if len(found) == 1 else in_text({one["label"]: one["value"] for one in found}) or "done"

    def _as_written(self, one: str, parts: Mapping[str, Any]) -> List[Tuple[str, Any]]:
        """``parts`` in the order that the file, or the check, names them. The database keeps none."""
        step = self.moving.step(one)
        order = list(self.moving.checks[step["check"]].gives if "check" in step else step.get("gives", ()))
        return sorted(parts.items(), key=lambda part: order.index(part[0]) if part[0] in order else len(order))

    def _yes(self, yes: Mapping[str, Any]) -> View:
        card = next((one for one in self.cards if one.id == yes["card"]), None)
        stands = self.is_open and card is not None and card.status == GrantStatus.GRANTED.value
        return {"card": yes["card"], "by": self._name(yes["by"]), "at": yes["at"], "for": words.some(yes["from"]),
                "reason": card.details.get("reason") if card is not None else None, "taken_back": self._taken_back(card),
                "approval_mode": yes.get("approval_mode"),
                "self_approved": bool(yes.get("self_approved")),
                "policy_at_time": yes.get("policy_at_time"),
                "org_lock_enforced": bool(yes.get("org_lock_enforced")),
                "can_take_back": stands and self.reader is not None and (yes["by"] == self.reader or self._is_admin())}

    def _taken_back(self, card: Optional[ApprovalGrant]) -> Optional[View]:
        if card is None or card.status != GrantStatus.REVOKED.value:
            return None
        return {"by": self._name(people.person_in(card.revoked_by)), "at": card.revoked_at}

    def _open_cards(self) -> List[View]:
        """What the run asks now. When one approval still needs several people of the same sort, that is one card that says how
        many: the reader's own yes is the same whichever of them it goes to."""
        found: Dict[Tuple[str, str], List[ApprovalGrant]] = {}
        for card in self.cards if self.is_open else ():
            if cards.is_open(card):
                found.setdefault((card.details["step"], card.details.get("part") or str(card.id)), []).append(card)
        return [{**self._card(alike[0]), "still_needed": len(alike)} for alike in found.values()]

    def _card(self, card: ApprovalGrant) -> View:
        details, everyone = card.details, cards.people_for(self.moving.members, card)
        already = said_yes(self.db, self.run, card)
        why_not = only_a_person() if self.reader is None else cards.refusal(
            everyone, card, self.reader, already)
        named = details.get("stand_in")
        return {
            "id": card.id, "step": details["step"], "sort": details["sort"], "opened": details["opened"],
            "from": words.some(details["from"]), "yours": why_not is None, "why_not": why_not,
            "covers": [self._change(one) for one in details.get("covers") or []], "does": details.get("does"),
            "says": details.get("says"), "error": details.get("error"), "gone": details.get("gone"), "valid_for": details.get("valid_for"),
            "gives": [{"name": name, "label": words.plain(name), "kind": kind, "says": kind_in_words(kind)}
                      for name, kind in self._as_written(details["step"], details.get("gives") or {})],
            "found": self._before(details["step"]), "stand_in": self._name(named["person"]) if named else None,
            "can_name_stand_in": bool(details.get("people")) and self._is_admin(),
        }

    def _change(self, change: Mapping[str, Any]) -> View:
        return {"says": change["says"], "does": change.get("does"),
                "inputs": [{"label": words.path_in_words(name), "value": value} for name, value in (change.get("inputs") or {}).items()]}

    def _before(self, one: str) -> List[View]:
        """What the steps before it found, to read before answering."""
        graph = self.moving.graph
        outer = repeat.outer_id(one)
        found = [(other, self._of_each(other) or self._found(other)) for other in graph.order if other in graph.before(outer)]
        return [{"step": graph.steps[other]["title"], "by": self._by(other, self.moving.entry(other)), "found": lines}
                for other, lines in found if lines]
