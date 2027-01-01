"""Changes in words, for the front page and for a change's own page: the same words in both.

``told`` loads what the words need for many runs at once, in a fixed number of queries. It reads only: nothing here may write,
flush or fill in a run's record (``cards.policy_snapshot_for_run`` does, so it is not used)."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Any, Collection, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple
from uuid import UUID

from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from core import editions
from core.models.approval_grants import SUBJECT_WORKFLOW_STEP, ApprovalGrant
from core.models.change_proposals import ChangeProposal
from core.models.core import BoardTask
from core.models.pdlc_approvals import UserGithubLink
from core.models.pdlc_apps import PdlcApp
from core.models.pdlc_environments import ENV_STATUS_LIVE, GUARDRAIL_LIVE, PROMOTION_STATUS_LIVE, PdlcAppEnvironment, PdlcEnvironmentPromotion
from core.models.pdlc_releases import PdlcRelease
from core.models.workflow_definitions import OPEN_STATES, WorkflowDefinition, WorkflowRun
from core.services.approval_grants import is_authorising
from core.services.notification_links import PAGES
from core.workspaces.audit import AuditLog
from services.pdlc.app_check import settings_mark
from services.pdlc import change_facts, plain_checks, plain_words
from services.pdlc.change_facts import QUESTION_STEPS, SENT_BACK_ACTION, LivePull, Rows, facts_in, facts_of, github_maker, pull_of
from services.pdlc.change_proof import _extract_check, _pr_url_for, _step_answer, _step_entry, _workflow_kind, build_change_proof
from services.pdlc.plain_text import plain
from services.pdlc.plain_words import APPROVAL, PROVE, RELEASE, TICKET, Card, ChangeFacts, Reader, Said
from services.pdlc.prove_pr import PROVE_PR_WORKFLOW_NAME
from services.pdlc.review_attestation import ATTESTATION_ACTION, ATTESTATION_RESOURCE_TYPE
from services.pdlc.scorecard import _resolve_repo_pull_shas
from services.workflow_engine import cards, journal, people, standing
from services.workflow_engine.approval_independence import pdlc_risk_sensitivity, stricter_org_lock, stricter_sensitivity
from services.workflow_engine.people import Members, person_in

# The app, its repository, and the number of the pull request. Several apps can share a repository.
PullKey = Tuple[str, str, str]
_SIGN_IN = "Sign in to answer this."
_OTHER = "It needs someone else in your workspace to say yes."
_ANSWERS = {cards.APPROVAL: "yes", cards.WORK: "done"}


@dataclass(frozen=True)
class Viewer:
    """Who reads. ``may_run``: whether the route's own rules let them start and send back checks."""

    person: Optional[int]
    may_run: bool = False
    # May change the apps' settings, and check an app's main version.
    may_edit: bool = False


class Told(NamedTuple):
    run: WorkflowRun
    rows: Rows
    facts: ChangeFacts
    reader: Reader
    said: Said
    words: Dict[str, Any]


# --- one query for each kind of row -------------------------------------------------------------------------------------------

def _app_ref(run: WorkflowRun) -> str:
    return str(facts_in(run).get("app") or facts_in(run).get("repo") or "").strip()


def apps_named(apps: Sequence[PdlcApp], ref: str) -> List[PdlcApp]:
    """The apps that a run's own word for its app fits: an id, a repository or a name. More than one: it is not clear which."""
    fits = ((lambda app: str(app.id) == ref.lower()), (lambda app: app.repository.lower() == ref.lower()), (lambda app: app.name == ref))
    return next((found for fit in fits if (found := [app for app in apps if fit(app)])), [])


def app_key(run: WorkflowRun, apps: Sequence[PdlcApp]) -> Optional[str]:
    """Whose run it is: an app's id, or the run's own word for an app that is gone. None when it is not clear, so it is nobody's."""
    ref = _app_ref(run)
    found = apps_named(apps, ref)
    return (str(found[0].id) if found else ref.lower() or None) if len(found) < 2 else None


def apps_in(db: Session, workspace_id: UUID) -> List[PdlcApp]:
    return db.query(PdlcApp).filter(PdlcApp.workspace_id == workspace_id).order_by(PdlcApp.name, PdlcApp.id).all()


def _sources(db: Session, workspace_id: UUID, runs: Sequence[WorkflowRun]) -> Dict[UUID, WorkflowRun]:
    """For each release run, the run whose build it releases."""
    wanted: Dict[UUID, UUID] = {}
    for run in runs:
        if _workflow_kind(run) == RELEASE:
            raw = change_facts.because_of(run).get("source_run_id") or facts_in(run).get("source-run")
            try:
                wanted[run.id] = UUID(str(raw))
            except ValueError:
                continue
    if not wanted:
        return {}
    found = {one.id: one for one in db.query(WorkflowRun).filter(
        WorkflowRun.workspace_id == workspace_id, WorkflowRun.id.in_(set(wanted.values()))).all()}
    return {run_id: found[source] for run_id, source in wanted.items() if source in found}


def _cards(db: Session, workspace_id: UUID, runs: Sequence[WorkflowRun]) -> Dict[UUID, List[ApprovalGrant]]:
    asked: Dict[str, UUID] = {}
    for run in runs:
        steps = {step for step, entry in journal.steps(run).items() if isinstance(entry, Mapping) and entry.get("asked")}
        asked.update({cards.subject_id(run.id, step): run.id for step in {*QUESTION_STEPS, *steps}})
    found: Dict[UUID, List[ApprovalGrant]] = defaultdict(list)
    if asked:
        for card in db.query(ApprovalGrant).filter(
            ApprovalGrant.workspace_id == workspace_id, ApprovalGrant.subject_type == SUBJECT_WORKFLOW_STEP,
            ApprovalGrant.subject_id.in_(list(asked))).order_by(ApprovalGrant.id).all():
            found[asked[card.subject_id]].append(card)
    return found


def _uuids(raw: Iterable[Any]) -> Dict[str, UUID]:
    found = {}
    for one in raw:
        try:
            found[str(one)] = UUID(str(one))
        except ValueError:
            continue
    return found


def _reviews(db: Session, workspace_id: UUID, runs: Sequence[WorkflowRun]) -> Dict[UUID, AuditLog]:
    """The review that the scorecard reads for each run (``scorecard._find_attestation_row``), in three queries for all of them."""
    events, reviews, pulls = {}, {}, {}
    for run in runs:
        answer = _step_answer(_step_entry(run, "final-head-review"))
        event, review = (str(answer.get(name) or "").strip() for name in ("attestation_event_id", "review_run_id"))
        repo, pull = _resolve_repo_pull_shas(run)[:2]
        if event:
            events[run.id] = event
        elif review:
            reviews[run.id] = review
        elif repo and pull is not None:
            pulls[run.id] = f"{repo}#{pull}"
    base = db.query(AuditLog).filter(
        AuditLog.workspace_id == workspace_id, AuditLog.action == ATTESTATION_ACTION, AuditLog.resource_type == ATTESTATION_RESOURCE_TYPE)
    found: Dict[UUID, AuditLog] = {}
    if ids := _uuids(events.values()):
        rows = {str(row.event_id): row for row in base.filter(AuditLog.event_id.in_(list(ids.values()))).all()}
        found.update({run: rows[str(ids[raw])] for run, raw in events.items() if raw in ids and str(ids[raw]) in rows})
    for wanted, column in ((reviews, AuditLog.details["run_id"].astext), (pulls, func.regexp_replace(
            func.split_part(AuditLog.resource_id, "@", 1), "^(github|gitlab):", ""))):
        if wanted:
            newest = base.filter(column.in_(set(wanted.values()))).distinct(column).order_by(
                column, AuditLog.created_at.desc(), AuditLog.id.desc()).add_columns(column).all()
            rows = {name: row for row, name in newest}
            found.update({run: rows[name] for run, name in wanted.items() if name in rows})
    return found


def _releases(db: Session, workspace_id: UUID, runs: Sequence[WorkflowRun]) -> Dict[UUID, Dict[str, Any]]:
    """The newest release of each run's build, with the changes that carry it out and take it back."""
    ids = [run.id for run in runs]
    rows = db.query(PdlcRelease).filter(PdlcRelease.workspace_id == workspace_id, or_(
        PdlcRelease.source_run_id.in_(ids), PdlcRelease.release_run_id.in_(ids))).order_by(PdlcRelease.created_at, PdlcRelease.id).all()
    named = {one for row in rows for one in (row.change_proposal_id, row.rollback_proposal_id) if one is not None}
    changes = {one.id: one for one in db.query(ChangeProposal).filter(
        ChangeProposal.workspace_id == workspace_id, ChangeProposal.id.in_(named)).all()} if named else {}
    found: Dict[UUID, Dict[str, Any]] = {}
    for row in rows:
        for run_id in (row.source_run_id, row.release_run_id):
            if run_id is not None:
                found[run_id] = {"release": row, "proposal": changes.get(row.change_proposal_id), "rollback": changes.get(row.rollback_proposal_id)}
    return found


def key_of(run: WorkflowRun, apps: Sequence[PdlcApp]) -> Optional[str]:
    """One version of one pull request, for one app, as the row of a sending back names it."""
    app, (repo, pull, _base, commit, _branch) = app_key(run, apps), _resolve_repo_pull_shas(run)
    return f"{app}:{repo}#{pull}@{commit}".lower() if app and repo and pull is not None and commit else None


def sent_back_rows(db: Session, workspace_id: UUID, keys: Collection[str]) -> Dict[str, AuditLog]:
    if not keys:
        return {}
    rows = db.query(AuditLog).filter(
        AuditLog.workspace_id == workspace_id, AuditLog.action == SENT_BACK_ACTION, AuditLog.details["change"].astext.in_(set(keys)),
    ).order_by(AuditLog.created_at, AuditLog.id).all()
    return {str(row.details["change"]): row for row in rows}


def pull_key(run: WorkflowRun, apps: Sequence[PdlcApp]) -> Optional[PullKey]:
    app, repo, pull = app_key(run, apps), str(facts_in(run).get("repo") or "").lower(), pull_of(run)
    return (app, repo, str(pull)) if app and repo and pull is not None else None


def newest_checks(db: Session, workspace_id: UUID, pulls: Collection[PullKey], apps: Sequence[PdlcApp]) -> Dict[PullKey, WorkflowRun]:
    """The newest check of each pull request for each app. A newer one replaces the older ones, whatever it found."""
    if not pulls:
        return {}
    repo, number = func.lower(WorkflowRun.facts["repo"].astext), WorkflowRun.facts["pull"].astext
    named = WorkflowRun.facts["app"].astext  # An app can be named in more than one way, so the newest of each is compared below.
    rows = db.query(WorkflowRun).join(WorkflowDefinition, WorkflowDefinition.id == WorkflowRun.definition_id).filter(
        WorkflowRun.workspace_id == workspace_id, WorkflowDefinition.workspace_id == workspace_id, WorkflowDefinition.name == PROVE_PR_WORKFLOW_NAME,
        repo.in_({one for _app, one, _number in pulls}), number.in_({one for _app, _repo, one in pulls}),
    ).distinct(repo, number, named).order_by(repo, number, named, WorkflowRun.started_at.desc(), WorkflowRun.id.desc()).all()
    return {key: run for run in sorted(rows, key=lambda one: one.started_at) if (key := pull_key(run, apps)) is not None and key in pulls}


def _replaced_by(run: WorkflowRun, key: Optional[PullKey], newest: Mapping[PullKey, WorkflowRun]) -> Optional[UUID]:
    kind = _workflow_kind(run)
    latest = newest.get(key) if key is not None else None
    if latest is None or latest.id == run.id or latest.started_at < run.started_at:
        return None
    return latest.id if kind == PROVE or (kind == TICKET and run.state not in OPEN_STATES) else None


def _ticket_ids(runs: Sequence[WorkflowRun], releases: Mapping[UUID, Mapping[str, Any]]) -> Dict[UUID, int]:
    found = {}
    for run in runs:
        kind, proposal = _workflow_kind(run), releases.get(run.id, {}).get("proposal")
        raw = change_facts.because_of(run).get("ticket_id") if kind == TICKET else proposal.task_id if kind == RELEASE and proposal is not None else None
        if isinstance(raw, int) and not isinstance(raw, bool):
            found[run.id] = raw
    return found


def _tickets(db: Session, workspace_id: UUID, wanted: Mapping[UUID, int]) -> Dict[UUID, Tuple[int, str]]:
    if not wanted:
        return {}
    there = {row.id: (row.id, row.status) for row in db.query(BoardTask.id, BoardTask.status).filter(
        BoardTask.workspace_id == workspace_id, BoardTask.id.in_(set(wanted.values()))).all()}
    return {run: there[ticket] for run, ticket in wanted.items() if ticket in there}


def _on_a_test_copy(db: Session, workspace_id: UUID, runs: Sequence[WorkflowRun]) -> Set[UUID]:
    """Runs whose build is what a place that is not the live one runs now."""
    rows = db.query(PdlcEnvironmentPromotion.source_run_id).join(
        PdlcAppEnvironment, PdlcAppEnvironment.id == PdlcEnvironmentPromotion.environment_id).filter(
        PdlcEnvironmentPromotion.workspace_id == workspace_id, PdlcEnvironmentPromotion.source_run_id.in_([run.id for run in runs]),
        PdlcEnvironmentPromotion.status == PROMOTION_STATUS_LIVE, PdlcAppEnvironment.status == ENV_STATUS_LIVE,
        PdlcAppEnvironment.guardrail_mode != GUARDRAIL_LIVE, PdlcAppEnvironment.last_deployed_digest == PdlcEnvironmentPromotion.image_digest)
    return {run_id for (run_id,) in rows}


def _makers(db: Session, workspace_id: UUID, runs: Sequence[WorkflowRun]) -> Dict[str, int]:
    logins = {login.lower() for run in runs if (login := github_maker(run))}
    if not logins:
        return {}
    name = func.lower(UserGithubLink.github_login)
    return {login: int(person) for login, person in db.query(name, UserGithubLink.user_id).filter(
        UserGithubLink.workspace_id == workspace_id, name.in_(logins)).all()}


def linked_names(db: Session, workspace_id: UUID, logins: Iterable[str]) -> Dict[str, str]:
    """GitHub names in small letters, with what to call the member who has each."""
    name, wanted = func.lower(UserGithubLink.github_login), {one.lower() for one in logins if one}
    if not wanted:
        return {}
    linked = dict(db.query(name, UserGithubLink.user_id).filter(UserGithubLink.workspace_id == workspace_id, name.in_(wanted)).all())
    called = people.names(db, set(linked.values()))
    return {login: called[person] for login, person in linked.items() if person in called}


def _people_in(runs: Sequence[WorkflowRun], found: Iterable[Rows]) -> Set[int]:
    wanted = {run.started_by for run in runs}
    for rows in found:
        wanted.update(person_in(ref) for card in rows.cards for ref in (card.granted_by, card.revoked_by))
        wanted.add(rows.sent_back.user_id if rows.sent_back is not None else None)
    return {int(one) for one in wanted if one is not None}


def load(db: Session, workspace_id: UUID, runs: Sequence[WorkflowRun], apps: Sequence[PdlcApp]) -> Dict[UUID, Rows]:
    if not runs:
        return {}
    sources, asked, reviews = (find(db, workspace_id, runs) for find in (_sources, _cards, _reviews))
    releases, on_copy = _releases(db, workspace_id, runs), _on_a_test_copy(db, workspace_id, runs)
    tickets = _tickets(db, workspace_id, _ticket_ids(runs, releases))
    versions, pulls = {run.id: key_of(run, apps) for run in runs}, {run.id: pull_key(run, apps) for run in runs}
    sent = sent_back_rows(db, workspace_id, {key for key in versions.values() if key})
    newest = newest_checks(db, workspace_id, {key for key in pulls.values() if key}, apps)
    fits = {run.id: apps_named(apps, _app_ref(run)) for run in runs}
    found = {run.id: Rows(
        app=fits[run.id][0] if len(fits[run.id]) == 1 else None, is_app_clear=len(fits[run.id]) < 2, cards=asked.get(run.id, ()), review=reviews.get(run.id),
        sent_back=sent.get(versions[run.id] or ""), source=sources.get(run.id), newest_check=_replaced_by(run, pulls[run.id], newest), test_copy=run.id in on_copy,
        ticket=tickets.get(run.id), **releases.get(run.id, {})) for run in runs}
    makers = _makers(db, workspace_id, runs)
    names = people.names(db, _people_in(runs, found.values()) | set(makers.values()))
    called = {login: names[person] for login, person in makers.items() if person in names}
    made = {run.id: makers.get((github_maker(run) or "").lower()) for run in runs}
    return {run_id: replace(rows, names=names, makers=called, maker_id=made[run_id]) for run_id, rows in found.items()}


# --- the question that a run asks ------------------------------------------------------------------------------------------------

def _refusal_words(said: str) -> str:
    if said == cards.ASKED:
        return "You made or started this change, so someone else has to approve it."
    if said.startswith("You have already said yes"):
        return "You said yes already. It needs one more person."
    return plain(said) or _OTHER


def _refusal(db: Session, run: WorkflowRun, card: ApprovalGrant, beside: Sequence[ApprovalGrant], members: Members, person: int) -> Optional[str]:
    """Why this person may not answer it, by the rules of ``answers.answer``, without writing the run's policy down."""
    record = run.record if isinstance(run.record, Mapping) else {}
    kept = record.get("approval_policy_snapshot")
    lock = stricter_org_lock(kept.get("org_lock") if isinstance(kept, Mapping) else None, editions.current().independent_approval_lock)
    said_yes: Set[int] = set()
    sensitivity = None
    if card.details.get("sort") == cards.APPROVAL:
        stored = card.details.get("step_sensitivity")
        sensitivity = stricter_sensitivity(stored, pdlc_risk_sensitivity(record)) if stored else cards.card_sensitivity(db, run, card)
        said_yes = {by for one in beside if one.id != card.id and is_authorising(one) and (by := cards.answered_by(one)) is not None}
        if rules := card.details.get("rules"):
            said_yes |= standing.turned_on_by(db, run.workspace_id, rules)
    said = cards.refusal(cards.people_for(members, card), card, person, said_yes, sensitivity=sensitivity, org_lock=lock)
    return _refusal_words(said) if said is not None else None


def _must_confirm(run: WorkflowRun, card: ApprovalGrant) -> bool:
    """An author without a link to a member may be the one who approves, so they say that they are not."""
    if card.details.get("sort") != cards.APPROVAL or not card.details.get("unlinked_authors"):
        return False
    stored = card.details.get("step_sensitivity") or pdlc_risk_sensitivity(run.record)
    sensitivity = stricter_sensitivity(stored, pdlc_risk_sensitivity(run.record))
    return not cards.effective_card_asker_may(card.details, sensitivity=sensitivity)


def _card(db: Session, run: WorkflowRun, rows: Rows, members: Members, person: Optional[int]) -> Optional[Card]:
    if run.state not in OPEN_STATES:
        return None
    waiting = [card for card in rows.cards if cards.is_open(card)]
    if not waiting:
        return None
    step = waiting[-1].details.get("step")
    beside = [card for card in rows.cards if card.details.get("step") == step]
    mine = [card for card in waiting if card.details.get("step") == step]
    refusals = [(_refusal(db, run, card, beside, members, person) if person is not None else _SIGN_IN, card) for card in mine]
    no, card = next((one for one in refusals if one[0] is None), refusals[0])
    return Card(card.id, answer=_ANSWERS.get(card.details.get("sort")), no=no, needed=len(mine), confirm_not_author=_must_confirm(run, card))


# --- the words ------------------------------------------------------------------------------------------------------------------------

def _words(run: WorkflowRun, rows: Rows, facts: ChangeFacts, reader: Reader, said: Said) -> Dict[str, Any]:
    return {
        "run_id": str(run.id), "href": f"/pdlc/changes/{run.id}",
        "app": {"id": str(rows.app.id), "name": plain(rows.app.name)} if rows.app is not None else None,
        "what": facts.what, "made_by": facts.maker, "at": change_facts.at_of(run), "verdict": said.verdict, "headline": said.headline,
        "why": said.why, "action": plain_words.action(facts, reader, said.verdict),
        "ticket": {"href": PAGES["task"][0].format(id=rows.ticket[0]), "label": "Open the ticket"} if rows.ticket is not None else None,
    }


def told(
    db: Session, workspace_id: UUID, runs: Sequence[WorkflowRun], viewer: Viewer, *, apps: Optional[Sequence[PdlcApp]] = None,
    latest: Optional[Mapping[UUID, Optional[LivePull]]] = None,
) -> List[Told]:
    """Each run in words. ``latest``: for the runs whose pull request GitHub was asked about, what it is now, or None when GitHub
    did not answer."""
    if not runs:
        return []
    rows = load(db, workspace_id, runs, apps if apps is not None else apps_in(db, workspace_id))
    members = people.members_of(db, workspace_id)
    found = []
    for run in runs:
        own = rows[run.id]
        if latest is not None and run.id in latest:
            own = replace(own, asked_github=True, pull=latest[run.id])
        facts = facts_of(run, own)
        reader = plain_checks.as_it_stands(facts, Reader(viewer.person is not None, viewer.may_run, _card(db, run, own, members, viewer.person)))
        said = plain_words.say(facts, reader)
        found.append(Told(run, own, facts, reader, said, _words(run, own, facts, reader, said)))
    return found


def _settings(one: Told) -> Optional[Dict[str, Any]]:
    """Where what kept us from knowing is put right, and who can do that. ``changed_since``: how the app is tested was changed after
    this check, so a new one may say more. A check from before this was kept with it says nothing about that."""
    found, app = plain_checks.fix_in_settings(one.facts, one.said), one.rows.app
    if found is None or app is None:
        return None
    return {"href": f"/pdlc/apps/{app.id}?settings={found.field}", "label": "Open the app's settings", "who": found.who,
            "changed_since": one.facts.tests.settings not in ("", settings_mark(app))}


def _on_github(run: WorkflowRun, facts: ChangeFacts) -> Optional[Dict[str, Any]]:
    """The change where its code is."""
    url = _pr_url_for(run) or ""
    return {"href": url, "label": "Open it on GitHub"} if facts.kind != RELEASE and url.startswith("https://") else None


def in_words(one: Told) -> Dict[str, Any]:
    """The front page's words about a change, and the rest of its own page."""
    facts, reader, said = one.facts, one.reader, one.said
    return {
        **one.words, "checked": plain_checks.checked(facts), "next": plain_checks.coming(facts, said),
        "approve": plain_checks.approve(facts, reader, said),
        "send_back": plain_checks.send_back(facts, reader, said, failed_tests(one.run)),
        "check_again": plain_checks.check_again(facts, reader, said),
        # Another look is enough when only GitHub was silent: nothing has to be tested again.
        "look_again": said.verdict == plain_words.UNKNOWN and plain_words.waits_only_for_github(facts),
        "settings": _settings(one), "on_github": _on_github(one.run, facts),
        "newest": {"href": f"/pdlc/changes/{one.rows.newest_check}", "label": "Open the newest check"} if one.rows.newest_check is not None else None,
    }


def in_words_of(db: Session, workspace_id: UUID, runs: Sequence[WorkflowRun], viewer: Viewer) -> Dict[UUID, Dict[str, Any]]:
    """The same for a list of runs, with as many queries as for one. GitHub is not asked."""
    return {one.run.id: in_words(one) for one in told(db, workspace_id, runs, viewer)}


def failed_tests(run: WorkflowRun) -> List[str]:
    return _extract_check(run)["failed_tests"]


def change_view(
    db: Session, workspace_id: UUID, run: WorkflowRun, viewer: Viewer, *, asked_github: bool = False, latest: Optional[LivePull] = None,
) -> Dict[str, Any]:
    """The whole record of a change, as engineers read it, and ``in_words`` for everybody else."""
    proof = build_change_proof(db, workspace_id, run, reader=viewer.person, current_pr_head=latest.commit if latest is not None else None)
    [one] = told(db, workspace_id, [run], viewer, latest={run.id: latest} if asked_github else None)
    return {**proof, "in_words": in_words(one)}


__all__ = ["APPROVAL", "Told", "Viewer", "apps_in", "change_view", "failed_tests", "in_words", "in_words_of", "key_of", "linked_names",
           "newest_checks", "pull_key", "sent_back_rows", "told"]
