"""PRD-321 Wave 1C (US-109): Built-in ``Prove a pull request`` workflow, PR metadata fetch, and PDLC module status."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from core import editions
from core.models.pdlc_apps import PdlcApp
from core.models.workflow_definitions import WorkflowDefinition, WorkflowRun
from core.models.workspaces import Workspace
from core.workspaces.audit import AuditService
from services.module_host.states import state_for
from services.pdlc.app_yaml import validate_branch_name
from services.sandbox.protocol import validate_commit_sha
from services.ticket_pull_request import (
    GITHUB_HOST,
    GITHUB_SHAPE,
    PullRequestAddress,
    parse_pull_request_url,
)
from services.workflow_engine import confirm, people, start, store
from services.workflow_engine.checks import checks_to_read, github
from services.workflow_engine.marks import resource

logger = logging.getLogger(__name__)

PROVE_PR_WORKFLOW_NAME = "prove-pull-request"
PROVE_PR_WORKFLOW_TITLE = "Prove a pull request"
TICKET_TO_MERGE_WORKFLOW_NAME = "take-ticket-to-merge"
RELEASE_BUILD_WORKFLOW_NAME = "release-a-build"
PDLC_MODULE_ID = "automatos.pdlc"
PROVE_PR_SOURCE = "pdlc_prove_pr"
LIST_PR_COMMITS_ACTION = "GITHUB_LIST_COMMITS_ON_A_PULL_REQUEST"
PR_COMMITS_PER_PAGE = 100
MAX_PR_COMMIT_PAGES = 10
_IGNORED_COMMIT_LOGINS = frozenset({"web-flow"})

PROVE_PR_WORKFLOW_YAML = """\
name: prove-pull-request
title: Prove a pull request
about: "${repo}#${pull} (${branch})"
facts:
  app: text
  repo: text
  pull: number
  commit: text
  branch: text
  is-fork: yes/no
starts: {by: hand}
steps:
  - id: policy
    title: Read approval policy
    check: pdlc.approval-policy
    with: {}
  - id: check
    title: Run app checks
    check: app.check
    with:
      app: "${app}"
      commit: "${commit}"
      is_fork: "${is-fork}"
  - id: risk
    title: Evaluate pull request risk
    after: [check]
    check: app.risk
    with:
      app: "${app}"
      repo: "${repo}"
      pull: "${pull}"
      commit: "${commit}"
      tests_run: "${check.tests_run}"
      check_outcome: "${check.outcome}"
  - id: approve-sensitive-separate
    title: Approve sensitive pull request (separate reviewers)
    after: [policy, risk]
    when:
      all:
        - {fact: check.passed, in: [true]}
        - {fact: risk.is_sensitive, in: [true]}
        - {fact: policy.policy, in: [separate, separate_when_sensitive]}
    approval:
      - from: ["role:editor"]
        count: 2
        requester_may_approve: false
  - id: approve-standard-separate
    title: Approve pull request (separate reviewer)
    after: [policy, risk]
    when:
      all:
        - {fact: check.passed, in: [true]}
        - {fact: risk.is_sensitive, in: [false]}
        - {fact: policy.policy, in: [separate]}
    approval:
      - from: ["role:editor"]
        count: 1
        requester_may_approve: false
  - id: approve-flexible
    title: Approve pull request
    after: [policy, risk]
    when:
      all:
        - {fact: check.passed, in: [true]}
        - any:
            - {fact: policy.policy, in: [flexible]}
            - all:
                - {fact: risk.is_sensitive, in: [false]}
                - {fact: policy.policy, in: [separate_when_sensitive]}
    approval:
      - from: ["role:editor"]
        count: 1
        requester_may_approve: true
  - id: github-check
    title: Post approval check on GitHub
    after: [approve-sensitive-separate, approve-standard-separate, approve-flexible]
    check: github.commit-check
    with:
      repo: "${repo}"
      commit: "${commit}"
      branch: "${branch}"
      approvers: "Approved via Automatos (${risk.tier} risk, ${policy.policy} policy)"
"""


class ProvePrError(ValueError):
    """Raised when a pull request cannot be parsed, resolved, or started for proof."""


class WorkflowConfirmationRequiredError(ProvePrError):
    """Raised when ``prove-pull-request`` requires a second person's confirmation (PRD-320 US-307)."""

    def __init__(self, message: str, *, definition_id: UUID, version: int) -> None:
        super().__init__(message)
        self.definition_id = definition_id
        self.version = version


@dataclass(frozen=True)
class PullRequestMetadata:
    """Pull request target commit, base branch, fork posture, and author logins."""

    repo: str
    pull: int
    commit: str
    branch: str
    is_fork: bool
    pr_url: str
    authors: Tuple[str, ...]
    title: str = ""


def _named_workflow_definition(
    db: Session, workspace_id: UUID, name: str,
) -> Optional[WorkflowDefinition]:
    return (
        db.query(WorkflowDefinition)
        .filter(
            WorkflowDefinition.workspace_id == workspace_id,
            WorkflowDefinition.name == name,
            WorkflowDefinition.archived_at.is_(None),
        )
        .first()
    )


def _prove_pr_definition(db: Session, workspace_id: UUID) -> Optional[WorkflowDefinition]:
    return _named_workflow_definition(db, workspace_id, PROVE_PR_WORKFLOW_NAME)


def _workflow_summary(
    db: Session, workspace_id: UUID, name: str = PROVE_PR_WORKFLOW_NAME,
) -> Dict[str, Any]:
    found = _named_workflow_definition(db, workspace_id, name)
    if found is None:
        return {
            "installed": False,
            "definition_id": None,
            "version": None,
            "runs_version": None,
            "waits_for_confirmation": False,
        }
    checks = checks_to_read(db, workspace_id)
    latest = store.version(db, found)
    runs = store.may_run(db, found, checks)
    waits = confirm.waits(latest, store.body_of(latest), checks)
    return {
        "installed": True,
        "definition_id": str(found.id),
        "version": found.latest_version,
        "runs_version": runs.version if runs is not None else None,
        "waits_for_confirmation": waits,
    }


def _resolve_enablement(db: Session, workspace_id: UUID) -> Tuple[bool, str, Optional[str]]:
    """Evaluate PDLC availability: installed ``automatos.pdlc`` module state, workspace setting, apps, or edition."""
    mod_state = state_for(db, workspace_id, PDLC_MODULE_ID)
    if mod_state is not None:
        enabled = bool(mod_state.present.value and mod_state.allowed.value and mod_state.on.value)
        reason = None if enabled else (
            mod_state.allowed.reason
            or mod_state.present.reason
            or mod_state.on.reason
            or "The PDLC module is switched off in this workspace."
        )
        return enabled, "module", reason

    ws_settings = db.query(Workspace.settings).filter(Workspace.id == workspace_id).scalar()
    explicit = ws_settings.get("pdlc_enabled") if isinstance(ws_settings, Mapping) else None
    if isinstance(explicit, bool):
        reason = None if explicit else "PDLC is turned off in this workspace's settings."
        return explicit, "workspace_setting", reason

    has_apps = db.query(PdlcApp.id).filter(PdlcApp.workspace_id == workspace_id).first() is not None
    if has_apps:
        return True, "apps_present", None

    caps = editions.current()
    if caps.allows_coding_sandboxes:
        return True, "sandbox_capability", None
    return (
        False,
        "sandbox_capability",
        "PDLC is not enabled for this workspace. Switch on the PDLC module or enable coding sandboxes.",
    )


def pdlc_module_status(db: Session, workspace_id: UUID) -> Dict[str, Any]:
    """Return workspace PDLC module/capability enablement and built-in workflow status."""
    enabled, source, reason = _resolve_enablement(db, workspace_id)
    caps = editions.current()
    return {
        "enabled": enabled,
        "module_id": PDLC_MODULE_ID,
        "source": source,
        "reason": reason,
        "sandboxes_enabled": bool(caps.allows_coding_sandboxes),
        "webhook_triggers_allowed": bool(caps.allows_autonomous_webhook_triggers),
        "workflow": _workflow_summary(db, workspace_id, PROVE_PR_WORKFLOW_NAME),
        "ticket_workflow": _workflow_summary(db, workspace_id, TICKET_TO_MERGE_WORKFLOW_NAME),
        "release_workflow": _workflow_summary(db, workspace_id, RELEASE_BUILD_WORKFLOW_NAME),
    }


def is_pdlc_enabled(db: Session, workspace_id: UUID) -> bool:
    """Return True when the PDLC module or workspace capability is enabled."""
    enabled, _, _ = _resolve_enablement(db, workspace_id)
    return enabled


def ensure_prove_pr_workflow(
    db: Session, workspace_id: UUID, *, saved_by: int,
) -> Tuple[WorkflowDefinition, bool]:
    """Ensure ``prove-pull-request`` exists; auto-confirm ONLY on fresh seed when ``confirm.is_alone`` holds."""
    found = _prove_pr_definition(db, workspace_id)
    just_created = False
    if found is None:
        try:
            saved = store.create(
                db,
                workspace_id,
                PROVE_PR_WORKFLOW_YAML,
                saved_by=saved_by,
                note="Built-in PDLC Prove a pull request workflow",
            )
        except store.NameTaken:
            raise ProvePrError(
                "The 'Prove a pull request' workflow is archived in this workspace. "
                "Restore it on the Workflows page first."
            ) from None
        found = store.definition(db, workspace_id, saved.definition_id)
        just_created = True
    else:
        saved = store.version(db, found)

    checks = checks_to_read(db, workspace_id)
    if store.may_run(db, found, checks) is not None:
        return found, False

    if confirm.waits(saved, store.body_of(saved), checks):
        members = people.members_of(db, workspace_id)
        if just_created and confirm.is_alone(members, saved_by):
            store.let_run(db, workspace_id, found.id, saved.version, saved_by)
            return found, False
        return found, True
    return found, False


def parse_github_pr_address(pr_url: str) -> PullRequestAddress:
    """Strictly validate a GitHub pull request URL ``https://github.com/<owner>/<repo>/pull/<n>``."""
    parsed = parse_pull_request_url((pr_url or "").strip())
    if (
        parsed is None
        or parsed.shape != GITHUB_SHAPE
        or parsed.host.lower() != GITHUB_HOST
        or not parsed.owner
        or not parsed.repo
    ):
        raise ProvePrError(
            "Invalid GitHub pull request URL. Expected https://github.com/<owner>/<repo>/pull/<number>."
        )
    return parsed


def _is_human_login(login: str) -> bool:
    low = login.lower()
    return bool(low) and low not in _IGNORED_COMMIT_LOGINS and not low.endswith("[bot]")


def _dedupe_authors(raw: Sequence[Any]) -> Tuple[str, ...]:
    seen: List[str] = []
    lowered: set[str] = set()
    for item in raw:
        login = str(item or "").strip().lstrip("@")
        if not _is_human_login(login) or login.lower() in lowered:
            continue
        lowered.add(login.lower())
        seen.append(login)
    return tuple(seen)


def _extract_pr_authors(
    pull_data: Mapping[str, Any], commits: Sequence[Mapping[str, Any]] = (),
) -> Tuple[str, ...]:
    candidates: List[str] = []
    for key in ("user", "merged_by"):
        actor = pull_data.get(key)
        if isinstance(actor, Mapping) and actor.get("login"):
            candidates.append(str(actor["login"]))
    head = pull_data.get("head")
    if isinstance(head, Mapping) and isinstance(head.get("user"), Mapping) and head["user"].get("login"):
        candidates.append(str(head["user"]["login"]))
    for commit_entry in commits:
        for role_key in ("author", "committer"):
            actor = commit_entry.get(role_key)
            if isinstance(actor, Mapping) and actor.get("login"):
                candidates.append(str(actor["login"]))
    return _dedupe_authors(candidates)


async def _fetch_pr_commits(ask: Any, address: PullRequestAddress) -> List[Mapping[str, Any]]:
    """Fetch ALL commit pages for a PR; fail closed on API errors or truncation."""
    commits: List[Mapping[str, Any]] = []
    for page in range(1, MAX_PR_COMMIT_PAGES + 1):
        try:
            resp = await ask(
                LIST_PR_COMMITS_ACTION,
                {
                    "owner": address.owner,
                    "repo": address.repo,
                    "pull_number": address.number,
                    "per_page": PR_COMMITS_PER_PAGE,
                    "page": page,
                },
            )
        except Exception as exc:  # noqa: BLE001 — fail closed so commit authors are never silently omitted
            raise ProvePrError(
                f"Could not read pull request commits from GitHub to verify authorship: {exc}"
            ) from exc
        raw = resp.get("commits") if isinstance(resp, Mapping) else None
        if not isinstance(raw, list) and isinstance(resp, Mapping):
            raw = resp.get("files")
        if not isinstance(raw, list):
            raise ProvePrError("GitHub pull request commits response was unreadable.")
        commits.extend(item for item in raw if isinstance(item, Mapping))
        if len(raw) < PR_COMMITS_PER_PAGE:
            return commits
    raise ProvePrError(
        f"Pull request exceeds {MAX_PR_COMMIT_PAGES * PR_COMMITS_PER_PAGE} commits; "
        "complete authorship cannot be verified."
    )


async def fetch_pr_metadata(workspace_id: UUID, repo: str, pull_number: int) -> PullRequestMetadata:
    """Fetch authoritative PR head SHA, base branch, fork status, and PR + commit authors from GitHub."""
    pr_url = f"https://{GITHUB_HOST}/{repo}/pull/{pull_number}"
    address = parse_github_pr_address(pr_url)
    try:
        async with github.reading(workspace_id) as ask:
            pull_data = await ask(
                "GITHUB_GET_A_PULL_REQUEST",
                {"owner": address.owner, "repo": address.repo, "pull_number": address.number},
            )
            commits = await _fetch_pr_commits(ask, address)
    except Exception as exc:  # noqa: BLE001 — surfaced as ProvePrError to route
        raise ProvePrError(f"Could not read pull request from GitHub: {exc}") from exc

    return _build_pr_metadata(address, pr_url, pull_data, commits)


def _build_pr_metadata(
    address: PullRequestAddress,
    pr_url: str,
    pull_data: Mapping[str, Any],
    commits: Sequence[Mapping[str, Any]],
) -> PullRequestMetadata:
    head = pull_data.get("head") if isinstance(pull_data.get("head"), Mapping) else {}
    base = pull_data.get("base") if isinstance(pull_data.get("base"), Mapping) else {}
    try:
        commit = validate_commit_sha(str(head.get("sha") or "").strip())
        branch = validate_branch_name(str(base.get("ref") or "").strip(), field="branch")
    except Exception as exc:  # noqa: BLE001 — validate external GitHub fields
        raise ProvePrError(f"GitHub pull request returned invalid commit or branch: {exc}") from exc

    head_repo = head.get("repo") if isinstance(head.get("repo"), Mapping) else {}
    base_repo = base.get("repo") if isinstance(base.get("repo"), Mapping) else {}
    head_full = str(head_repo.get("full_name") or "").strip().lower()
    base_full = str(base_repo.get("full_name") or "").strip().lower()
    is_fork = (not head_full) or (not base_full) or (head_full != base_full)
    return PullRequestMetadata(
        repo=address.repository,
        pull=address.number,
        commit=commit,
        branch=branch,
        is_fork=is_fork,
        pr_url=pr_url,
        authors=_extract_pr_authors(pull_data, commits),
        title=str(pull_data.get("title") or "")[:300],
    )


async def fetch_current_pr_head(workspace_id: UUID, repo: str, pull_number: int) -> Optional[str]:
    """Non-fatal lookup of the PR's current head SHA to detect newer commits (PRD-321 US-109)."""
    try:
        meta = await fetch_pr_metadata(workspace_id, repo, pull_number)
        return meta.commit
    except Exception as exc:  # noqa: BLE001 — offline/disconnected read must never break page load
        logger.debug("Skipping live PR head check for %s#%s: %s", repo, pull_number, exc)
        return None


def _record_prove_started_audit(
    db: Session,
    workspace_id: UUID,
    actor_id: int,
    run: WorkflowRun,
    app: PdlcApp,
    meta: PullRequestMetadata,
    clean_authors: List[str],
) -> None:
    AuditService(db).add(
        workspace_id,
        actor_id,
        "pdlc_change:prove_started",
        **resource(run),
        details={
            "run_id": str(run.id),
            "app_id": str(app.id),
            "app_name": app.name,
            "repo": meta.repo,
            "pull": int(meta.pull),
            "commit": meta.commit,
            "branch": meta.branch,
            "is_fork": bool(meta.is_fork),
            "authors": clean_authors,
            "pr_url": meta.pr_url,
        },
    )


def start_prove_pr_run(
    db: Session,
    workspace_id: UUID,
    *,
    actor_id: int,
    created_by: str,
    app: PdlcApp,
    meta: PullRequestMetadata,
) -> WorkflowRun:
    """Start a ``prove-pull-request`` workflow run and record ``pdlc_change:prove_started`` audit row."""
    defn, waits_confirmation = ensure_prove_pr_workflow(db, workspace_id, saved_by=actor_id)
    if waits_confirmation:
        raise WorkflowConfirmationRequiredError(
            "The 'Prove a pull request' workflow requires a second person to confirm version "
            f"{defn.latest_version} before runs can start.",
            definition_id=defn.id,
            version=defn.latest_version,
        )

    facts = {
        "app": str(app.id),
        "repo": meta.repo,
        "pull": int(meta.pull),
        "commit": meta.commit,
        "branch": meta.branch,
        "is-fork": bool(meta.is_fork),
    }
    clean_authors = list(_dedupe_authors(meta.authors))
    run = start.start(
        db,
        workspace_id,
        defn.id,
        facts,
        start.Starter(person=actor_id, created_by=created_by),
    )
    run.because = {
        "source": PROVE_PR_SOURCE,
        "authors": clean_authors,
        "pr_url": meta.pr_url,
        "title": meta.title,
    }
    _record_prove_started_audit(db, workspace_id, actor_id, run, app, meta, clean_authors)
    db.flush()
    return run
