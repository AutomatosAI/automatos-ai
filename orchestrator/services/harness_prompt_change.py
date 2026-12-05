"""PRD-294 §4.7 (US-303 to US-306): HARNESS proposes a change to a stored prompt; a system admin decides it.

A ``prompt_change`` (services.harness_changes) targets a stored prompt by slug, install-wide. This module
holds the pieces of the kind that are not the registry's:

* **Where it runs (D12).** HARNESS runs per workspace and a prompt is install-wide, so the kind runs only
  for the install's default workspace (``config.DEFAULT_WORKSPACE_ID``, as ``audit_workspace`` reads it),
  under that workspace's ``propose`` mode while HARNESS_SELF_MANAGEMENT_ENABLED is on
  (:func:`prompt_kind_on`). Anywhere else it is never proposed (:func:`propose`; ``raise_cards`` also
  skips it) and never applied (:func:`make_draft_live`).
* **Proposing.** :func:`propose` takes a slug, the draft's version number and the live version number when
  the draft was proposed, builds the prescription (:func:`prompt_prescription`), validates it with
  ``drop_reason`` and hands it to ``harness_grants.raise_cards``: one Approvals card and one ledger row,
  ``target_slug`` set, ``target_agent_id`` NULL. One open card per prompt (``raise_cards``).
* **Who decides (D19).** The card is approved, denied or withdrawn by a system admin signed in as a
  person, never by a workspace owner or admin who is not one. :func:`is_prompt_card` tells the gates which
  cards those are; ``core.auth.workspace_admin.require_grant_answerer`` (grant, deny, answer) and
  ``require_grant_revoker`` (revoke) enforce it on the server.
* **Applying.** :func:`make_draft_live` makes the proposed draft live through the prompt store's own
  ``make_live``, with the reason "Proposed by HARNESS, approved by <person>" and a change row of action
  ``harness``; ``platform_harness_apply`` runs it after its own checks (the grant, the drift check on the
  live version number). The store checks the live version number again under the prompt's lock
  (``prompt_versions.Proposed``), so a version a person made live in between is never replaced, and it
  writes the ledger row's ``applied`` in the same transaction as the change (``record``): the prompt is
  never live with its card still open. Denying leaves the draft a draft and the live version as it was.
* **Rolling back (US-306).** A ``prompt_rollback`` card, raised when the weekly re-runs after a change show
  the version HARNESS made live passing fewer cases than the one it replaced, makes that version live again:
  :func:`roll_back_prompt`, through the store's ``roll_back``, with the reason "Rolled back by HARNESS,
  approved by <person>". Same gate (D12) and same deciders (D19).

No model call here: the draft is written by ``services.harness_prompt_draft`` and handed in.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Union
from uuid import UUID

from sqlalchemy.orm import Session

from services import harness_changes as hc
from services import harness_grants

logger = logging.getLogger(__name__)

# A prompt proposal's id: its run, then its own sequence, apart from the detectors' rx-<run>-<seq>.
PROMPT_RX_ID = "rx-{run_id}-p{seq:03d}"
HARNESS_REASON = "Proposed by HARNESS, approved by {person}"
ROLLBACK_REASON = "Rolled back by HARNESS, approved by {person}"
# Why platform_harness_apply made nothing live (the card and the ledger row keep it).
NOT_HERE = "a change to a stored prompt runs only in the install's default workspace, with HARNESS proposals on"
NO_APPROVER = "the person who approved it could not be read"
NO_DRAFT = "the proposed draft is no longer there"
DRAFT_GONE = "the proposed version is not a draft of this prompt"
NOT_ARCHIVED = "the version to roll back to is no longer an earlier version of this prompt"
NO_PRIOR = "the version this change was proposed over could not be read"
# The ledger row's own writes, made in the store's transaction: False when they could not be made.
Record = Callable[[Session], bool]
EXPECTED = "{name} passes its cases"


@dataclass(frozen=True)
class Approver:
    """The person who approved a card: their ``users.id`` and the name the reason gives."""

    user_id: int
    name: str


def is_default_workspace(workspace_id: Union[UUID, str, None]) -> bool:
    """Whether ``workspace_id`` is the install's default workspace (D12)."""
    from core.auth.session_audit import audit_workspace

    default = audit_workspace()
    try:
        return default is not None and workspace_id is not None and str(UUID(str(workspace_id))) == default
    except ValueError:
        return False


def prompt_kind_on(db: Session, workspace_id: Union[UUID, str]) -> bool:
    """D12: the install's default workspace, in ``propose`` mode while HARNESS_SELF_MANAGEMENT_ENABLED is on."""
    return is_default_workspace(workspace_id) and harness_grants.proposals_on(db, workspace_id)


def prompt_prescription(run_id: int, seq: int, *, slug: str, draft_version: int, live_version: int,
                        rationale: str, evidence: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The prescription of one prompt change, shaped as PRESCRIBE shapes an agent's: the slug in
    ``target_slug`` (no ``target_id``), the live version as its current value, the draft as proposed."""
    from core.services.prompt_contracts import CONTRACTS

    kind = hc.KINDS[hc.PROMPT_CHANGE]
    contract = CONTRACTS.get(slug)
    name = contract.display_name if contract is not None else slug
    return {
        "prescription_id": PROMPT_RX_ID.format(run_id=run_id, seq=seq),
        "target_type": hc.TARGET_PROMPT, "target_id": None, "target_slug": slug, "target_name": name,
        "change_type": kind.name, "apply_kind": True,
        "current_value": {hc.VERSION_KEY: live_version}, "proposed_value": {hc.VERSION_KEY: draft_version},
        "risk_score": kind.risk, "predicted_metric": kind.predicted_metric, "guard_metrics": list(kind.guard_metrics),
        "evidence": dict(evidence or {}), "expected_improvement": EXPECTED.format(name=name),
        "rationale": rationale,
    }


def _version_of(db: Session, slug: str, version_number: Any, status: str) -> Any:
    """The prompt's version ``version_number`` while its status is ``status``, else None."""
    from core.models.system_prompts import SystemPrompt, SystemPromptVersion

    return (db.query(SystemPromptVersion).join(SystemPrompt, SystemPrompt.id == SystemPromptVersion.prompt_id)
            .filter(SystemPrompt.slug == slug, SystemPromptVersion.version_number == version_number,
                    SystemPromptVersion.status == status)
            .first())


def _draft_of(db: Session, slug: str, version_number: Any) -> Any:
    """The prompt's version ``version_number`` while it is a draft, else None."""
    from core.models.system_prompts import VERSION_DRAFT

    return _version_of(db, slug, version_number, VERSION_DRAFT)


def propose(db: Session, workspace_id: Union[UUID, str], run_id: int, seq: int, *, slug: str, draft_version: int,
            live_version: int, rationale: str, diagnosis: Mapping[str, Any],
            evidence: Optional[Mapping[str, Any]] = None) -> harness_grants.Raised:
    """Raise one Approvals card to make draft ``draft_version`` of the stored prompt ``slug`` live in place
    of ``live_version`` (the live version number when the draft was proposed: the drift check's prior
    value), through ``harness_grants.raise_cards``, which commits. Nothing is raised outside the install's
    default workspace or with proposals off (D12), for an invalid prescription (``drop_reason``: an
    unknown or missing slug, no change), or when the version is not a draft of the prompt."""
    if not prompt_kind_on(db, workspace_id):
        logger.info("[HARNESS] No prompt change is proposed in %s (D12)", workspace_id)
        return harness_grants.Raised()
    rx = prompt_prescription(run_id, seq, slug=slug, draft_version=draft_version, live_version=live_version,
                             rationale=rationale, evidence=evidence)
    refused = hc.drop_reason(rx, None) or (None if _draft_of(db, slug, draft_version) is not None else DRAFT_GONE)
    if refused is not None:
        logger.warning("[HARNESS] Prompt change %s for %s not proposed: %s", rx["prescription_id"], slug, refused)
        return harness_grants.Raised()
    return harness_grants.raise_cards(db, workspace_id, run_id, [rx], diagnosis)


# ------------------------------------------------------------------ who decides (D19)


def _apply_rx_id(details: Any) -> Optional[str]:
    """The ``rx_id`` a ``platform_harness_apply`` grant's ``details`` name, else None."""
    if not isinstance(details, dict) or details.get("action") != harness_grants.APPLY_ACTION:
        return None
    params = details.get("params")
    rx_id = params.get(harness_grants.RX_PARAM) if isinstance(params, dict) else None
    return rx_id if isinstance(rx_id, str) else None


def is_prompt_card(db: Session, workspace_id: Any, grant_id: Any) -> bool:
    """Whether the grant ``grant_id`` in ``workspace_id`` is the Approvals card of a HARNESS prompt
    change: a ``platform_harness_apply`` grant whose ``rx_id`` names a ``prompt_change`` ledger row."""
    from core.models.approval_grants import ApprovalGrant
    from core.models.harness import HarnessTaskLedger

    if workspace_id is None or isinstance(grant_id, bool) or not isinstance(grant_id, int):
        return False
    found = (db.query(ApprovalGrant.details)
             .filter(ApprovalGrant.id == grant_id, ApprovalGrant.workspace_id == workspace_id).first())
    rx_id = _apply_rx_id(found[0]) if found is not None else None
    if rx_id is None:
        return False
    kind = (db.query(HarnessTaskLedger.kind)
            .filter(HarnessTaskLedger.workspace_id == workspace_id, HarnessTaskLedger.rx_id == rx_id).scalar())
    return hc.targets_a_prompt(kind)


def _clicker(db: Session, who: str) -> Any:
    """The ``users`` row ``who`` names. A number is a ``users.id`` and matches nothing else. Any other text
    is a Clerk user ID, read through ``core.auth.clerk_person`` (the one place that turns one into a
    person), else an email (the sign-in lane names a person by email only when it has no id)."""
    from core.auth.clerk_person import clerk_person_query
    from core.models.core import User

    if who.isdigit():
        return db.query(User).filter(User.id == int(who)).first()
    return clerk_person_query(db, User, who).first() or db.query(User).filter(User.email == who).first()


def approver_of(db: Session, grant: Any) -> Optional[Approver]:
    """The person whose click granted ``grant`` (its ``granted_by``, ``user:<id>``, as the sign-in lane named
    them), or None when no ``users`` row matches. Only the approve route writes ``granted_by`` on a prompt
    card, and it lets through a system admin signed in as a person alone (D19)."""
    from services.click_memory import APPROVED, owner_of

    who = owner_of(grant, APPROVED)
    user = _clicker(db, who) if who is not None else None
    return Approver(user.id, user.name or user.email) if user is not None else None


def harness_reason(person: str, template: str = HARNESS_REASON) -> str:
    """The change row's reason: one line, within the store's limit."""
    from core.models.system_prompts import REASON_MAX_CHARS

    return template.format(person=" ".join(person.split()))[:REASON_MAX_CHARS]


# ------------------------------------------------------------------ applying (US-305)


@dataclass(frozen=True)
class _Ready:
    """What an apply hands the store: who approved it, the version to make live and the proposal's part."""

    approver: Approver
    version: Any
    proposed: Any


def _ready(db: Session, workspace_id: Union[UUID, str], row: Any, grant: Any, record: Record, *,
           status: str, gone: str) -> Union[str, _Ready]:
    """Everything an apply needs, or the sentence saying why nothing is applied: the place and the mode
    (D12), the approver, the row's proposed version while its status is ``status`` (else ``gone``), and
    the live version number the change was proposed over."""
    from core.services.prompt_versions import Proposed

    if not prompt_kind_on(db, workspace_id):
        return NOT_HERE
    approver = approver_of(db, grant)
    if approver is None:
        return NO_APPROVER
    proposed = row.proposed_value if isinstance(row.proposed_value, dict) else {}
    version = _version_of(db, row.target_slug, proposed.get(hc.VERSION_KEY), status)
    if version is None:
        return gone
    over = row.prior_value.get(hc.VERSION_KEY) if isinstance(row.prior_value, dict) else None
    if isinstance(over, bool) or not isinstance(over, int):
        return NO_PRIOR
    return _Ready(approver, version, Proposed(over_version=over, record=record))


def make_draft_live(db: Session, workspace_id: Union[UUID, str], row: Any, grant: Any,
                    record: Record) -> Optional[str]:
    """Make the row's proposed draft live through ``prompt_versions.make_live`` (action ``harness``,
    attributed to the approver, its audit row in this workspace), or say why nothing was made live. The
    store refuses it when the live version is no longer the row's prior value, and commits the change with
    its change row, its audit row and ``record``'s writes, or rolls all of it back."""
    from core.models.system_prompts import CHANGE_HARNESS, VERSION_DRAFT
    from core.services import prompt_versions
    from services import admin_audit

    ready = _ready(db, workspace_id, row, grant, record, status=VERSION_DRAFT, gone=NO_DRAFT)
    if isinstance(ready, str):
        return ready
    who = admin_audit.AdminRequest(user_id=ready.approver.user_id, workspace_id=workspace_id)
    try:
        prompt_versions.make_live(db, ready.version.prompt_id, ready.version.id,
                                  harness_reason(ready.approver.name), who, action=CHANGE_HARNESS,
                                  proposed=ready.proposed)
    except prompt_versions.PromptChangeRefused as refusal:
        return refusal.message
    return None


def roll_back_prompt(db: Session, workspace_id: Union[UUID, str], row: Any, grant: Any,
                     record: Record) -> Optional[str]:
    """Make the version a HARNESS prompt change replaced live again (US-306), through
    ``prompt_versions.roll_back`` (action ``roll_back``, the reason naming HARNESS and the approver, its audit
    row in this workspace), or say why nothing changed. The same check on the live version and the same
    transaction as :func:`make_draft_live`."""
    from core.models.system_prompts import VERSION_ARCHIVED
    from core.services import prompt_versions
    from services import admin_audit

    ready = _ready(db, workspace_id, row, grant, record, status=VERSION_ARCHIVED, gone=NOT_ARCHIVED)
    if isinstance(ready, str):
        return ready
    who = admin_audit.AdminRequest(user_id=ready.approver.user_id, workspace_id=workspace_id)
    try:
        prompt_versions.roll_back(db, ready.version.prompt_id, ready.version.id,
                                  harness_reason(ready.approver.name, ROLLBACK_REASON), who,
                                  proposed=ready.proposed)
    except prompt_versions.PromptChangeRefused as refusal:
        return refusal.message
    return None


__all__ = ["Approver", "Record", "approver_of", "harness_reason", "is_default_workspace", "is_prompt_card",
           "make_draft_live", "prompt_kind_on", "prompt_prescription", "propose", "roll_back_prompt"]
