"""Who pays for a model call: the customer's own key, credits, or nobody (PRD-265 US-004).

The rules (PRD-265 §3–§4, FR-1–FR-3):

- **Own key** — a call on the workspace's own key is never debited.
- **Local edition** — never metered: the keys are the operator's own.
- **Allowance** — a plan with ``metered: False`` (enterprise, contract-billed), or a
  workspace a free owner owns (``BILLING_FREE_OWNER_EMAILS``: the founder never pays),
  runs on the platform's keys without a credit check; its calls are still recorded.
- **Credits** — everything else on the platform's keys needs credits. Trial
  credits pay on any plan. Monthly and top-up credits pay only on a plan whose
  ``platform_ai`` is on: Own keys (the entry plan) has no platform lane once its
  trial is spent, for any provider, including the OpenRouter fallback.
- **Background work** (heartbeats, scheduled tasks, playbook schedules) is never
  paid from the trial: an idle trial workspace burns nothing (PRD-222 FR-17).

A call's price is metered (Gerard, 20 Oct 2026, like OpenRouter): its real cost
in cents × ``CREDITS_MARKUP``, rounded up (:func:`credits_for`). At zero,
platform-funded work pauses with :class:`CreditsExhaustedError`, whose
``error_code`` the client renders as the paused state; own-key calls keep working.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from sqlalchemy import text

from core.llm import key_resolver
from services.budgets.errors import SPENDING_STOP_CODES
from services.credits.ledger import BUCKET_TRIAL, SPEND_ORDER, Balance, read_balance

logger = logging.getLogger(__name__)

CREDITS_EXHAUSTED_CODE = "credits_exhausted"
WORKSPACE_CAP_CODE = "workspace_cap_reached"  # PRD-274: a product's workspace spent its month's cap (caps.py)
# PRD-287 D26: a call stopped because the workspace's own key for its provider was refused (where it bills).
KEY_REFUSED_CODE = "key_refused"
# PRD-287 D28: a call on the install's key, where it bills, for a model with no known price.
MODEL_UNPRICED_CODE = "model_unpriced"
# With PRD-307's two: a call the workspace's own spending limit stopped ends the work the same way.
CREDIT_STOP_CODES = frozenset(
    {CREDITS_EXHAUSTED_CODE, WORKSPACE_CAP_CODE, KEY_REFUSED_CODE, MODEL_UNPRICED_CODE}) | SPENDING_STOP_CODES

FUNDED_BY_OWN_KEY = "own_key"
FUNDED_BY_CREDITS = "credits"
FUNDED_BY_ALLOWANCE = "allowance"
FUNDED_BY_LOCAL = "local"

_OWN_KEYS_MESSAGE = (
    "Your trial credits are used up. On the Own keys plan the AI runs on your own keys: "
    "add your Anthropic, OpenAI or OpenRouter key in Settings to keep going."
)
_PAUSED_MESSAGE = (
    "Your credits are used up, so work on Automatos's AI keys is paused. "
    "Top up, or add your own AI key in Settings to keep going."
)


class CreditsExhaustedError(Exception):
    """Platform-funded work paused: no credits can pay for it.

    ``error_code`` is stable; the chat client renders the paused banner on it.
    ``own_keys_plan`` says which way out to offer first (add a key vs top up).
    """

    error_code = CREDITS_EXHAUSTED_CODE

    def __init__(self, message: Optional[str] = None, *, own_keys_plan: bool = False):
        self.own_keys_plan = own_keys_plan
        self.message = message or (_OWN_KEYS_MESSAGE if own_keys_plan else _PAUSED_MESSAGE)
        super().__init__(self.message)


class WorkspaceCapReachedError(CreditsExhaustedError):
    """A product's workspace has spent its month's cap of its owner's credits (``services/credits/caps``). It stops
    work as a run-out does, with its own code, so the product can tell its customer their plan's limit is reached;
    calls on the workspace's own keys keep working."""

    error_code = WORKSPACE_CAP_CODE

    def __init__(self, message: Optional[str] = None):
        super().__init__(message or "This workspace has reached its monthly limit, so work on Automatos's AI keys "
                                    "is paused until next month. Your own AI keys keep working.")


class OwnKeyRefusedError(CreditsExhaustedError):
    """Where the edition bills, a call to a provider whose own key the provider refused, with "use my key"
    on for it, stops (PRD-287 D26): moving it to the install's key would spend credits the owner chose not
    to spend. The message names the key by its display name, never the key, and gives both ways out.

    A credit stop of its own code (``KEY_REFUSED_CODE``): it ends the work like one, is never retried, and
    the agent factory hands it to the caller instead of a generic activation failure."""

    error_code = KEY_REFUSED_CODE

    def __init__(self, message: str, *, provider: str) -> None:
        super().__init__(message)
        self.provider = provider


class UnpricedModelError(CreditsExhaustedError):
    """Where the edition bills, a call on the install's key for a model with no known price is refused
    before it is made (PRD-287 D28): the meter would book it at nothing, so credits cannot pay for it. The
    message says so and gives the way out, a key of the workspace's own (``core.llm.unpriced_call``)."""

    error_code = MODEL_UNPRICED_CODE

    def __init__(self, message: str, *, provider: str, model: str) -> None:
        super().__init__(message)
        self.provider = provider
        self.model = model


def is_credit_stop(exc: BaseException) -> bool:
    """True for a credit stop (work paused for want of credits, or stopped where credits would otherwise
    pay: ``OwnKeyRefusedError``, ``UnpricedModelError``): it ends the work with its own code and is never retried, compacted or
    folded into a reply."""
    return getattr(exc, "error_code", None) in CREDIT_STOP_CODES


def credits_for(cost_usd: float) -> int:
    """The credits a platform cost of ``cost_usd`` comes to: cents × markup, rounded
    up so a call is never under-charged (1 credit = 1 US cent at Automatos prices)."""
    from config import config

    if not cost_usd or cost_usd <= 0:
        return 0
    return int(math.ceil(round(float(cost_usd) * 100 * float(config.CREDITS_MARKUP), 6)))


@dataclass(frozen=True)
class Funding:
    """How a workspace's platform-key calls are paid for right now."""

    funded_by: str
    spend_buckets: tuple = ()
    spendable: int = 0
    own_keys_plan: bool = False


def _plan_facts(plan: Optional[str]) -> tuple[bool, bool]:
    from services.plan_tiers import is_metered, platform_ai_allowed

    return is_metered(plan), platform_ai_allowed(plan)


def spend_buckets_for(plan: Optional[str], *, background: bool = False) -> tuple:
    """The buckets that may pay for ``plan``'s platform calls, in spend order."""
    _, platform_ai = _plan_facts(plan)
    buckets = SPEND_ORDER if platform_ai else (BUCKET_TRIAL,)
    if background:
        buckets = tuple(b for b in buckets if b != BUCKET_TRIAL)
    return buckets


def free_workspace_ids(db: Any, workspace_ids: Iterable[Any]) -> set:
    """The workspaces among ``workspace_ids`` (as strings) that a free owner owns
    (``BILLING_FREE_OWNER_EMAILS``). No query at all when nobody is free."""
    from config import config

    emails, ids = sorted(config.BILLING_FREE_OWNER_EMAILS), sorted({str(w) for w in workspace_ids if w})
    if not emails or not ids:
        return set()
    rows = db.execute(text(
        "SELECT w.id::text FROM workspaces w JOIN users u ON u.id = w.owner_id "
        "WHERE w.id::text = ANY(:ids) AND lower(u.email) = ANY(:emails)"
    ), {"ids": ids, "emails": emails}).fetchall()
    return {row[0] for row in rows}


def is_free_workspace(db: Any, workspace_id: Any) -> bool:
    return str(workspace_id) in free_workspace_ids(db, [workspace_id])


def funding_for(plan: Optional[str], balance: Balance, *, billing: bool, background: bool = False,
                free: bool = False) -> Funding:
    """Pure: how platform-key calls for a workspace on ``plan`` are paid for.
    ``billing`` is the edition's capability (``core.editions``): off, the owner pays the providers.
    ``free`` — a free owner's workspace — is an allowance whatever the plan."""
    if not billing:
        return Funding(FUNDED_BY_LOCAL)
    metered, platform_ai = _plan_facts(plan)
    if free or not metered:
        return Funding(FUNDED_BY_ALLOWANCE)
    buckets = spend_buckets_for(plan, background=background)
    return Funding(FUNDED_BY_CREDITS, buckets, balance.spendable(buckets), own_keys_plan=not platform_ai)


def workspace_funding(db: Any, workspace_id: Any, *, background: bool = False) -> Funding:
    """:func:`funding_for` for a stored workspace: the plan and balance of the workspace that pays for it
    (itself, or a product's owner, ``services.credits.payer``)."""
    from core import editions
    from core.models.workspaces import Workspace

    billing = editions.current().billing
    if not billing:
        return Funding(FUNDED_BY_LOCAL)
    from services.credits.payer import payer_of

    workspace = db.query(Workspace).get(workspace_id)
    payer = payer_of(db, workspace) if workspace is not None else str(workspace_id)
    if payer != str(workspace_id):  # PRD-274 W5d: a product's workspace spends its owner's credits, on its plan
        workspace = db.query(Workspace).get(payer)
    plan = getattr(workspace, "plan", None)
    return funding_for(plan, read_balance(db, payer), billing=billing, background=background,
                       free=is_free_workspace(db, payer))


def can_pay(funding: Funding, credits: int) -> bool:
    """True when ``funding`` covers a charge of ``credits`` (always, off credits)."""
    return funding.funded_by != FUNDED_BY_CREDITS or funding.spendable >= credits


def paused_error(funding: Funding) -> CreditsExhaustedError:
    return CreditsExhaustedError(own_keys_plan=funding.own_keys_plan)


def has_own_keys(workspace: Any) -> bool:
    """True when the workspace has switched on any key of its own (BYOK), on an install that reads a
    workspace's own key at all (``key_resolver.own_keys_readable``: no install model lock,
    ``WORKSPACE_KEYS_ALLOWED`` on). Where none is read, a switch left on pays for nothing (PRD-287 D14)."""
    if not key_resolver.own_keys_readable():
        return False
    return bool(key_resolver.switched_on_providers(workspace))


def background_allowed(db: Any, workspace_id: Any) -> bool:
    """Whether scheduled work (heartbeats, scheduled tasks, playbook schedules) may
    start: when credits other than the trial remain, or when the workspace has
    keys of its own for its agents to run on. The call-time gate still stops any
    platform call the run makes without credits."""
    from core.models.workspaces import Workspace

    from services.credits.caps import under_cap

    funding = workspace_funding(db, workspace_id, background=True)
    if can_pay(funding, 1) and under_cap(db, workspace_id, funding):
        return True
    return has_own_keys(db.query(Workspace).get(workspace_id))
