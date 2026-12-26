"""The one-time trial, as credits (PRD-265 US-005; PRD-222 W1·S9 before it).

A new account's first workspace gets ``TRIAL_CREDITS`` (500) in the ``trial``
bucket, through the ledger. Once per person: the grant is keyed on its owner
(``source_type = 'trial_grant'``, ``source_ref = <owner id>``), so the ledger's
unique key refuses a second one whichever workspace asks. Grants pause — and the
person stays eligible — when the kill switch (``TRIAL_ENABLED``) is off or today's
platform-wide trial spend has reached ``TRIAL_GLOBAL_DAILY_CREDITS``; trials
already granted keep working.

Spending the trial is ordinary ask accounting (``services/credits/asks.py``): the
trial bucket is spent first. Background work is never paid from it.
"""
from __future__ import annotations

import logging
import uuid
from contextlib import nullcontext
from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import text

from services.credits.ledger import (
    BUCKET_TRIAL,
    KIND_ADJUST,
    KIND_GRANT,
    Entry,
    is_recorded,
    read_balance,
    record,
)

logger = logging.getLogger(__name__)

SOURCE_TRIAL_GRANT = "trial_grant"
SOURCE_TRIAL_RESET = "trial_reset"

GRANTED = "granted"
DISABLED = "disabled"
ALREADY_HELD = "already_held"
DAILY_CAP_REACHED = "daily_cap_reached"
DISPOSABLE_DOMAIN = "disposable_domain"
VELOCITY_LIMITED = "velocity_limited"

# PRD-304 Wave 1: warn ops once per UTC day per process when daily trial pool >= 75%.
TRIAL_POOL_WARN_RATIO = 0.75
DEFAULT_MAX_GRANTS_PER_DOMAIN_PER_DAY = 5
_pool_warned_utc_date: Optional[str] = None

# Internal placeholder email domains minted when Clerk omits an email claim; never
# treated as a real customer domain for velocity throttling.
_PLACEHOLDER_EMAIL_DOMAINS: frozenset[str] = frozenset({
    "pending",
    "clerk.placeholder",
})

DISPOSABLE_EMAIL_DOMAINS: frozenset[str] = frozenset({
    "10minutemail.com",
    "dispostable.com",
    "getnada.com",
    "guerrillamail.com",
    "guerrillamailblock.com",
    "maildrop.cc",
    "mailinator.com",
    "sharklasers.com",
    "temp-mail.org",
    "tempmail.com",
    "throwaway.email",
    "trashmail.com",
    "yopmail.com",
})

# Major consumer webmail domains are excluded from per-domain daily burst caps
# so organic signups on Gmail/Outlook/iCloud are never throttled by unrelated users.
PUBLIC_EMAIL_DOMAINS: frozenset[str] = frozenset({
    "fastmail.com",
    "gmail.com",
    "googlemail.com",
    "hotmail.com",
    "icloud.com",
    "live.com",
    "me.com",
    "outlook.com",
    "proton.me",
    "protonmail.com",
    "yahoo.com",
})


def email_domain(email: Optional[str]) -> Optional[str]:
    """Return the lowercased email domain (stripped of trailing FQDN dots), or None."""
    if not isinstance(email, str) or "@" not in email:
        return None
    domain = email.rsplit("@", 1)[1].strip().rstrip(".").lower()
    if not domain or domain in _PLACEHOLDER_EMAIL_DOMAINS:
        return None
    return domain


def is_disposable_email_domain(email: Optional[str]) -> bool:
    """True when ``email`` matches a known throwaway/disposable provider or its subdomain."""
    domain = email_domain(email)
    if not domain:
        return False
    return any(domain == d or domain.endswith("." + d) for d in DISPOSABLE_EMAIL_DOMAINS)


def _savepoint(db: Any):
    """Use a SAVEPOINT when backed by SQLAlchemy so a best-effort query error never aborts Postgres."""
    return db.begin_nested() if hasattr(db, "begin_nested") else nullcontext()


def _owner_email(db: Any, owner_id: Any) -> Optional[str]:
    """Best-effort lookup of ``users.email`` for velocity / disposable-domain checks."""
    if owner_id is None:
        return None
    try:
        with _savepoint(db):
            row = db.execute(text("SELECT email FROM users WHERE id = :oid LIMIT 1"), {"oid": owner_id}).fetchone()
        return str(row[0]) if row and row[0] else None
    except Exception:  # noqa: BLE001 — lightweight test doubles may not back users table
        return None


def domain_trial_grants_today(db: Any, domain: str) -> int:
    """Count today's UTC trial grants issued to owners sharing ``domain``."""
    normalized = domain.strip().rstrip(".").lower()
    if not normalized:
        return 0
    try:
        with _savepoint(db):
            row = db.execute(
                text(
                    "SELECT COUNT(*) FROM credit_ledger cl "
                    "JOIN users u ON cl.source_ref = u.id::text "
                    "WHERE cl.source_type = :src "
                    "  AND cl.created_at >= date_trunc('day', now() AT TIME ZONE 'utc') AT TIME ZONE 'utc' "
                    "  AND u.email LIKE '%@%' "
                    "  AND BTRIM(LOWER(SPLIT_PART(u.email, '@', -1)), E' \\t\\r\\n.') = :domain"
                ),
                {"src": SOURCE_TRIAL_GRANT, "domain": normalized},
            ).fetchone()
        return max(0, int(row[0] or 0)) if row else 0
    except Exception:  # noqa: BLE001 — never fail-crash trial evaluation on stub DBs
        return 0


def owner_ref(workspace_id: Any, owner_id: Any) -> str:
    """The once-per-person key: the owner, or the workspace when it has none."""
    return str(owner_id) if owner_id is not None else f"workspace:{workspace_id}"


def trial_spent_today(db: Any) -> int:
    """Trial credits spent today (UTC), platform-wide, net of refunds."""
    row = db.execute(text(
        "SELECT COALESCE(-SUM(credits), 0) FROM credit_ledger "
        "WHERE bucket = 'trial' AND kind IN ('debit', 'refund') "
        "AND created_at >= date_trunc('day', now() AT TIME ZONE 'utc') AT TIME ZONE 'utc'"
    )).fetchone()
    return max(0, int(row[0] or 0)) if row else 0


def decide_trial_grant(
    *,
    enabled: bool,
    already_held: bool,
    spent_today: int,
    daily_cap: int,
    disposable_domain: bool = False,
    velocity_limited: bool = False,
) -> str:
    """Pure: ``granted``, or why not (``disabled`` | ``already_held`` | ``disposable_domain`` |
    ``velocity_limited`` | ``daily_cap_reached``)."""
    if not enabled:
        return DISABLED
    if already_held:
        return ALREADY_HELD
    if disposable_domain:
        return DISPOSABLE_DOMAIN
    if velocity_limited:
        return VELOCITY_LIMITED
    if spent_today >= daily_cap:
        return DAILY_CAP_REACHED
    return GRANTED


_DOMAIN_VELOCITY_LOCK_NS = 0x54524941  # "TRIA" — 2-arg advisory lock namespace


def _check_domain_velocity(db: Any, domain: Optional[str], *, limit: int = DEFAULT_MAX_GRANTS_PER_DOMAIN_PER_DAY) -> bool:
    """True when a non-public custom domain has reached its daily trial grant burst ceiling.

    Takes a transaction-scoped PostgreSQL advisory lock keyed on ``(ns, domain)``
    when backed by Postgres so concurrent signups from the same domain are serialized.
    """
    if not domain or domain in PUBLIC_EMAIL_DOMAINS or limit <= 0:
        return False
    try:
        with _savepoint(db):
            db.execute(
                text("SELECT pg_advisory_xact_lock(:ns, hashtext(:domain))"),
                {"ns": _DOMAIN_VELOCITY_LOCK_NS, "domain": domain},
            )
    except Exception:  # noqa: BLE001 — lightweight test doubles may not support advisory locks
        pass
    return domain_trial_grants_today(db, domain) >= limit


def _maybe_warn_pool_utilization(spent_today: int, daily_cap: int) -> None:
    """Emit an operational warning once per UTC day (per process) once utilization crosses 75%."""
    global _pool_warned_utc_date
    if daily_cap > 0 and spent_today >= daily_cap * TRIAL_POOL_WARN_RATIO:
        today = datetime.now(timezone.utc).date().isoformat()
        if _pool_warned_utc_date == today:
            return
        _pool_warned_utc_date = today
        pct = min(100, int((spent_today / daily_cap) * 100))
        logger.warning(
            "Trial daily credit pool utilization high: %d%% (%d/%d credits spent today)",
            pct, spent_today, daily_cap,
        )


def grant_trial(db: Any, workspace_id: Any, *, owner_id: Any, email: Optional[str] = None) -> Optional[int]:
    """Grant the one-time trial to a freshly provisioned workspace.

    Returns the credits granted (the caller commits), or None when skipped,
    always logging why. A pause is a normal, visible outcome, never an error.
    """
    from config import config
    from services.credits.payer import is_paid_by_its_product

    if is_paid_by_its_product(db, workspace_id):  # PRD-274 W5d: its product's owner pays; it has no trial
        logger.info("Trial grant skipped for workspace %s: its product's owner pays for it", workspace_id)
        return None
    ref = owner_ref(workspace_id, owner_id)
    enabled = bool(config.TRIAL_ENABLED)
    already_held = is_recorded(db, SOURCE_TRIAL_GRANT, ref) if enabled else False
    spent_today = trial_spent_today(db) if (enabled and not already_held) else 0
    disposable = False
    velocity_limited = False
    if enabled and not already_held:
        _maybe_warn_pool_utilization(spent_today, config.TRIAL_GLOBAL_DAILY_CREDITS)
        if getattr(config, "TRIAL_ABUSE_CONTROLS_ENABLED", False):
            owner_email = email if email is not None else _owner_email(db, owner_id)
            domain = email_domain(owner_email)
            disposable = is_disposable_email_domain(owner_email)
            domain_cap = int(getattr(config, "TRIAL_MAX_GRANTS_PER_DOMAIN_PER_DAY", DEFAULT_MAX_GRANTS_PER_DOMAIN_PER_DAY))
            velocity_limited = False if disposable else _check_domain_velocity(db, domain, limit=domain_cap)

    decision = decide_trial_grant(
        enabled=enabled,
        already_held=already_held,
        spent_today=spent_today,
        daily_cap=config.TRIAL_GLOBAL_DAILY_CREDITS,
        disposable_domain=disposable,
        velocity_limited=velocity_limited,
    )
    if decision == GRANTED:
        entry = Entry(kind=KIND_GRANT, source_type=SOURCE_TRIAL_GRANT, source_ref=ref,
                      credits=int(config.TRIAL_CREDITS), bucket=BUCKET_TRIAL, actor="system",
                      reason="one-time trial")
        decision = GRANTED if record(db, workspace_id, entry) else ALREADY_HELD
    if decision != GRANTED:
        logger.info("Trial grant skipped for workspace %s (owner=%s): %s (spent today %d/%d)",
                    workspace_id, owner_id, decision, spent_today, config.TRIAL_GLOBAL_DAILY_CREDITS)
        return None
    logger.info("Trial granted for workspace %s (owner=%s): %d credits", workspace_id, owner_id, config.TRIAL_CREDITS)
    return int(config.TRIAL_CREDITS)


def maybe_grant_deferred_trial(db: Any, workspace_id: Any) -> Optional[int]:
    """Retry a trial grant for an active personal workspace that stayed eligible after a pause.

    Called only when an interactive ask finds zero spendable credits on a metered workspace.
    Uses a single indexed eligibility query so already-granted, non-personal, paused, or
    inactive workspaces short-circuit immediately without extra queries or INFO log noise.
    """
    from config import config

    if not config.TRIAL_ENABLED or not workspace_id:
        return None
    try:
        with _savepoint(db):
            row = db.execute(
                text(
                    "SELECT w.owner_id FROM workspaces w "
                    "WHERE w.id = CAST(:ws AS uuid) "
                    "  AND w.is_personal = TRUE "
                    "  AND w.deleted_at IS NULL "
                    "  AND w.is_active = TRUE "
                    "  AND w.paused_at IS NULL "
                    "  AND w.owner_id IS NOT NULL "
                    "  AND NOT EXISTS ("
                    "    SELECT 1 FROM credit_ledger cl "
                    "    WHERE cl.source_type = :src AND cl.source_ref = w.owner_id::text"
                    "  ) "
                    "LIMIT 1"
                ),
                {"ws": str(workspace_id), "src": SOURCE_TRIAL_GRANT},
            ).fetchone()
    except Exception:  # noqa: BLE001 — stub DBs in unit tests may lack workspaces/credit_ledger tables
        return None
    if not row or row[0] is None:
        return None
    return grant_trial(db, workspace_id, owner_id=row[0])


def reset_trial(db: Any, workspace_id: Any, *, owner_id: Any) -> Optional[int]:
    """The dev onboarding reset (PRD-222 W1·S10): bring the trial back to full.

    The once-per-person grant never repeats, so a workspace that already held its
    trial gets an adjustment back up to ``TRIAL_CREDITS``; one that never held it
    gets the ordinary grant (and its pauses). Returns the trial balance after, or
    None when paused. Does not commit.
    """
    from config import config

    if not is_recorded(db, SOURCE_TRIAL_GRANT, owner_ref(workspace_id, owner_id)):
        return grant_trial(db, workspace_id, owner_id=owner_id)
    if not config.TRIAL_ENABLED:
        return None
    top_up = int(config.TRIAL_CREDITS) - read_balance(db, workspace_id).trial
    if top_up:
        record(db, workspace_id, Entry(
            kind=KIND_ADJUST, source_type=SOURCE_TRIAL_RESET, source_ref=uuid.uuid4().hex,
            credits=top_up, bucket=BUCKET_TRIAL, actor="onboarding-reset", reason="dev onboarding reset",
        ))
    return int(config.TRIAL_CREDITS)
