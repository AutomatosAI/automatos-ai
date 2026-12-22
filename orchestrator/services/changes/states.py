"""PRD-316 §5: where a change stands, and which report may move it.

A person or core moves a change as far as ``signed``. After that only the Executor's reports move it, because it
alone knows what it did: a report stands even when core had already marked the approval ``expired``.
"""
from __future__ import annotations

from typing import Dict, FrozenSet

REQUESTED = "requested"
DRAFTED = "drafted"
SIGNED = "signed"
APPLYING = "applying"
APPLIED = "applied"
HELD = "held"
VERIFIED = "verified"
ROLLING_BACK = "rolling_back"
ROLLED_BACK = "rolled_back"
ROLLBACK_BLOCKED = "rollback_blocked"
REFUSED = "refused"
DECLINED = "declined"
EXPIRED = "expired"

STATES = (REQUESTED, DRAFTED, SIGNED, APPLYING, APPLIED, HELD, VERIFIED, ROLLING_BACK, ROLLED_BACK, ROLLBACK_BLOCKED,
          REFUSED, DECLINED, EXPIRED)
# What the Executor reports, and the audit row each leaves, written out so that a search finds it (PRD-313).
REPORT_ROWS: Dict[str, str] = {
    APPLYING: "change:applying", APPLIED: "change:applied", HELD: "change:held", VERIFIED: "change:verified",
    ROLLING_BACK: "change:rolling_back", ROLLED_BACK: "change:rolled_back",
    ROLLBACK_BLOCKED: "change:rollback_blocked", REFUSED: "change:refused",
}
REPORTED = tuple(REPORT_ROWS)
# What an ask is compared with, and counted against: nobody has said how it ended.
STILL_OPEN = (REQUESTED, DRAFTED, SIGNED, APPLYING)
ENDED: FrozenSet[str] = frozenset({VERIFIED, ROLLED_BACK, ROLLBACK_BLOCKED, REFUSED, DECLINED, EXPIRED})

# How far along each state is. A held change can still be verified, or rolled back. An approval taken back, or one
# that ran out, may already have been collected: what the Executor did then is still what happened.
_REACHED: Dict[str, int] = {SIGNED: 0, EXPIRED: 0, DECLINED: 0, APPLYING: 1, APPLIED: 2, HELD: 3, ROLLING_BACK: 4,
                            VERIFIED: 5, ROLLED_BACK: 5, ROLLBACK_BLOCKED: 5, REFUSED: 5}
_LAST = 5


def moves_on(state: str, reported: str) -> bool:
    """Whether a report of ``reported`` moves a change that stands at ``state``. The same report again, or one
    older than what core holds, does not."""
    held = _REACHED.get(state)
    return held is not None and held < _LAST and _REACHED[reported] > held
