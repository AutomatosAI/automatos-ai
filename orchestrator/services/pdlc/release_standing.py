"""Whether the image of a signed release may still be used: one answer for the screens that offer it and the routes that deploy it.

A release is stored with ``provenance_verified`` as soon as its change is asked for, before anybody signed it, and it stays stored
when it is rolled back. So a verified row alone says nothing about today. Read-only."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from core.models.change_proposals import ChangeProposal
from core.models.pdlc_releases import (
    RELEASE_STATUS_FAILED,
    RELEASE_STATUS_RELEASED,
    RELEASE_STATUS_RELEASING,
    RELEASE_STATUS_ROLLED_BACK,
    RELEASE_STATUS_WATCHING,
    PdlcRelease,
)
from services.changes import states
from services.pdlc.gitops_bridge import BuildNotUsableError
from services.pdlc.release_state import read_release_live_state

RELEASED = "released"
UNSIGNED = "release_unsigned"
RELEASING = "release_running"
HELD = "release_held"
NOT_MADE = "release_not_made"
WITHDRAWN = "build_withdrawn"

# ``watching`` is a change that was applied and is still under check: the Executor may yet take it back.
_BY_STATUS: Dict[str, str] = {
    RELEASE_STATUS_RELEASED: RELEASED, RELEASE_STATUS_WATCHING: RELEASING, RELEASE_STATUS_RELEASING: RELEASING,
    RELEASE_STATUS_FAILED: WITHDRAWN, RELEASE_STATUS_ROLLED_BACK: WITHDRAWN,
}
_WHY_NOT: Dict[str, str] = {
    UNSIGNED: "The release of this build is waiting to be signed. Somebody has to sign it on its ticket first.",
    RELEASING: "This build is still being released. Come back when its release is done and checked.",
    HELD: "The release of this build is held until somebody looks at it. Look at its ticket first.",
    NOT_MADE: "The release of this build was turned down or ran out before anything was released. Start a new signed release first.",
    WITHDRAWN: "This build failed or was rolled back, or a rollback of it was asked for. Start a new signed release first.",
}
# Fit for an environment that needs no approval, where a build is tried before it is released. Said next to the build there.
NOT_RELEASED_YET: Dict[str, str] = {
    UNSIGNED: "Not released yet: its release is waiting to be signed.",
    RELEASING: "Not released yet: it is still being released.",
    HELD: "Not released yet: its release is held until somebody looks at it.",
}


def _nothing_was_applied(change: ChangeProposal) -> bool:
    """The change ended without touching anything: refused by the Executor, or turned down or out of time before it was collected."""
    if change.state == states.REFUSED:
        return True
    return change.state in (states.DECLINED, states.EXPIRED) and change.collected_at is None


def standing_of(db: Session, release: PdlcRelease) -> str:
    proposal, rollback, status, _released_at, _rolled_back_at = read_release_live_state(db, release)
    if rollback is not None and not _nothing_was_applied(rollback):
        return WITHDRAWN  # from the moment it is asked for: a rollback that is under way must not race a new deploy
    if proposal is not None and proposal.state == states.ROLLING_BACK:
        return WITHDRAWN
    if proposal is not None and _nothing_was_applied(proposal):
        return NOT_MADE
    if proposal is not None and proposal.state == states.HELD:
        return HELD
    return _BY_STATUS.get(status, UNSIGNED)


def _refuse(standing: str) -> BuildNotUsableError:
    return BuildNotUsableError(standing, _WHY_NOT[standing])


def release_to_use(
    db: Session, workspace_id: UUID, app_id: UUID, *, digest: str, commit_sha: str, release_id: Optional[UUID] = None,
    released_only: bool = True,
) -> Optional[Tuple[PdlcRelease, str]]:
    """The verified release that lets this image be deployed, and where it stands. None when there is no such release at all.

    Raises ``BuildNotUsableError`` when there is one and it may not be used. What happened last to the image counts, so one that was
    rolled back does not come back through an older release of it."""
    rows: List[PdlcRelease] = (
        db.query(PdlcRelease)
        .filter(
            PdlcRelease.workspace_id == workspace_id, PdlcRelease.app_id == app_id,
            PdlcRelease.image_digest == digest, PdlcRelease.provenance_verified.is_(True),
        )
        .order_by(PdlcRelease.created_at.desc(), PdlcRelease.id.desc())
        .all()
    )
    stands: List[Tuple[PdlcRelease, str]] = [(row, standing_of(db, row)) for row in rows]
    asked = [
        (row, standing) for row, standing in stands
        if row.commit_sha.lower() == commit_sha.lower() and (release_id is None or row.id == release_id)
    ]
    if not asked:
        return None
    if next((standing for _row, standing in stands if standing in (RELEASED, WITHDRAWN)), None) == WITHDRAWN:
        raise _refuse(WITHDRAWN)
    found = next((each for each in asked if each[1] == RELEASED), None)
    if found is None and not released_only:
        found = next((each for each in asked if each[1] in NOT_RELEASED_YET), None)
    if found is None:
        raise _refuse(asked[0][1])
    return found


__all__ = ["HELD", "NOT_MADE", "NOT_RELEASED_YET", "RELEASED", "RELEASING", "UNSIGNED", "WITHDRAWN", "release_to_use", "standing_of"]
