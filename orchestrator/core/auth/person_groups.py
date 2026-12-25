"""PRD-320 US-301: which groups a person is in, from the claim that ``OIDC_CLAIM_GROUPS`` names.

Off unless that setting is there. Then each sign-in through the organisation's identity provider writes what it says, over what
was there. Only the provider that people sign in with now counts: the same name from another one is another group, and what an
earlier provider said is only shown. Nothing here lets anybody in, and no role comes from a group."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Collection, Dict, FrozenSet, List, Mapping, Optional, Tuple

from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from config import config
from core.auth.access_rule import normalised_issuer
from core.models.person_groups import PersonGroups

NAME_MAX = 255


def are_read() -> bool:
    return bool(config.OIDC_CLAIM_GROUPS)


def in_claim(claims: Mapping[str, Any]) -> Optional[Tuple[str, ...]]:
    """The names in the claim, or None when the provider sent none. A name that no workflow could use is left out."""
    claim = claims.get(config.OIDC_CLAIM_GROUPS)
    if isinstance(claim, str):
        claim = [claim]
    if not isinstance(claim, (list, tuple)):
        return None
    return tuple(sorted({one for one in claim if isinstance(one, str) and is_a_name(one)}))


def is_a_name(name: str) -> bool:
    return 0 < len(name) <= NAME_MAX and name == name.strip() and name.isprintable()


def keep(db: Session, user_id: int, issuer: str, claims: Mapping[str, Any], *, now: Optional[datetime] = None) -> None:
    """Write what this sign-in says, in the caller's transaction. Without the setting it does nothing."""
    if not are_read():
        return
    names = in_claim(claims)
    row = {"names": list(names or ()), "sent": names is not None, "read_at": now or datetime.now(timezone.utc)}
    db.execute(insert(PersonGroups).values(user_id=user_id, issuer=issuer, **row).on_conflict_do_update(
        index_elements=["user_id", "issuer"], set_=row))


def rows_of(db: Session, people: Collection[int]) -> List[PersonGroups]:
    if not are_read() or not people:
        return []
    return db.query(PersonGroups).filter(PersonGroups.user_id.in_(list(people))).order_by(PersonGroups.user_id).all()


def counts(row: PersonGroups) -> bool:
    """Whether it is from the provider that people sign in with now."""
    return normalised_issuer(row.issuer) == normalised_issuer(config.OIDC_ISSUER)


def by_person(db: Session, people: Collection[int]) -> Dict[int, FrozenSet[str]]:
    """The groups that count, of each of these people who is in any."""
    return {row.user_id: frozenset(row.names) for row in rows_of(db, people) if row.names and counts(row)}
