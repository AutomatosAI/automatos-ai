"""PRD-313 §4.6: may a job that signs what it deletes take the database's word for it?

Retention deletes a row for its date and signs a receipt that says so. Somebody with the database's password can
write any date, and the receipt would then explain away a row that they wanted gone. So before a row goes it is held
against the seal that lists it, and before a seal goes it is held against the chain. What does not agree stays, for the
check to report.

A seal is good when its own signature is, or when a later seal with a good signature holds it, by the hash that each
seal has of the one before. So a log whose old key was lost still expires, once a new key has sealed a row.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from sqlalchemy import text
from sqlalchemy.orm import Session

from core.workspaces.audit_canonical import row_hash, rows_hash, seal_hash
from core.workspaces.audit_seals import NO_WORKSPACE
from core.workspaces.audit_signing import ALTERED, KEY_UNKNOWN, check, is_signed_by, known_keys, signing_key

_ONWARD = text("""
    SELECT * FROM audit_seals WHERE coalesce(workspace_id, CAST(:none AS uuid)) = CAST(:ws AS uuid) AND number >= :first
    ORDER BY number
""")
_LISTS = text("""
    SELECT r.seal_id, r.row_id, r.row_hash, r.signed, s.workspace_id, s.number, s.rows_hash FROM audit_seal_rows r
    JOIN audit_seals s ON s.id = r.seal_id
    WHERE r.seal_id IN (SELECT seal_id FROM audit_seal_rows WHERE row_id = ANY(CAST(:rows AS integer[])))
    ORDER BY r.seal_id, r.row_id
""")


def is_good(seal: Mapping[str, Any], keys: Mapping[str, Any]) -> bool:
    """Its hash is the hash of what it says, and signed."""
    return seal["hash"] == seal_hash(seal) and is_signed_by(keys, seal["key_id"], seal["hash"], seal["signature"])


class Vouching:
    """For one run: what was found good is not read again."""

    def __init__(self, db: Session) -> None:
        self.db, self.keys = db, known_keys()
        self._good: Dict[str, Tuple[int, int]] = {}  # of each chain, the seals that were last found good

    def seals(self, workspace_id: Optional[Any], first: int, last: int) -> bool:
        """Whether the seals from ``first`` to ``last`` are the app's own."""
        chain = str(workspace_id or NO_WORKSPACE)
        start, end = self._good.get(chain, (0, -1))
        if start <= first and last <= end:
            return True
        reached = self._reached(chain, first, last)
        if reached is not None:
            self._good[chain] = (first, reached)
        return reached is not None

    def _reached(self, chain: str, first: int, last: int) -> Optional[int]:
        """The seal that vouches for them, or None. Without a key, on a chain that never had one, it is the last."""
        before: Optional[Mapping[str, Any]] = None
        with self.db.execute(_ONWARD, {"ws": chain, "none": NO_WORKSPACE, "first": first},
                             execution_options={"yield_per": 100}) as onward:
            for seal in onward.mappings():
                follows = before is None or (seal["number"], seal["previous_hash"]) == (before["number"] + 1, before["hash"])
                if not follows or seal["hash"] != seal_hash(seal):
                    return None
                if seal["number"] >= last and is_good(seal, self.keys):
                    return seal["number"]
                before = seal
        if before is None or before["number"] < last or before["signature"] is not None or signing_key() is not None:
            return None
        return before["number"]

    def rows(self, rows: Sequence[Mapping[str, Any]]) -> Dict[int, bool]:
        """For each audit row, whether it is what was written. One with no seal yet has only itself to say so."""
        lists: Dict[int, list] = {}
        seals: Dict[int, Mapping[str, Any]] = {}
        for each in self.db.execute(_LISTS, {"rows": [row["id"] for row in rows]}).mappings():
            lists.setdefault(each["seal_id"], []).append((each["row_id"], each["row_hash"], each["signed"]))
            seals[each["seal_id"]] = each
        said = {row_id: listed for seal_id, listed_rows in lists.items() if self._is_the_list(seals[seal_id], listed_rows)
                for row_id, listed, _signed in listed_rows}
        sealed = {row_id for listed_rows in lists.values() for row_id, _hash, _signed in listed_rows}
        return {row["id"]: said.get(row["id"]) == row_hash(row) if row["id"] in sealed
                else check(row, self.keys) not in (ALTERED, KEY_UNKNOWN) for row in rows}

    def _is_the_list(self, seal: Mapping[str, Any], listed: Sequence[Tuple[int, str, bool]]) -> bool:
        return seal["rows_hash"] == rows_hash(listed) and self.seals(seal["workspace_id"], seal["number"], seal["number"])


__all__ = ["Vouching", "is_good"]
