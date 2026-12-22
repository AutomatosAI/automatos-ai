"""PRD-313 US-207: the anchor, a signed list of the newest seal of each chain, to keep somewhere else (§4.6).

A copy of the database from last week has good signatures and unbroken chains, and so has a chain whose newest seals
were cut off. Nothing in the database can show either. A list that was saved elsewhere can.
"""
from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional

from sqlalchemy import text
from sqlalchemy.orm import Session

from core.workspaces.audit_canonical import canonical
from core.workspaces.audit_receipts import SEALS_EXPIRED, WORKSPACE_CLOSED, AuditReceipt, is_genuine
from core.workspaces.audit_seals import NO_WORKSPACE, AuditSeal, in_chain
from core.workspaces.audit_signing import (
    ALTERED, INTACT, KEY_UNKNOWN, NOT_SIGNED, Key, is_signed_by, signature, signing_key,
)

ANCHOR_VERSION = "automatos-audit-anchor-1"
# What has become of a seal that an anchor names.
HERE, EXPIRED, CLOSED, GONE, REPLACED = "here", "expired", "workspace_closed", "gone", "replaced"
_NEWEST = text("""
    SELECT DISTINCT ON (coalesce(workspace_id, CAST(:none AS uuid))) workspace_id, number, hash, created_at, signature
    FROM audit_seals ORDER BY coalesce(workspace_id, CAST(:none AS uuid)), number DESC
""")
_MOST_CHAINS = 1_000_000
_BIGGEST = 2 ** 31 - 1


class NotAnAnchor(ValueError):
    """What was given is not an anchor that this can read."""


def make_anchor(db: Session, workspace_id: Optional[Any] = None, *, every: bool = False) -> Dict[str, Any]:
    """The newest seal of the workspace's chain or, for the install's operator, of ``every`` chain."""
    rows = [seal._mapping for seal in (
        db.execute(_NEWEST, {"none": NO_WORKSPACE}) if every else
        db.query(AuditSeal.workspace_id, AuditSeal.number, AuditSeal.hash, AuditSeal.created_at, AuditSeal.signature)
        .filter(in_chain(workspace_id)).order_by(AuditSeal.number.desc()).limit(1))]
    anchor: Dict[str, Any] = {
        "version": ANCHOR_VERSION, "made_at": datetime.now(timezone.utc).isoformat(),
        "chains": [{"workspace_id": _said(row["workspace_id"]), "number": row["number"], "hash": row["hash"],
                    "signed": row["signature"] is not None, "sealed_at": row["created_at"].astimezone(timezone.utc).isoformat()} for row in rows],
    }
    key = signing_key()
    return {**anchor, "key_id": key.name if key else None,
            "signature": signature(key, _signed_text(anchor)) if key else None}


def read_anchor(given: Any, keys: Mapping[str, Key]) -> str:
    """What its signature says. Raises ``NotAnAnchor`` for anything else than an anchor."""
    if not isinstance(given, Mapping) or given.get("version") != ANCHOR_VERSION:
        raise NotAnAnchor(f"an anchor is a JSON object whose version is {ANCHOR_VERSION}")
    chains = given.get("chains")
    if not isinstance(chains, list) or len(chains) > _MOST_CHAINS or not all(_is_chain(chain) for chain in chains):
        raise NotAnAnchor("each of an anchor's chains has a workspace_id, a number and a hash")
    if not all(isinstance(given.get(name), (str, type(None))) for name in ("made_at", "key_id", "signature")):
        raise NotAnAnchor("an anchor's made_at, key_id and signature are text")
    if given.get("signature") is None:
        return NOT_SIGNED
    if given.get("key_id") not in keys:
        return KEY_UNKNOWN
    good = is_signed_by(keys, given["key_id"], _signed_text(given), given["signature"])
    return INTACT if good else ALTERED


def against(db: Session, chain: Mapping[str, Any], keys: Mapping[str, Key], *, anchor_is_signed: bool) -> str:
    """What has become of the seal that an anchor names. One that was signed and is not any more is not the same: with
    its signature gone, a log can be made to look like one from before there was a key. An install with no key has receipts with no signature: one
    is taken for the app's own only while neither the anchor nor the chain says that there was a key."""
    workspace_id, number = chain["workspace_id"], chain["number"]
    seals = db.query(AuditSeal).filter(in_chain(workspace_id))
    found = seals.filter(AuditSeal.number == number).with_entities(AuditSeal.hash, AuditSeal.signature).first()
    if found is not None:
        lost_its_signature = chain.get("signed") and found.signature is None
        return HERE if found.hash == chain["hash"] and not lost_its_signature else REPLACED
    unsigned_too = not anchor_is_signed and seals.filter(AuditSeal.signature.isnot(None)).first() is None
    for kind, answer in ((SEALS_EXPIRED, EXPIRED), (WORKSPACE_CLOSED, CLOSED)):
        if any(_accounts_for(receipt, chain) for receipt in _receipts(db, workspace_id, kind)
               if is_genuine(receipt, keys) or (unsigned_too and receipt.signature is None)):
            return answer
    return GONE


def _accounts_for(receipt: AuditReceipt, chain: Mapping[str, Any]) -> bool:
    """The receipt says that the chain got as far as this seal before it, and those before it, went."""
    last = receipt.body if receipt.kind == SEALS_EXPIRED else receipt.body.get("last_seal") or {}
    number = last.get("through", last.get("number"))
    if not isinstance(number, int) or number < chain["number"]:
        return False
    return number > chain["number"] or last.get("hash") == chain["hash"]


def _receipts(db: Session, workspace_id: Optional[str], kind: str) -> List[AuditReceipt]:
    theirs = AuditReceipt.workspace_id.is_(None) if workspace_id is None else AuditReceipt.workspace_id == workspace_id
    return db.query(AuditReceipt).filter(theirs, AuditReceipt.kind == kind).all()


def _signed_text(anchor: Mapping[str, Any]) -> str:
    said = canonical([anchor["version"], anchor.get("made_at"), anchor["chains"]])
    return hashlib.sha256(said.encode("utf-8")).hexdigest()


def _is_chain(chain: Any) -> bool:
    if not isinstance(chain, Mapping) or not isinstance(chain.get("hash"), str):
        return False
    number = chain.get("number")
    if isinstance(number, bool) or not isinstance(number, int) or not 0 < number <= _BIGGEST:
        return False
    if not all(isinstance(value, (str, int, type(None))) for value in chain.values()):
        return False
    try:
        return chain["workspace_id"] is None or str(uuid.UUID(chain["workspace_id"])) == chain["workspace_id"]
    except (KeyError, ValueError, TypeError, AttributeError):
        return False


def _said(workspace_id: Any) -> Optional[str]:
    return str(workspace_id) if workspace_id is not None else None


__all__ = ["ANCHOR_VERSION", "CLOSED", "EXPIRED", "GONE", "HERE", "REPLACED", "NotAnAnchor", "against", "make_anchor",
           "read_anchor"]
