"""PRD-316 §4.3, §11.4: the approval a person signs (``automatos.grant.v1`` in a DSSE envelope).

The browser builds the payload, from the hash it worked out itself. ``read_payload`` reads it back strictly, and
``payload_problem`` says why this payload is not the approval this change needs. ``signed_bytes`` is what a
signature covers, and ``challenge_of`` what a passkey is asked to sign.

One change has one approval id (``approval_id``), so the Executor can spend it once and never again.
"""
from __future__ import annotations

import base64
import hashlib
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence

from services.changes.canonical import CanonicalError, canonical_text, read_strict

PAYLOAD_TYPE = "application/vnd.automatos.grant+json"
SCHEMA = "automatos.grant.v1"
STANDARD = "standard"
MAX_LIFETIME_SECONDS = 3_600
CLOCK_SLACK_SECONDS = 60
PROMPT_SECONDS = 120  # how long the browser lets a passkey's prompt stay open (ASK_FOR_MS in lib/changes/passkeys.ts)
MAX_SIGNATURES = 8
_KEYS = frozenset({"schema", "grant_id", "proposal_hash", "audience", "kind", "approver", "issued_at", "expires_at"})

NOT_THIS_CHANGE = "The signature is for a different change from the one on this ticket. Nothing was approved."
NOT_THIS_EXECUTOR = "The signature is for a different Executor. Nothing was approved."
OUT_OF_TIME = "The signature is dated wrongly or lasts too long. Check this device's clock and sign again."


class ApprovalError(ValueError):
    """The payload is not an approval. Its message says why."""


@dataclass(frozen=True)
class Approval:
    """What an approval says, and the exact text that was signed."""

    grant_id: str
    proposal_hash: str
    audience: str
    approver: str
    issued_at: int
    expires_at: int
    text: str


@dataclass(frozen=True)
class Expected:
    """What an approval of one change must say."""

    grant_id: str
    proposal_hash: str
    audience: str
    approver: str
    max_lifetime: int


def approval_id(change_id: Any) -> str:
    """The one approval id a change has."""
    return f"chg-{change_id}"


def subject_of(user_pk: int) -> str:
    """A person as an approval, and the Executor's configuration, name them."""
    return f"user:{int(user_pk)}"


def signed_bytes(payload: str) -> bytes:
    """DSSE's pre-authentication encoding: the exact bytes a signature covers."""
    kind, body = PAYLOAD_TYPE.encode("utf-8"), payload.encode("utf-8")
    return b"DSSEv1 %d %b %d %b" % (len(kind), kind, len(body), body)


def challenge_of(payload: str) -> bytes:
    """What a passkey is asked to sign for this payload."""
    return hashlib.sha256(signed_bytes(payload)).digest()


def read_payload(text: str) -> Approval:
    """The approval ``text`` holds. Only its canonical form is read, so what is signed is what is stored."""
    try:
        value = read_strict(text)
        if not isinstance(value, dict) or frozenset(value) != _KEYS:
            raise ApprovalError("an approval has exactly the fields " + ", ".join(sorted(_KEYS)))
        if canonical_text(value) != text:
            raise ApprovalError("the approval is not in canonical form")
    except CanonicalError as exc:
        raise ApprovalError(str(exc)) from exc
    if value["schema"] != SCHEMA or value["kind"] != STANDARD:
        raise ApprovalError(f"schema must be {SCHEMA} and kind {STANDARD}")
    if any(not isinstance(value[name], str) for name in ("grant_id", "proposal_hash", "audience", "approver")):
        raise ApprovalError("the approval's ids must be text")
    if any(type(value[name]) is not int or value[name] < 0 for name in ("issued_at", "expires_at")):
        raise ApprovalError("the approval's times must be whole numbers of seconds")
    return Approval(text=text, **{name: value[name] for name in _KEYS - {"schema", "kind"}})


def payload_problem(approval: Approval, expected: Expected, now: int) -> Optional[str]:
    """Why ``approval`` is not the approval of this change, or None."""
    if approval.proposal_hash != expected.proposal_hash or approval.grant_id != expected.grant_id:
        return NOT_THIS_CHANGE
    if approval.audience != expected.audience:
        return NOT_THIS_EXECUTOR
    if approval.approver != expected.approver:
        return "The approval names a different person. Nothing was approved."
    lifetime, age = approval.expires_at - approval.issued_at, now - approval.issued_at
    if not 0 < lifetime <= expected.max_lifetime or not -CLOCK_SLACK_SECONDS <= age <= PROMPT_SECONDS + CLOCK_SLACK_SECONDS:
        return OUT_OF_TIME
    return None


def lifetime_for(executor_limit: int) -> int:
    """How long an approval may live: an hour, or less where the Executor allows less."""
    return min(MAX_LIFETIME_SECONDS, max(1, executor_limit))


def envelope_text(payload: str, signatures: Sequence[Mapping[str, Any]]) -> str:
    """The signed approval as the Executor reads it."""
    envelope: Dict[str, Any] = {
        "payloadType": PAYLOAD_TYPE, "payload": base64.b64encode(payload.encode("utf-8")).decode("ascii"),
        "signatures": [dict(signature) for signature in signatures],
    }
    return canonical_text(envelope)
