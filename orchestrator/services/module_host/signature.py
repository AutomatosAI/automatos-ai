"""PRD-288 US-102 (§9.1 "The signature", D13) — a module's signature, checked.

The signature travels beside the manifest, never inside it::

    {"form": "automatos-module-signature/v1", "algorithm": "ed25519", "keyId": "ed25519:...", "signature": "..."}

It is an Ed25519 signature over ``signed_bytes.signed_bytes(manifest)``: the canonical text of
``{form, id, version, digest}`` (``signed_payload``), as ASCII. ``signed_bytes.py`` is the one definition of those
bytes and needs only the standard library; ``SIGNATURE_FORM`` and ``signed_payload`` are re-exported here. The digest
is the sha256 of the manifest's canonical bytes (``manifest.manifest_digest``), so it covers every file the manifest
lists. The payload names its own form, so a theme's signature, over ``{id, version, digest, files}``, never verifies
as a module's.

``check_signature`` checks it against the install's trusted signing keys, the keys file themes use
(``themes.signature_verify``), and only against the keys that sign modules: an entry's ``signs`` lists
``modules`` (an entry without ``signs`` signs themes only). It applies the revocation feed as themes do
(``signature_state.feed_checked``):

* **No signature**: refused in a reserved namespace (``ids.RESERVED_NAMESPACES``, ``automatos``); in any other
  namespace the module is taken, not reviewed (``SignatureVerdict(False, None)``).
* **A signature**: its shape is exactly the four keys above, with this form and this algorithm. It is taken only
  when an active key that signs modules verifies it, the feed has not revoked that key, and that key is the one
  ``keyId`` names; then the module is reviewed, by that key. Anything else is refused, in every namespace: a key
  that verifies the signature but does not sign modules counts as no key at all.

No role changes any of this: the check takes no caller.
"""
from __future__ import annotations

import logging
from typing import Any, Mapping, NamedTuple, Optional, Sequence, Tuple

from sqlalchemy.orm import Session

from services.module_host.errors import ManifestRefused, shown
from services.module_host.ids import RESERVED_NAMESPACES
from services.module_host.manifest import Manifest
from services.module_host.signed_bytes import SIGNATURE_FORM, signed_payload
from services.themes.signature_state import feed_checked
from services.themes.signature_verify import SIGNS_MODULES, SigningKey, SigningKeysError, verify
from services.themes.signing import SIGNATURE_ALGORITHM, SIGNATURE_TEXT_MAX

logger = logging.getLogger(__name__)

ENVELOPE_KEYS = frozenset({"form", "algorithm", "keyId", "signature"})
KEY_ID_MAX = 64

UNSIGNED_RESERVED = (
    "The {namespace} namespace takes only modules Automatos has signed, and {module} has no signature."
)
NOT_AN_ENVELOPE = (
    'The signature must be exactly {"form": "automatos-module-signature/v1", "algorithm": "ed25519", '
    '"keyId": ..., "signature": ...}.'
)
WRONG_FORM = 'The signature\'s "form" must be "automatos-module-signature/v1".'
WRONG_ALGORITHM = 'The signature\'s "algorithm" must be "ed25519".'
NOT_TEXT = 'The signature\'s "{field}" must be text of 1 to {max_chars} characters.'
NOT_VERIFIED = "No active Automatos signing key verifies the signature of {module} {version}, so it is refused."
OTHER_KEY = "The signature of {module} was made by another key than the one its \"keyId\" names, so it is refused."
KEYS_UNREADABLE = "This install's signing keys can't be read, so the signature of {module} can't be checked."


class SignatureVerdict(NamedTuple):
    """Whether a module is reviewed (a signature verified) and the id of the key that verified it."""

    reviewed: bool
    key_id: Optional[str]


NOT_REVIEWED = SignatureVerdict(reviewed=False, key_id=None)


def _text(envelope: Mapping[str, Any], field: str, max_chars: int) -> str:
    """The envelope's ``field``, once it is text of 1 to ``max_chars`` characters."""
    value = envelope[field]
    if not isinstance(value, str) or not value or len(value) > max_chars:
        raise ManifestRefused("signature", NOT_TEXT.format(field=field, max_chars=max_chars))
    return value


def _envelope_parts(envelope: Any) -> Tuple[str, str]:
    """The ``keyId`` and the ``signature`` of an envelope of exactly the four keys, this form and this algorithm."""
    if not isinstance(envelope, Mapping) or set(envelope) != ENVELOPE_KEYS:
        raise ManifestRefused("signature", NOT_AN_ENVELOPE)
    if envelope["form"] != SIGNATURE_FORM:
        raise ManifestRefused("signature", WRONG_FORM)
    if envelope["algorithm"] != SIGNATURE_ALGORITHM:
        raise ManifestRefused("signature", WRONG_ALGORITHM)
    return _text(envelope, "keyId", KEY_ID_MAX), _text(envelope, "signature", SIGNATURE_TEXT_MAX)


def _unsigned(manifest: Manifest) -> SignatureVerdict:
    """No signature: refused in a reserved namespace, else not reviewed."""
    if manifest.namespace in RESERVED_NAMESPACES:
        raise ManifestRefused("signature", UNSIGNED_RESERVED.format(
            namespace=shown(manifest.namespace), module=shown(manifest.id)))
    return NOT_REVIEWED


def check_signature(
    db: Session, manifest: Manifest, envelope: Optional[Mapping[str, Any]],
    keys: Optional[Sequence[SigningKey]] = None,
) -> SignatureVerdict:
    """The verdict on ``manifest``'s signature (module docstring); ``ManifestRefused`` ('signature') otherwise.

    ``keys`` defaults to the install's keys file (``signature_verify.KEYS_PATH``); only those that sign modules
    count. ``db`` gives the keys the revocation feed revoked.
    """
    if envelope is None:
        return _unsigned(manifest)
    key_id, signature = _envelope_parts(envelope)
    try:
        verdict = verify(signed_payload(manifest), signature, keys, kind=SIGNS_MODULES)
    except SigningKeysError as unreadable:
        logger.error("Module %s: the signing keys file doesn't load (%s); its signature is refused",
                     manifest.id, unreadable)
        raise ManifestRefused("signature", KEYS_UNREADABLE.format(module=shown(manifest.id))) from unreadable
    verdict = feed_checked(db, verdict)
    if not verdict.verified:
        logger.warning("Module %s %s: a signature no active key verifies (%s, %s)", manifest.id, manifest.version,
                       verdict.state, verdict.key_id)
        raise ManifestRefused("signature", NOT_VERIFIED.format(module=shown(manifest.id),
                                                               version=shown(manifest.version)))
    if verdict.key_id != key_id:
        raise ManifestRefused("signature", OTHER_KEY.format(module=shown(manifest.id)))
    return SignatureVerdict(reviewed=True, key_id=verdict.key_id)


__all__ = ["NOT_REVIEWED", "SIGNATURE_FORM", "SignatureVerdict", "check_signature", "signed_payload"]
