"""Whether the key that signed a stored module package still counts (PRD-288 §9.1, D13), asked on every read.

A package's signature is checked once, when it is added (``signature.check_signature``), and only the id
of the key that verified it is stored (``module_packages.signed_key_id``). That key can be retired or
revoked afterwards, in the keys file or by the hosted revocation feed. So every read asks again whether
the stored key is still an active key that signs modules and that nobody revoked, as themes do on load,
with their own check (``themes.signature_state.key_still_trusted``, with ``SIGNS_MODULES``):

* ``reviewed`` is true only while it is;
* a module in a reserved namespace (``ids.RESERVED_NAMESPACES``) whose key no longer counts is not
  present, with ``UNTRUSTED_SIGNER`` as the reason: it is hidden, and the gate refuses its key.

The cost per request: ``trusted_signers`` reads the keys file's bytes and hashes them once, and the
feed's revoked key ids once (one row read outside the hosted edition, none on it), and only when a
package it is handed is signed. Parsing the keys file and each key's answer are cached per key id and
key set, so they run again only when the keys file or the revoked ids change.
"""
from __future__ import annotations

from typing import Any, FrozenSet, Iterable

from sqlalchemy.orm import Session

from services.module_host.ids import RESERVED_NAMESPACES
from services.module_host.manifest import Manifest
from services.themes.signature_state import current_key_set, key_still_trusted
from services.themes.signature_verify import SIGNS_MODULES

UNTRUSTED_SIGNER = ("The key that signed this module is no longer trusted, so this install can't use it until a "
                    "trusted key signs it again.")


def trusted_signers(db: Session, packages: Iterable[Any]) -> FrozenSet[str]:
    """The stored signing key ids among ``packages`` that are still active, sign modules and are unrevoked: the
    keys file and the feed are read once, and not at all when no package is signed."""
    key_ids = frozenset(package.signed_key_id for package in packages if package.signed_key_id)
    if not key_ids:
        return frozenset()
    key_set = current_key_set(db)
    return frozenset(key_id for key_id in key_ids if key_still_trusted(key_set, key_id, kind=SIGNS_MODULES))


def is_reviewed(package: Any, trusted: FrozenSet[str]) -> bool:
    """A signing key verified the package when it was added, and that key still counts."""
    return package.signed_key_id is not None and package.signed_key_id in trusted


def needs_a_trusted_signer(manifest: Manifest) -> bool:
    """The module is in a reserved namespace: it is there only while a trusted key vouches for it."""
    return manifest.namespace in RESERVED_NAMESPACES


__all__ = ["UNTRUSTED_SIGNER", "is_reviewed", "needs_a_trusted_signer", "trusted_signers"]
