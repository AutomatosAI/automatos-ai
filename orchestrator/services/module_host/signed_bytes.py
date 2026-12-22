"""PRD-290 — the bytes a module's signature signs, in a file that needs nothing but the standard library.

A module's signature (``signature.py``) is an Ed25519 signature over ``signed_bytes(manifest)``:

* the payload is ``signed_payload(manifest)``, ``{form, id, version, digest}``. ``form`` is ``SIGNATURE_FORM``; the
  digest is the sha256 of the manifest's canonical bytes (``manifest.manifest_digest``), so it covers every file the
  manifest lists. The payload names its own form, so a theme's signature, over ``{id, version, digest, files}``,
  never verifies as a module's;
* the text is the payload's canonical text (``themes.digest.canonical_text``: JSON with sorted keys, no spaces,
  ASCII only), the one rule theme signatures use too;
* the bytes are that text encoded as ASCII, exactly what ``themes.signature_verify.canonical_bytes`` gives.

This file imports the standard library, ``manifest.py`` and the files it imports, and ``themes/digest.py``: no
database, no models, no cryptography. So a tool that runs core's manifest check on its own can run this file too, and
make, for a manifest, the exact bytes a signer signs.
"""
from __future__ import annotations

from typing import Any, Dict

from services.module_host.manifest import Manifest, manifest_digest
from services.themes.digest import CANONICAL_TEXT_ENCODING, SIGNATURE_ALGORITHM, SIGNATURE_TEXT_MAX, canonical_text

SIGNATURE_FORM = "automatos-module-signature/v1"
SIGNED_TEXT_ENCODING = CANONICAL_TEXT_ENCODING

# The envelope that travels beside a manifest: exactly these keys, this form and this algorithm, a ``keyId`` of 1 to
# ``KEY_ID_MAX`` characters and a ``signature`` of 1 to ``SIGNATURE_TEXT_MAX`` (``signature.py`` checks it).
ENVELOPE_KEYS = frozenset({"form", "algorithm", "keyId", "signature"})
KEY_ID_MAX = 64


def signed_payload(manifest: Manifest) -> Dict[str, Any]:
    """``{form, id, version, digest}``: what a module's signature covers."""
    return {"form": SIGNATURE_FORM, "id": manifest.id, "version": manifest.version, "digest": manifest_digest(manifest)}


def signed_bytes(manifest: Manifest) -> bytes:
    """The exact bytes a module's signature signs: the canonical text of ``signed_payload``, as ASCII."""
    return canonical_text(signed_payload(manifest)).encode(SIGNED_TEXT_ENCODING)


__all__ = ["ENVELOPE_KEYS", "KEY_ID_MAX", "SIGNATURE_ALGORITHM", "SIGNATURE_FORM", "SIGNATURE_TEXT_MAX",
           "SIGNED_TEXT_ENCODING", "signed_bytes", "signed_payload"]
