"""PRD-290 §11 — two requirements on module signing.

(a) The bytes a module's signature signs live in a standalone file, ``services/module_host/signed_bytes.py``:

* ``signed_bytes(m)`` is ``signature_verify.canonical_bytes(signed_payload(m))``;
* ``signature.py`` re-exports that file's ``SIGNATURE_FORM`` and ``signed_payload``, and ``signing.canonical_text`` is
  ``digest.canonical_text``: one definition of each;
* the file, and every core file it reaches, imports only the standard library and the core files a module author's
  tools run on their own (the list below);
* the shared vector (``tests/fixtures/themes/signing-vector.json``) still matches the one canonical-text rule.

(b) A signing key says what it signs (``signs`` in the keys file):

* a key with no ``signs`` (the theme key's shape) does not verify a module's signature;
* a modules-only key does not verify a theme's signature;
* a key that signs both verifies both;
* a check that names no known kind is refused.

The only keys used are the RFC 8032 seeds of the shared vector, held in memory; nothing is written but the keys
files of ``tmp_path``.
"""
from __future__ import annotations

import ast
import base64
import json
import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

_ORCH = Path(__file__).resolve().parents[1]
if str(_ORCH) not in sys.path:
    sys.path.insert(0, str(_ORCH))

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey  # noqa: E402

from core.models.themes import ThemePackage  # noqa: E402
from services.module_host import signature, signed_bytes  # noqa: E402
from services.module_host.manifest import parse_manifest  # noqa: E402
from services.themes import digest, signing  # noqa: E402
from services.themes import signature_verify as sv  # noqa: E402
from tests.test_prd288_w1_manifest import module_manifest  # noqa: E402

VECTOR = json.loads((_ORCH / "tests" / "fixtures" / "themes" / "signing-vector.json").read_text(encoding="utf-8"))
RFC = VECTOR["ed25519"]["cases"]
SIGNER = RFC[0]
PAYLOAD_CASE = next(case for case in VECTOR["canonical"]["cases"] if case["name"] == "signing payload")
ADDED = "2026-12-03"
THEMES, MODULES = sv.SIGNS_THEMES, sv.SIGNS_MODULES

# The core files a module author's tools run on their own, standard library only. Source: automatos-enterprise
# ``module-kit/README.md``, "The core files it runs" (``CORE_FILES`` in ``module-kit/src/automatos_module_kit/
# core_runner.py``), with ``signed_bytes.py`` added beside ``manifest.py``.
STANDALONE_FILES = (
    "core/auth/scopes.py",
    "services/themes/contract.py",
    "services/themes/digest.py",
    "services/marketplace_bundles/errors.py",
    "services/marketplace_bundles/schema.py",
    "services/marketplace_bundles/refs.py",
    "services/marketplace_bundles/canonical.py",
    "services/marketplace_bundles/validate.py",
    "services/module_host/errors.py",
    "services/module_host/ids.py",
    "services/described_pages/labels.py",
    "services/module_host/manifest_pages.py",
    "services/module_host/manifest.py",
    "services/module_host/signed_bytes.py",
)
STANDALONE_MODULES = {path[: -len(".py")].replace("/", "."): path for path in STANDALONE_FILES}
NEW_FILE = "services/module_host/signed_bytes.py"


def _manifest():
    return parse_manifest(module_manifest("acme.example"))


# --- (a) the signed bytes, in one standalone file -------------------------------------------


def test_signed_bytes_are_the_canonical_bytes_of_the_signed_payload():
    manifest = _manifest()
    expected = sv.canonical_bytes(signed_bytes.signed_payload(manifest))
    assert signed_bytes.signed_bytes(manifest) == expected
    assert expected == digest.canonical_text(signed_bytes.signed_payload(manifest)).encode("ascii")


def test_each_rule_has_one_definition():
    assert signature.SIGNATURE_FORM is signed_bytes.SIGNATURE_FORM == "automatos-module-signature/v1"
    assert signature.signed_payload is signed_bytes.signed_payload
    assert signing.canonical_text is digest.canonical_text


def _imports(path: str):
    """Every module ``path`` imports, by its full dotted name."""
    tree = ast.parse((_ORCH / path).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.module


def _outside(path: str):
    """The imports of ``path`` that are neither the standard library nor a standalone core file."""
    return [name for name in _imports(path)
            if name.split(".")[0] not in sys.stdlib_module_names and name not in STANDALONE_MODULES]


def test_the_new_file_and_every_core_file_it_reaches_need_only_the_standard_library():
    seen, todo = set(), [NEW_FILE]
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        assert _outside(path) == [], path
        todo.extend(STANDALONE_MODULES[name] for name in _imports(path) if name in STANDALONE_MODULES)
    assert {NEW_FILE, "services/module_host/manifest.py", "services/themes/digest.py"} <= seen


@pytest.mark.parametrize("case", VECTOR["canonical"]["cases"], ids=lambda case: case["name"])
def test_the_shared_vector_still_matches_the_one_canonical_text_rule(case):
    assert digest.canonical_text(case["value"]) == case["text"]


def test_the_vectors_signing_payload_gives_its_bytes():
    value = PAYLOAD_CASE["value"]
    payload = sv.payload_for(value["id"], value["version"], value["files"])
    assert sv.canonical_bytes(payload) == PAYLOAD_CASE["text"].encode("ascii")


# --- (b) a signing key says what it signs ----------------------------------------------------


def _seed():
    return Ed25519PrivateKey.from_private_bytes(bytes.fromhex(SIGNER["seed"]))


def _keys(**changes):
    entry = {"keyId": SIGNER["keyId"], "spki": SIGNER["spki"], "status": "active", "added": ADDED, **changes}
    return sv.parse_keys(json.dumps({"schema": 1, "keys": [entry]}))


def _signed(payload):
    return base64.b64encode(_seed().sign(sv.canonical_bytes(payload))).decode("ascii")


def _theme_payload():
    value = PAYLOAD_CASE["value"]
    return sv.payload_for(value["id"], value["version"], value["files"])


def _theme_package(payload):
    files = {path: {"type": "text/plain", "size": 1, "sha256": sha} for path, sha in payload["files"].items()}
    return ThemePackage(theme_id=payload["id"], version=payload["version"], digest=payload["digest"],
                        signature=_signed(payload), file_manifest=files)


def _module_verdict(keys):
    payload = signed_bytes.signed_payload(_manifest())
    return sv.verify(payload, _signed(payload), keys, kind=MODULES)


def _theme_verdict(keys):
    payload = _theme_payload()
    return sv.verify(payload, _signed(payload), keys, kind=THEMES)


def test_a_key_without_signs_signs_themes_only():
    keys = _keys()
    assert keys[0].signs == (THEMES,)
    assert _theme_verdict(keys) == sv.Verdict("verified", SIGNER["keyId"])
    assert sv.package_verdict(_theme_package(_theme_payload()), keys).verified
    assert _module_verdict(keys) == sv.Verdict("invalid")  # as if no key verified it


def test_a_modules_only_key_does_not_verify_a_theme():
    keys = _keys(signs=[MODULES])
    assert _module_verdict(keys) == sv.Verdict("verified", SIGNER["keyId"])
    assert _theme_verdict(keys) == sv.Verdict("invalid")
    assert sv.package_verdict(_theme_package(_theme_payload()), keys) == sv.Verdict("invalid")


def test_a_key_that_signs_both_verifies_both():
    keys = _keys(signs=[THEMES, MODULES])
    assert _theme_verdict(keys) == _module_verdict(keys) == sv.Verdict("verified", SIGNER["keyId"])


def test_a_retired_key_keeps_its_name_only_for_the_kind_it_signs():
    keys = _keys(status="retired", signs=[MODULES])
    assert _module_verdict(keys) == sv.Verdict("invalid", SIGNER["keyId"])
    assert _theme_verdict(keys) == sv.Verdict("invalid")


@pytest.mark.parametrize("kind", ["", "theme", "Modules", None])
def test_a_check_that_names_no_known_kind_is_refused(kind):
    with pytest.raises(ValueError, match="themes or modules"):
        sv.verify(_theme_payload(), _signed(_theme_payload()), _keys(), kind=kind)


def test_verify_requires_the_kind_by_keyword():
    with pytest.raises(TypeError):
        sv.verify(_theme_payload(), _signed(_theme_payload()), _keys())  # the missing kind is the point
