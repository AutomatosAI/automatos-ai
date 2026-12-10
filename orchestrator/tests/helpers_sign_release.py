"""Helpers for the "Sign a release's modules" tests: a request, a proof made with a key of the test's own, a keys
file, and a fake registry. Nothing here touches the network; every key is generated at run time.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

_ORCH = Path(__file__).resolve().parents[1]
if str(_ORCH) not in sys.path:
    sys.path.insert(0, str(_ORCH))

from scripts import release_proof  # noqa: E402
from scripts.release_registry import PACKAGE_LAYER_TYPE, RegistryError  # noqa: E402
from services.module_host.manifest import parse_manifest  # noqa: E402
from services.module_host.signed_bytes import SIGNATURE_ALGORITHM, SIGNATURE_FORM, signed_bytes  # noqa: E402
from services.themes import signature_verify  # noqa: E402
from tests.test_prd288_w1_manifest import module_manifest  # noqa: E402

ALLOWED_REPOSITORY = "example-org/example-modules"
ALLOWED_WORKFLOW = ".github/workflows/module-release.yml"
TAG, VERSION = "module-v0.1.0", "0.1.0"
COMMIT = "c" * 40
RUN = "4242"
REQUEST_ID = "0123456789abcdef" * 2
FIRST, SECOND = "automatos.example", "automatos.other"
REGISTRY_HOST, PACKAGE_PREFIX = "registry.example.test", "example/module-packages"
KEY_ID = "test-key"


def manifest_text(module_id: str = FIRST, version: str = VERSION, **changes: Any) -> str:
    """A manifest every check passes (``module_manifest``) at ``version``, with top-level ``changes``."""
    return json.dumps({**module_manifest(module_id), "version": version, **changes})


def request_document(manifests: Sequence[str] = (), **release_changes: str) -> Dict[str, Any]:
    """A request for ``manifests`` (two good ones when none are given) from the allowed release."""
    texts = list(manifests) or [manifest_text(FIRST), manifest_text(SECOND)]
    release = {"repository": ALLOWED_REPOSITORY, "tag": TAG, "commit": COMMIT, "run": RUN, **release_changes}
    return {"form": "automatos-module-signing-request/v1", "id": REQUEST_ID, "release": release,
            "modules": [{"manifest": text} for text in texts]}


def request_bytes(document: Optional[Mapping[str, Any]] = None) -> bytes:
    return json.dumps(document if document is not None else request_document()).encode("utf-8")


class Issuer:
    """An RS256 key of the test's own standing in for GitHub's OIDC key set."""

    def __init__(self) -> None:
        self.private = rsa.generate_private_key(public_exponent=65537, key_size=2048)

    def key_for(self, key_id: str) -> Any:
        if key_id != KEY_ID:
            raise release_proof.ProofRefused(release_proof.NO_KEY)
        return self.private.public_key()

    def token(self, claims: Mapping[str, Any], algorithm: str = "RS256", key: Any = None,
              headers: Optional[Mapping[str, Any]] = None) -> str:
        return jwt.encode(dict(claims), key if key is not None else self.private, algorithm=algorithm,
                          headers=dict(headers) if headers is not None else {"kid": KEY_ID})


def claims_for(request: bytes, **changes: Any) -> Dict[str, Any]:
    """The claims GitHub gives the allowed release's job at the tag, its audience bound to ``request``."""
    now = int(time.time())
    claims = {
        "iss": release_proof.ISSUER, "aud": release_proof.audience_for(request), "iat": now, "nbf": now - 60,
        "exp": now + 300, "sub": f"repo:{ALLOWED_REPOSITORY}:ref:refs/tags/{TAG}",
        "repository": ALLOWED_REPOSITORY, "ref": f"refs/tags/{TAG}", "ref_type": "tag", "sha": COMMIT,
        "event_name": "push", "run_id": RUN,
        "workflow_ref": f"{ALLOWED_REPOSITORY}/{ALLOWED_WORKFLOW}@refs/tags/{TAG}",
    }
    return {key: value for key, value in {**claims, **changes}.items() if value is not None}


def pem(private: Ed25519PrivateKey) -> str:
    return private.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()).decode("ascii")


def keys_file(tmp_path: Path, private: Ed25519PrivateKey, signs: Sequence[str] = ("modules",)) -> Path:
    """A keys file of the test's own holding ``private``'s public half, active, signing ``signs``."""
    spki = private.public_key().public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo)
    entry = {"keyId": signature_verify.key_id_of(spki), "spki": base64.b64encode(spki).decode("ascii"),
             "status": "active", "added": "2026-12-10", "signs": list(signs)}
    path = tmp_path / "signing-keys.json"
    path.write_text(json.dumps({"schema": 1, "keys": [entry]}), encoding="utf-8")
    return path


def signed_package(private: Ed25519PrivateKey, text: str) -> Dict[str, Any]:
    """A package for the manifest ``text`` with a signature ``private`` made for it."""
    document = json.loads(text)
    manifest = parse_manifest(document)
    spki = private.public_key().public_bytes(Encoding.DER, PublicFormat.SubjectPublicKeyInfo)
    envelope = {"form": SIGNATURE_FORM, "algorithm": SIGNATURE_ALGORITHM,
                "keyId": signature_verify.key_id_of(spki),
                "signature": base64.b64encode(private.sign(signed_bytes(manifest))).decode("ascii")}
    return {"manifest": document, "files": {}, "signature": envelope}


class FakeRegistry:
    """A registry that answers from memory: ``{tag: package}`` for one module, every answer as GHCR shapes it."""

    def __init__(self, packages: Mapping[str, Any], tags: Optional[Sequence[Any]] = None,
                 overrides: Optional[Mapping[str, bytes]] = None) -> None:
        self.blobs = {tag: json.dumps(package).encode("utf-8") for tag, package in packages.items()}
        self.tags = list(tags) if tags is not None else list(packages)
        self.overrides = dict(overrides or {})
        self.calls: list = []

    def _digest(self, tag: str) -> str:
        return "sha256:" + hashlib.sha256(self.blobs[tag]).hexdigest()

    def _answer(self, path: str) -> bytes:
        if path.startswith("/token?"):
            return json.dumps({"token": "anonymous-pull"}).encode()
        if path.endswith("/tags/list"):
            return json.dumps({"name": "x", "tags": self.tags}).encode()
        if "/manifests/" in path:
            tag = path.rsplit("/", 1)[1]
            layer = {"mediaType": PACKAGE_LAYER_TYPE, "digest": self._digest(tag), "size": len(self.blobs[tag])}
            return json.dumps({"schemaVersion": 2, "layers": [layer]}).encode()
        digest = path.rsplit("/", 1)[1]
        return next(blob for tag, blob in self.blobs.items() if self._digest(tag) == digest)

    def fetch(self, url: str, headers: Mapping[str, str], max_bytes: int) -> bytes:
        prefix = f"https://{REGISTRY_HOST}"
        assert url.startswith(prefix), url
        path = url[len(prefix):]
        self.calls.append((path, dict(headers)))
        body = next((answer for marker, answer in self.overrides.items() if marker in path), None)
        body = self._answer(path) if body is None else body
        if len(body) > max_bytes:
            raise RegistryError("an answer over its size cap")
        return body


def unreachable(url: str, headers: Mapping[str, str], max_bytes: int) -> bytes:
    raise RegistryError("URLError")
