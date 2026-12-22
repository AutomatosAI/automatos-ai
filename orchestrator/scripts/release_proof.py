"""The proof a module release sends with its request: a GitHub Actions OIDC token, checked before anything is read.

The release's own job asks GitHub for an OIDC token with the audience ``audience_for(request)``:
``automatos-module-signing:`` and the sha256 hex of the request text's UTF-8 bytes, exactly as sent. So the token
proves which workflow run asked, and that it asked for exactly that request text.

``verify_proof`` takes the token only when all of these hold, and refuses with one plain sentence otherwise:

* its header names ``RS256``, and no other algorithm (``none`` included), and a key id;
* that key (``key_for``, GitHub's key set at ``JWKS_URL`` in the workflow, a key of the test's own in tests) is an
  RSA public key and verifies the signature;
* it is issued by ``ISSUER``, has not expired (``LEEWAY_SECONDS`` of clock skew allowed), and its audience is
  exactly the bound value.

``check_claims`` then holds its claims to the release the request names: ``repository`` is the one allowed
repository; ``ref`` is ``refs/tags/<tag>`` and ``ref_type`` is ``tag``; ``sha`` is the release's commit;
``event_name`` is ``push``; ``run_id`` is the release's run; ``workflow_ref`` is
``<repository>/<the allowed workflow path>@refs/tags/<tag>``; the request's repository is the claim's; ``aud`` is the
bound value. The allowed repository and workflow path are the workflow file's ``env`` values, handed in as arguments.

What the proof shows: the request came from that repository's workflow at that tag and commit, in that run. It does
not show the commit is on that repository's main branch, nor what the release's checks did.

The workflow runs ``python -m scripts.release_proof`` as the first step of its prepare job, with nothing installed
but PyJWT and cryptography (a GitHub token lives minutes), and writes the verified claims to a file the next step
reads. Standard library, PyJWT and cryptography only (a test holds the imports).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Protocol, Sequence

import jwt
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPublicKey

ISSUER = "https://token.actions.githubusercontent.com"
JWKS_URL = f"{ISSUER}/.well-known/jwks"
ALGORITHM = "RS256"
AUDIENCE_PREFIX = "automatos-module-signing:"
REQUIRED_CLAIMS = ("exp", "iat", "iss", "aud")
LEEWAY_SECONDS = 30
KEYS_TIMEOUT_SECONDS = 10
PROOF_MAX_BYTES = 16 * 1024
TEXT_ENCODING = "utf-8"
EXIT_OK, EXIT_REFUSED = 0, 1
TAG_REF_TYPE = "tag"
PUSH_EVENT = "push"

PROOF_UNREADABLE = "The proof isn't a token of at most 16 KiB of text, so nothing was signed."
NOT_A_TOKEN = "The proof isn't a JSON Web Token, so nothing was signed."
NOT_RS256 = f"The proof must be signed with {ALGORITHM} and name its key, so nothing was signed."
NO_KEY = "GitHub's OIDC key set holds no RSA key the proof names, so nothing was signed."
KEYS_UNREACHABLE = "GitHub's OIDC key set can't be read, so the proof can't be checked and nothing was signed."
NOT_VERIFIED = "The proof's signature does not verify with GitHub's OIDC key, so nothing was signed."
EXPIRED = "The proof has expired: the release must ask again with a new one. Nothing was signed."
NOT_YET = "The proof is not valid yet, so nothing was signed."
WRONG_ISSUER = f"The proof was not issued by {ISSUER}, so nothing was signed."
WRONG_AUDIENCE = "The proof's audience is not bound to this exact request text, so nothing was signed."
MISSING_CLAIM = "The proof lacks a claim it must have (exp, iat, iss, aud), so nothing was signed."
CLAIM_DIFFERS = "The proof's {claim} claim is not {what}, so nothing was signed."
NOT_ALLOWED = "The request's release repository is not the repository its proof names, so nothing was signed."
NO_ALLOWED = "The workflow names no allowed release repository or workflow, so nothing was signed."

KeyFor = Callable[[str], Any]


class ProofRefused(ValueError):
    """Why the proof was refused: one plain sentence."""


class ReleaseLike(Protocol):
    """What ``check_claims`` reads of the release a request names (``release_request.Release``)."""

    repository: str
    tag: str
    commit: str
    run: str

    @property
    def ref(self) -> str: ...


def audience_for(request: bytes) -> str:
    """The audience a proof for ``request`` (its bytes, exactly as sent) carries."""
    return AUDIENCE_PREFIX + hashlib.sha256(request).hexdigest()


def _header_key_id(token: str) -> str:
    """The key id of a token whose header names ``RS256``; ``ProofRefused`` otherwise."""
    try:
        header = jwt.get_unverified_header(token)
    except jwt.PyJWTError:
        raise ProofRefused(NOT_A_TOKEN) from None
    key_id = header.get("kid")
    if header.get("alg") != ALGORITHM or not isinstance(key_id, str) or not key_id:
        raise ProofRefused(NOT_RS256)
    return key_id


_DECODE_REFUSALS = (
    (jwt.ExpiredSignatureError, EXPIRED),
    (jwt.ImmatureSignatureError, NOT_YET),
    (jwt.InvalidAudienceError, WRONG_AUDIENCE),
    (jwt.InvalidIssuerError, WRONG_ISSUER),
    (jwt.MissingRequiredClaimError, MISSING_CLAIM),
    (jwt.InvalidAlgorithmError, NOT_RS256),
)


def _refusal_for(error: jwt.PyJWTError) -> str:
    return next((sentence for kind, sentence in _DECODE_REFUSALS if isinstance(error, kind)), NOT_VERIFIED)


def verify_proof(token: str, audience: str, key_for: KeyFor) -> Dict[str, Any]:
    """The token's claims, once it passes every check in the module docstring; ``ProofRefused`` otherwise.

    ``key_for(kid)`` gives the public key a key id names, or raises ``ProofRefused``.
    """
    key = key_for(_header_key_id(token))
    if not isinstance(key, RSAPublicKey):
        raise ProofRefused(NO_KEY)
    try:
        claims = jwt.decode(token, key=key, algorithms=[ALGORITHM], audience=audience, issuer=ISSUER,
                            leeway=LEEWAY_SECONDS, options={"require": list(REQUIRED_CLAIMS)})
    except jwt.PyJWTError as error:
        raise ProofRefused(_refusal_for(error)) from None
    if claims.get("aud") != audience:  # one audience, exactly this one: not a list that holds it
        raise ProofRefused(WRONG_AUDIENCE)
    return claims


def expected_claims(release: ReleaseLike, audience: str, allowed_repository: str,
                    allowed_workflow: str) -> Dict[str, str]:
    """Each claim a proof for ``release`` must carry, and its value."""
    return {
        "repository": allowed_repository,
        "ref": release.ref,
        "ref_type": TAG_REF_TYPE,
        "sha": release.commit,
        "event_name": PUSH_EVENT,
        "run_id": release.run,
        "workflow_ref": f"{allowed_repository}/{allowed_workflow}@{release.ref}",
        "aud": audience,
    }


def check_claims(claims: Mapping[str, Any], release: ReleaseLike, audience: str, allowed_repository: str,
                 allowed_workflow: str) -> None:
    """Refuse (``ProofRefused``) unless the verified ``claims`` say the asker is the release it claims to be."""
    if not allowed_repository or not allowed_workflow:
        raise ProofRefused(NO_ALLOWED)
    for claim, value in expected_claims(release, audience, allowed_repository, allowed_workflow).items():
        if claims.get(claim) != value:
            raise ProofRefused(CLAIM_DIFFERS.format(claim=claim, what=value))
    if release.repository != claims.get("repository"):
        raise ProofRefused(NOT_ALLOWED)


def github_keys(jwks_url: str = JWKS_URL) -> KeyFor:
    """``key_for`` over GitHub's OIDC key set (fetched with a timeout, never cached across runs)."""
    client = jwt.PyJWKClient(jwks_url, cache_keys=False, timeout=KEYS_TIMEOUT_SECONDS)

    def key_for(key_id: str) -> Any:
        try:
            return client.get_signing_key(key_id).key
        except jwt.PyJWKClientConnectionError:
            raise ProofRefused(KEYS_UNREACHABLE) from None
        except jwt.PyJWKClientError:
            raise ProofRefused(NO_KEY) from None

    return key_for


def read_proof(path: str) -> str:
    """The proof file's text: ASCII, at most ``PROOF_MAX_BYTES``, surrounding whitespace dropped."""
    try:
        raw = Path(path).read_bytes()
        text = raw.decode("ascii").strip()
    except (OSError, UnicodeError):
        raise ProofRefused(PROOF_UNREADABLE) from None
    if not text or len(raw) > PROOF_MAX_BYTES:
        raise ProofRefused(PROOF_UNREADABLE)
    return text


def main(argv: Optional[Sequence[str]] = None, key_for: Optional[KeyFor] = None) -> int:
    """Verify the proof for the request file and write its claims to ``--claims-out``: exit 0, or 1 with one
    sentence on stderr and nothing written."""
    parser = argparse.ArgumentParser(prog="python -m scripts.release_proof", description=__doc__.splitlines()[0])
    parser.add_argument("--request", required=True, help="the request file, exactly as received")
    parser.add_argument("--proof", required=True, help="the proof file (the OIDC token)")
    parser.add_argument("--claims-out", required=True, help="the file to write the verified claims to")
    args = parser.parse_args(argv)
    try:
        request = Path(args.request).read_bytes()
        claims = verify_proof(read_proof(args.proof), audience_for(request), key_for or github_keys())
    except ProofRefused as refused:
        sys.stderr.write(f"{refused}\n")
        return EXIT_REFUSED
    Path(args.claims_out).write_text(json.dumps(claims, sort_keys=True) + "\n", encoding=TEXT_ENCODING)
    sys.stdout.write(f"The proof verifies: run {claims.get('run_id')} of {claims.get('repository')}\n")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
