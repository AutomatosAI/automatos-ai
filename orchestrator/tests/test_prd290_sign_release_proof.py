"""Signing a release's modules: the proof (``scripts/release_proof.py``), a GitHub Actions OIDC token.

Every token is signed with an RSA key made in the test, handed in through ``key_for``: nothing touches the
network. Pinned:

* the audience is ``automatos-module-signing:`` and the sha256 hex of the request's bytes, exactly as sent;
* a token is taken only when its header names RS256 and a key, that key verifies it, it is issued by GitHub
  Actions, has not expired, and its audience is exactly the bound value (not a list that holds it): a request
  altered after the token was made, another audience, an expired token, another issuer, ``none``, HS256, RS512,
  ES256, another key, no key id, an unknown key id, a missing claim and text that is no token are each refused;
* the claims must name the allowed repository, ``refs/tags/<tag>``, a tag ref, the release's commit, a push, the
  release's run and the allowed workflow at the tag; the request's repository must be the claim's; each wrong claim
  is refused;
* the command writes the verified claims, and nothing when it refuses;
* the file imports the standard library, PyJWT and cryptography only (it runs before the locks are installed).
"""
from __future__ import annotations

import ast
import hashlib
import json
import secrets
import sys
import time

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec, rsa

from tests import helpers_sign_release as h  # first: it sets the environment and the path
from scripts import release_proof  # noqa: E402
from scripts.release_proof import ProofRefused, audience_for, check_claims, verify_proof  # noqa: E402
from scripts.release_request import parse_request  # noqa: E402
from tests.test_prd290_sign_a_module_workflow import _imported_roots  # noqa: E402

REQUEST = h.request_bytes()
AUDIENCE = audience_for(REQUEST)
ISSUER = h.Issuer()


def _verify(token: str, audience: str = AUDIENCE):
    return verify_proof(token, audience, ISSUER.key_for)


def test_the_audience_is_bound_to_the_request_bytes_exactly_as_sent():
    assert AUDIENCE == "automatos-module-signing:" + hashlib.sha256(REQUEST).hexdigest()
    assert audience_for(REQUEST + b"\n") != AUDIENCE


def test_a_good_proof_gives_its_claims():
    claims = _verify(ISSUER.token(h.claims_for(REQUEST)))
    assert claims["run_id"] == h.RUN and claims["aud"] == AUDIENCE


def _refused(token: str, audience: str = AUDIENCE) -> str:
    with pytest.raises(ProofRefused) as refused:
        _verify(token, audience)
    return str(refused.value)


def test_a_request_altered_after_the_proof_was_made_is_refused():
    token = ISSUER.token(h.claims_for(REQUEST))
    altered = h.request_bytes(h.request_document(run="4243"))
    assert _refused(token, audience_for(altered)) == release_proof.WRONG_AUDIENCE


@pytest.mark.parametrize("aud", ["automatos-module-signing:" + "0" * 64, "sts.amazonaws.com"],
                         ids=["another request", "another audience"])
def test_another_audience_is_refused(aud):
    assert _refused(ISSUER.token(h.claims_for(REQUEST, aud=aud))) == release_proof.WRONG_AUDIENCE


def test_an_audience_list_that_holds_the_bound_value_is_refused():
    token = ISSUER.token(h.claims_for(REQUEST, aud=[AUDIENCE, "other"]))
    assert _refused(token) == release_proof.WRONG_AUDIENCE


def test_an_expired_proof_is_refused():
    now = int(time.time())
    token = ISSUER.token(h.claims_for(REQUEST, iat=now - 900, nbf=now - 900, exp=now - 120))
    assert _refused(token) == release_proof.EXPIRED


def test_a_proof_from_another_issuer_is_refused():
    token = ISSUER.token(h.claims_for(REQUEST, iss="https://issuer.example.test"))
    assert _refused(token) == release_proof.WRONG_ISSUER


@pytest.mark.parametrize("claim", ["exp", "iat", "iss", "aud"])
def test_a_proof_without_a_required_claim_is_refused(claim):
    assert _refused(ISSUER.token(h.claims_for(REQUEST, **{claim: None}))) == release_proof.MISSING_CLAIM


ALGORITHMS = {
    "none": lambda claims: jwt.encode(claims, None, algorithm="none", headers={"kid": h.KEY_ID}),
    "HS256": lambda claims: ISSUER.token(claims, algorithm="HS256", key=secrets.token_hex(32)),
    "RS512": lambda claims: ISSUER.token(claims, algorithm="RS512"),
    "ES256": lambda claims: ISSUER.token(claims, algorithm="ES256", key=ec.generate_private_key(ec.SECP256R1())),
}


@pytest.mark.parametrize("algorithm", sorted(ALGORITHMS))
def test_an_algorithm_other_than_rs256_is_refused(algorithm):
    assert _refused(ALGORITHMS[algorithm](h.claims_for(REQUEST))) == release_proof.NOT_RS256


def test_a_proof_signed_by_another_key_is_refused():
    other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    assert _refused(ISSUER.token(h.claims_for(REQUEST), key=other)) == release_proof.NOT_VERIFIED


@pytest.mark.parametrize("headers, refusal", [({}, release_proof.NOT_RS256), ({"kid": "x"}, release_proof.NO_KEY)],
                         ids=["no key id", "an unknown key id"])
def test_a_proof_naming_no_key_or_another_key_is_refused(headers, refusal):
    assert _refused(ISSUER.token(h.claims_for(REQUEST), headers=headers)) == refusal


def test_a_key_that_is_not_rsa_is_refused():
    token = ISSUER.token(h.claims_for(REQUEST))
    with pytest.raises(ProofRefused) as refused:
        verify_proof(token, AUDIENCE, lambda key_id: ec.generate_private_key(ec.SECP256R1()).public_key())
    assert str(refused.value) == release_proof.NO_KEY


@pytest.mark.parametrize("token", ["", "not a token", "a.b.c"])
def test_text_that_is_no_token_is_refused(token):
    assert _refused(token) in (release_proof.NOT_A_TOKEN, release_proof.NOT_RS256)


# --- the claims --------------------------------------------------------------------------------------------------


def _check(claims, request: bytes = REQUEST, repository: str = h.ALLOWED_REPOSITORY,
           workflow: str = h.ALLOWED_WORKFLOW) -> None:
    check_claims(claims, parse_request(request).release, audience_for(request), repository, workflow)


def test_the_claims_of_the_allowed_release_pass():
    _check(h.claims_for(REQUEST))


WRONG_CLAIMS = {
    "repository": "example-org/another",
    "ref": f"refs/heads/{h.TAG}",
    "ref_type": "branch",
    "sha": "d" * 40,
    "event_name": "workflow_dispatch",
    "run_id": "4243",
    "workflow_ref": f"{h.ALLOWED_REPOSITORY}/.github/workflows/other.yml@refs/tags/{h.TAG}",
    "aud": "automatos-module-signing:" + "0" * 64,
}


@pytest.mark.parametrize("claim", sorted(WRONG_CLAIMS))
def test_each_wrong_claim_is_refused(claim):
    with pytest.raises(ProofRefused) as refused:
        _check(h.claims_for(REQUEST, **{claim: WRONG_CLAIMS[claim]}))
    assert f"The proof's {claim} claim" in str(refused.value)


@pytest.mark.parametrize("claim", sorted(WRONG_CLAIMS))
def test_each_missing_claim_is_refused(claim):
    claims = {key: value for key, value in h.claims_for(REQUEST).items() if key != claim}
    with pytest.raises(ProofRefused):
        _check(claims)


def test_the_allowed_workflow_at_a_branch_is_refused():
    claims = h.claims_for(REQUEST, workflow_ref=f"{h.ALLOWED_REPOSITORY}/{h.ALLOWED_WORKFLOW}@refs/heads/main")
    with pytest.raises(ProofRefused):
        _check(claims)


def test_a_request_naming_another_repository_than_the_allowed_one_is_refused():
    other = h.request_bytes(h.request_document(repository="example-org/another"))
    with pytest.raises(ProofRefused):
        _check(h.claims_for(other), request=other)


def test_a_claim_from_the_request_but_not_the_allowed_repository_is_refused():
    other_repository = "example-org/another"
    other = h.request_bytes(h.request_document(repository=other_repository))
    claims = h.claims_for(other, repository=other_repository,
                          workflow_ref=f"{other_repository}/{h.ALLOWED_WORKFLOW}@refs/tags/{h.TAG}")
    with pytest.raises(ProofRefused):
        _check(claims, request=other)


@pytest.mark.parametrize("repository, workflow", [("", h.ALLOWED_WORKFLOW), (h.ALLOWED_REPOSITORY, "")])
def test_no_allowed_repository_or_workflow_refuses_everything(repository, workflow):
    with pytest.raises(ProofRefused) as refused:
        _check(h.claims_for(REQUEST), repository=repository, workflow=workflow)
    assert str(refused.value) == release_proof.NO_ALLOWED


# --- the command and its imports ---------------------------------------------------------------------------------


def _run(tmp_path, token: str):
    request, proof, claims = tmp_path / "request.json", tmp_path / "proof.txt", tmp_path / "claims.json"
    request.write_bytes(REQUEST)
    proof.write_text(token, encoding="ascii")
    code = release_proof.main(["--request", str(request), "--proof", str(proof), "--claims-out", str(claims)],
                              key_for=ISSUER.key_for)
    return code, claims


def test_the_command_writes_the_verified_claims(tmp_path):
    code, claims = _run(tmp_path, ISSUER.token(h.claims_for(REQUEST)))
    assert code == release_proof.EXIT_OK
    assert json.loads(claims.read_text(encoding="utf-8"))["workflow_ref"] == h.claims_for(REQUEST)["workflow_ref"]


def test_a_refused_command_writes_nothing(tmp_path, capsys):
    code, claims = _run(tmp_path, ISSUER.token(h.claims_for(REQUEST, iss="https://issuer.example.test")))
    assert code == release_proof.EXIT_REFUSED and not claims.exists()
    assert capsys.readouterr().err == release_proof.WRONG_ISSUER + "\n"


def test_the_proof_check_imports_the_standard_library_pyjwt_and_cryptography_only():
    path = h._ORCH / "scripts" / "release_proof.py"
    roots = set(_imported_roots(ast.parse(path.read_text(encoding="utf-8"))))
    assert roots - (set(sys.stdlib_module_names) | {"__future__", "jwt", "cryptography"}) == set()
