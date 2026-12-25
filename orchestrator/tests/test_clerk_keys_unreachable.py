"""When Clerk's signing keys cannot be fetched (core/auth/clerk.py ``verify_token``).

The token can be neither accepted nor refused then, so the caller gets a 503 with
``Retry-After``, never the 401 that says the token itself is bad. Tokens are real RS256
JWTs, and the keys are read by the real ``PyJWKClient`` over a stubbed connection. Covers:

* the keys cannot be fetched (no connection, a timeout, one that drops, Clerk's own 5xx, an answer
  that is not JSON): 503 from ``verify_token`` and from the request dependency;
* what stays a refusal: a key id Clerk does not list, a bad signature, an ``azp`` that is
  not allowed, and text that is not a token;
* the two clocks: a token's times are read with ``TOKEN_CLOCK_LEEWAY_SECONDS`` of leeway
  either way, and no more.
"""
from __future__ import annotations

import io
import json
import os
import time
import urllib.request
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError, URLError

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import HTTPException

# Dummy POSTGRES_* satisfies the config import chain without a live DB.
os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("POSTGRES_PORT", "59432")
os.environ.setdefault("POSTGRES_DB", "test")

JWKS_URL = "https://clerk.example.test/.well-known/jwks.json"
KEY_ID = "ins_listed"
FRONTEND = "https://ui.automatos.app"
#: Well past the leeway: the test is never decided by how long it takes to run.
WELL_PAST = 60


@pytest.fixture(scope="module")
def signing_key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _token(private_key, *, key_id: str = KEY_ID, **claims) -> str:
    now = int(time.time())
    body = {"sub": "user_keys_test", "azp": FRONTEND, "iat": now - 5, "nbf": now - 5, "exp": now + 300}
    return jwt.encode({**body, **claims}, private_key, algorithm="RS256", headers={"kid": key_id})


def _key_set(private_key) -> bytes:
    """The key set Clerk serves: this key's public half, under ``KEY_ID``."""
    key = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(private_key.public_key()))
    return json.dumps({"keys": [{**key, "kid": KEY_ID, "use": "sig", "alg": "RS256"}]}).encode()


@pytest.fixture
def clerk():
    """A ClerkAuth that reads its keys from ``JWKS_URL`` with nothing cached."""
    import core.auth.clerk as clerk_mod
    import core.auth.clerk_azp as azp_mod

    with patch.object(clerk_mod.config, "CLERK_JWKS_URL", JWKS_URL), \
         patch.object(clerk_mod.config, "CLERK_AUDIENCE", ""), \
         patch.object(azp_mod.config, "CLERK_AUTHORIZED_PARTIES", FRONTEND):
        yield clerk_mod.ClerkAuth()


def _keys_answer(answer):
    """The connection PyJWT's key client opens: it raises ``answer``, or serves it as the body."""
    effect = answer if isinstance(answer, Exception) else lambda *_a, **_k: io.BytesIO(answer)
    return patch.object(urllib.request.OpenerDirector, "open", side_effect=effect)


UNREACHABLE = [
    pytest.param(URLError("no route to host"), id="no-connection"),
    pytest.param(TimeoutError("timed out"), id="timeout"),
    pytest.param(ConnectionResetError("reset by peer"), id="dropped"),
    pytest.param(HTTPError(JWKS_URL, 502, "Bad Gateway", None, io.BytesIO(b"")), id="clerk-5xx"),
    pytest.param(b"<html>Bad Gateway</html>", id="a-page-served-with-a-200"),
    pytest.param(b"", id="an-empty-200"),
]


@pytest.mark.parametrize("answer", UNREACHABLE)
def test_keys_that_cannot_be_fetched_are_a_503_not_a_refusal(clerk, signing_key, answer):
    import core.auth.clerk as clerk_mod

    with _keys_answer(answer), pytest.raises(HTTPException) as exc:
        clerk.verify_token(_token(signing_key))
    assert exc.value.status_code == 503
    assert exc.value.headers == {"Retry-After": str(clerk_mod.KEYS_RETRY_AFTER_SECONDS)}
    assert exc.value.detail == clerk_mod.SIGN_IN_CHECK_UNAVAILABLE


@pytest.mark.asyncio
async def test_the_request_dependency_answers_503_too(clerk, signing_key):
    import core.auth.hybrid as hybrid

    request = MagicMock()
    request.method = "GET"
    request.headers = {"authorization": f"Bearer {_token(signing_key)}"}
    request.query_params = {}
    request.state = MagicMock(spec=[])

    with patch.object(hybrid, "get_clerk_auth", return_value=clerk), \
         patch.object(hybrid, "SessionLocal", MagicMock(return_value=MagicMock())), \
         _keys_answer(URLError("no route to host")), \
         pytest.raises(HTTPException) as exc:
        await hybrid.get_request_context_hybrid(request)
    assert exc.value.status_code == 503


def test_a_token_is_accepted_once_the_keys_can_be_fetched_again(clerk, signing_key):
    token = _token(signing_key)
    with _keys_answer(URLError("no route to host")), pytest.raises(HTTPException):
        clerk.verify_token(token)
    with _keys_answer(_key_set(signing_key)):
        assert clerk.verify_token(token)["sub"] == "user_keys_test"


def test_what_the_keys_refuse_is_still_refused(clerk, signing_key):
    another_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    with _keys_answer(_key_set(signing_key)):
        assert clerk.verify_token(_token(signing_key)) is not None
        assert clerk.verify_token(_token(signing_key, key_id="ins_unlisted")) is None
        assert clerk.verify_token(_token(another_key)) is None
        assert clerk.verify_token(_token(signing_key, azp="https://evil.example")) is None
        assert clerk.verify_token("not-a-token") is None


@pytest.mark.parametrize("claim, seconds, accepted", [
    ("exp", -2, True),
    ("exp", -WELL_PAST, False),
    ("nbf", 3, True),
    ("nbf", WELL_PAST, False),
    ("iat", 3, True),
    ("iat", WELL_PAST, False),
])
def test_times_are_read_with_a_few_seconds_of_leeway(clerk, signing_key, claim, seconds, accepted):
    token = _token(signing_key, **{claim: int(time.time()) + seconds})
    with _keys_answer(_key_set(signing_key)):
        assert (clerk.verify_token(token) is not None) is accepted
