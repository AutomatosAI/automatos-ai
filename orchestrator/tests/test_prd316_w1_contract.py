"""PRD-316 Wave 1 (§11): core reads and writes the same bytes as the Executor and the browser.

The examples are the shared file the other two halves are tested against as well
(``tests/fixtures/signed_approvals/examples.json``). A change to any of them is a change to the contract.
"""
from __future__ import annotations

import base64
import copy
import json

import pytest

from services.changes import approvals, canonical, documents, hello, keys, passkeys, states
from tests.helpers_prd316 import EXAMPLES, Passkey, template

GRANT, PASSKEY = EXAMPLES["grant"], EXAMPLES["passkey"]
DOCUMENT = EXAMPLES["proposal"]["document"]
WORKSPACE, PERSON = "00000000-0000-4000-8000-000000000001", 12


@pytest.mark.parametrize("example", EXAMPLES["canonical"]["accepted"], ids=lambda e: e["name"])
def test_every_accepted_value_has_the_shared_text_and_hash(example):
    assert canonical.canonical_text(example["value"]) == example["text"]
    assert canonical.domain_hash(EXAMPLES["canonical"]["domain"], example["value"]) == example["hash"]
    assert canonical.read_strict(example["text"]) == example["value"]


@pytest.mark.parametrize("example", EXAMPLES["canonical"]["refused"], ids=lambda e: e["name"])
def test_every_refused_text_is_refused(example):
    with pytest.raises(canonical.CanonicalError):
        canonical.read_strict(example["text"])


def test_a_hash_of_one_kind_of_document_never_stands_for_another():
    assert canonical.domain_hash("a.v1", {"x": 1}) != canonical.domain_hash("b.v1", {"x": 1})


def test_the_document_the_approval_and_the_hello_have_the_shared_hashes():
    read = documents.read_document(json.dumps(DOCUMENT, indent=2))
    assert (read.text, read.hash) == (EXAMPLES["proposal"]["text"], EXAMPLES["proposal"]["hash"])
    assert approvals.challenge_of(GRANT["payload"]).hex() == GRANT["signed_bytes_sha256"]
    assert hello.digest_of(EXAMPLES["hello"]["body"]) == EXAMPLES["hello"]["digest"]


def test_the_shared_approval_is_good_and_its_envelope_is_the_shared_one():
    approval, fields = approvals.read_payload(GRANT["payload"]), GRANT["fields"]
    expected = approvals.Expected(fields["grant_id"], fields["proposal_hash"], fields["audience"], fields["approver"], 3_600)
    assert approvals.payload_problem(approval, expected, fields["issued_at"]) is None
    assert passkeys.key_id(PASSKEY["public_key"]) == PASSKEY["keyid"]
    signature = passkeys.read_signature(PASSKEY["signature"])
    assert passkeys.signature_problem(signature, public_key=PASSKEY["public_key"], site=PASSKEY["site"],
                                      challenge=approvals.challenge_of(GRANT["payload"])) is None
    envelope = json.loads(approvals.envelope_text(GRANT["payload"], [signature.entry(PASSKEY["keyid"])]))
    assert envelope == {**EXAMPLES["envelope"], "signatures": [PASSKEY["signature"]]}


def test_the_shared_statement_of_a_new_key_verifies():
    statement, assertion = EXAMPLES["approver_key"]["statement"], EXAMPLES["approver_key"]["assertion"]
    new = keys.NewKey(name=statement["name"], public_key=statement["public_key"], credential_id="AA",
                      issued_at=statement["issued_at"], parts=assertion)
    challenge = keys.statement_challenge(WORKSPACE, PERSON, new)
    assert base64.urlsafe_b64encode(challenge).rstrip(b"=").decode() == EXAMPLES["approver_key"]["challenge"]
    assert passkeys.signature_problem(passkeys.read_signature(assertion), public_key=statement["public_key"],
                                      challenge=challenge, site=PASSKEY["site"]) is None


# ── what a passkey's answer must be ───────────────────────────────────────────


@pytest.mark.parametrize("name, value", [
    ("sig", None), ("sig", ""), ("sig", "not base64!"), ("authenticator_data", base64.b64encode(b"x" * 36).decode()),
    ("client_data_json", "A" * 9_000),
])
def test_a_malformed_signature_is_refused_before_anything_is_verified(name, value):
    with pytest.raises(passkeys.PasskeyError):
        passkeys.read_signature({**PASSKEY["signature"], name: value})


@pytest.mark.parametrize("client_data", [b"", b"[]", b"\xff", b"[" * 100_000, b'{"type":"webauthn.get"}'])
def test_client_data_that_says_nothing_verifies_nothing(client_data):
    signature = passkeys.PasskeySignature(sig=b"x", authenticator_data=b"x" * 37, client_data_json=client_data)
    assert passkeys.signature_problem(signature, public_key=PASSKEY["public_key"], challenge=b"c",
                                      site=PASSKEY["site"]) == passkeys.NOT_VERIFIED


def test_only_a_p256_key_can_be_an_approval_key():
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec, ed25519

    for private in (ec.generate_private_key(ec.SECP384R1()), ed25519.Ed25519PrivateKey.generate()):
        der = private.public_key().public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
        with pytest.raises(passkeys.PasskeyError):
            passkeys.load_public_key(base64.b64encode(der).decode())
    with pytest.raises(passkeys.PasskeyError):
        passkeys.load_public_key("AAAA")


def test_a_site_is_its_scheme_host_and_port_and_a_passkey_belongs_to_its_host():
    assert passkeys.site_of("https://App.Example.com/tickets?x=1") == "https://app.example.com"
    assert passkeys.site_of("http://localhost:3000/") == "http://localhost:3000"
    assert passkeys.host_of("http://localhost:3000") == "localhost"
    key = Passkey()
    signature = passkeys.read_signature(key.sign(b"c", site="http://localhost:3000"))
    assert passkeys.signature_problem(signature, public_key=key.public_key, challenge=b"c",
                                      site="http://localhost:3000") is None


# ── what a document must be ───────────────────────────────────────────────────


@pytest.mark.parametrize("where, value", [
    (("schema",), "automatos.fix-proposal.v2"), (("risk",), "none"), (("params",), {"on": True}),
    (("target", "paths"), []), (("target", "expects"), ""), (("change", "patch"), "x" * 200_001),
    (("verify", "window_seconds"), 0), (("verify", "query"), "q" * 2_001), (("note",), "read me"),
])
def test_a_document_a_person_could_not_be_shown_is_refused(where, value):
    document = copy.deepcopy(DOCUMENT)
    part = document
    for name in where[:-1]:
        part = part[name]
    part[where[-1]] = value
    with pytest.raises(documents.DocumentError):
        documents.read_document(json.dumps(document))


def test_a_document_that_is_not_what_was_asked_for_names_the_field():
    read = documents.read_document(json.dumps(DOCUMENT))
    asked = {**{name: DOCUMENT[name] for name in ("ticket", "option", "proposed_by", "template", "params", "blast_radius")},
             "resource": DOCUMENT["target"]["resource"], "paths": DOCUMENT["target"]["paths"],
             "pass_if": DOCUMENT["verify"]["pass_if"], "window_seconds": DOCUMENT["verify"]["window_seconds"]}
    assert documents.differs_from(read, asked) is None
    for name in asked:
        assert documents.differs_from(read, {**asked, name: "something else"}) == name


# ── the hello, and how a change moves ─────────────────────────────────────────


def test_a_hello_names_its_limits_and_nothing_the_contract_does_not():
    body = EXAMPLES["hello"]["body"]
    assert hello.Hello.model_validate(body).executor_id == body["executor_id"]
    unlimited = template()
    unlimited["params"] = [{"name": "replicas", "type": "int"}]
    for wrong in ({"patch": "x"}, {"schema": "v2"}, {"high_risk_approvers": 0}, {"paused": "no"}, {"templates": [unlimited]}):
        with pytest.raises(ValueError):
            hello.Hello.model_validate({**body, **wrong})


def test_a_report_only_moves_a_change_forward():
    order = (states.SIGNED, states.APPLYING, states.APPLIED, states.HELD, states.ROLLING_BACK, states.ROLLED_BACK)
    for i, at in enumerate(order):
        for j, said in enumerate(order[1:], start=1):
            assert states.moves_on(at, said) is (j > i and at != states.ROLLED_BACK), (at, said)
    assert states.moves_on(states.EXPIRED, states.APPLIED) and states.moves_on(states.DECLINED, states.ROLLED_BACK)
    assert not states.moves_on(states.REQUESTED, states.APPLIED) and not states.moves_on(states.DRAFTED, states.APPLIED)
    assert not any(states.moves_on(states.VERIFIED, said) for said in states.REPORTED)
