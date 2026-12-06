"""PRD-296 Wave 3 · S3.1 tests: Plane 1 mTLS and AWS IAM workload-identity SigV4 drivers."""

from __future__ import annotations

import ssl
from datetime import datetime, timedelta, timezone
from typing import Tuple

import pytest
from botocore.auth import S3SigV4Auth, SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.credentials import Credentials
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from api.credentials import _redact_credential_data
from core.credentials.drivers.aws_iam import (
    AwsAmbientCredentials,
    AwsIamAuditError,
    AwsIamDriverError,
    AwsIamStaticKeyForbiddenError,
    sign_aws_sigv4_headers,
    sign_request_with_workload_identity,
    validate_aws_iam_fields,
)
from core.credentials.drivers.mtls import (
    MtlsAuditError,
    MtlsDriverError,
    build_mtls_ssl_context,
    validate_mtls_fields,
)
from core.credentials.types import get_credential_type_by_name
from core.models.credentials import CredentialAuditLog

_TEST_ROLE_ARN = "arn:aws:iam::123456789012:role/automatos-workspace-reader"


def _make_self_signed_pem(cn: str = "sandbox-client.internal", *, expired: bool = False) -> Tuple[str, str]:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])
    now = datetime.now(timezone.utc)
    not_before = now - timedelta(days=10)
    not_after = now - timedelta(days=1) if expired else now + timedelta(days=30)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(not_before)
        .not_valid_after(not_after)
        .sign(key, hashes.SHA256())
    )
    cert_pem = cert.public_bytes(serialization.Encoding.PEM).decode("utf-8")
    key_pem = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")
    return cert_pem, key_pem


@pytest.fixture()
def audit_db():
    engine = create_engine("sqlite:///:memory:")
    CredentialAuditLog.__table__.create(bind=engine)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


class _BrokenDb:
    def add(self, _obj):
        pass

    def commit(self):
        raise RuntimeError("audit storage offline")

    def rollback(self):
        pass


def test_credential_type_schemas_and_api_redaction_strip_mtls_private_key():
    mtls_type = get_credential_type_by_name("mtls_client_cert")
    assert mtls_type is not None
    fields = {f["name"]: f for f in mtls_type["schema_definition"]}
    assert fields["client_key_pem"]["type"] == "password"

    redacted = _redact_credential_data(
        "mtls_client_cert",
        {"client_cert_pem": "CERT", "client_key_pem": "SUPER_SECRET_KEY", "allowed_host": "runner.internal"},
    )
    assert "client_key_pem" not in redacted
    assert redacted["client_cert_pem"] == "CERT"

    aws_type = get_credential_type_by_name("aws_iam_workload_identity")
    assert aws_type is not None
    aws_fields = {f["name"]: f for f in aws_type["schema_definition"]}
    assert "access_key_id" not in aws_fields and "secret_access_key" not in aws_fields
    assert aws_fields["role_arn"]["required"] is True


def test_mtls_driver_validates_pins_private_ca_requires_target_host_and_audits(audit_db):
    cert_pem, key_pem = _make_self_signed_pem("runner-api.internal")
    ca_pem, _ = _make_self_signed_pem("automatos-internal-ca")

    mat = validate_mtls_fields({"client_cert_pem": cert_pem, "client_key_pem": key_pem, "ca_bundle_pem": ca_pem})
    assert "CN=runner-api.internal" in mat.subject

    ctx = build_mtls_ssl_context(
        {"client_cert_pem": cert_pem, "client_key_pem": key_pem, "ca_bundle_pem": ca_pem, "allowed_host": "k8s-runner.internal"},
        target_host="k8s-runner.internal",
        db=audit_db,
        credential_id=42,
        user_id="user_1",
    )
    assert isinstance(ctx, ssl.SSLContext)
    assert ctx.minimum_version == ssl.TLSVersion.TLSv1_2
    assert ctx.verify_mode == ssl.CERT_REQUIRED and ctx.check_hostname is True
    # Pinned to ONLY the private CA (not public system trust store)
    assert ctx.cert_store_stats()["x509_ca"] <= 2

    # Missing target_host when allowed_host is pinned MUST be refused & audited
    with pytest.raises(MtlsDriverError, match="allowed_host"):
        build_mtls_ssl_context(
            {"client_cert_pem": cert_pem, "client_key_pem": key_pem, "allowed_host": "k8s-runner.internal"},
            target_host=None,
            db=audit_db,
            credential_id=42,
        )
    rows = audit_db.query(CredentialAuditLog).all()
    assert [r.action for r in rows] == ["mtls_context_built", "mtls_context_refused"]


def test_mtls_driver_rejects_mismatched_key_expired_cert_and_audit_failure():
    cert_a, key_a = _make_self_signed_pem("client-a")
    _cert_b, key_b = _make_self_signed_pem("client-b")
    expired_cert, expired_key = _make_self_signed_pem("expired", expired=True)

    with pytest.raises(MtlsDriverError, match="does not match"):
        validate_mtls_fields({"client_cert_pem": cert_a, "client_key_pem": key_b})
    with pytest.raises(MtlsDriverError, match="expired"):
        validate_mtls_fields({"client_cert_pem": expired_cert, "client_key_pem": expired_key})
    with pytest.raises(MtlsAuditError):
        build_mtls_ssl_context({"client_cert_pem": cert_a, "client_key_pem": key_a}, db=_BrokenDb(), credential_id=42)


def test_aws_iam_driver_refuses_static_keys_akia_missing_role_and_invalid_service():
    with pytest.raises(AwsIamStaticKeyForbiddenError):
        validate_aws_iam_fields({"service": "s3", "region": "us-east-1", "role_arn": _TEST_ROLE_ARN, "access_key_id": "AKIAEXAMPLE"})
    with pytest.raises(AwsIamStaticKeyForbiddenError):
        AwsAmbientCredentials(access_key_id="AKIAIOSFODNN7EXAMPLE", secret_access_key="sec", session_token="tok")
    with pytest.raises(AwsIamStaticKeyForbiddenError):
        AwsAmbientCredentials(access_key_id="ASIAIOSFODNN7EXAMPLE", secret_access_key="sec", session_token="")
    with pytest.raises(AwsIamDriverError, match="role_arn"):
        validate_aws_iam_fields({"service": "logs", "region": "us-east-1"})
    with pytest.raises(AwsIamDriverError, match="ALLOWED_AWS_SERVICES"):
        validate_aws_iam_fields({"service": "iam", "region": "us-east-1", "role_arn": _TEST_ROLE_ARN})
    with pytest.raises(AwsIamDriverError, match="Invalid AWS region"):
        validate_aws_iam_fields({"service": "s3", "region": "mars-west-99!", "role_arn": _TEST_ROLE_ARN})


def test_aws_iam_sigv4_matches_botocore_on_s3_plus_and_default_port_and_assumes_role(audit_db):
    creds = AwsAmbientCredentials(
        access_key_id="ASIAIOSFODNN7EXAMPLE",
        secret_access_key="wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        session_token="FwoGZXIvYXdzEBYaDExampleSessionToken",
    )
    fixed_dt = datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc)
    boto_creds = Credentials(creds.access_key_id, creds.secret_access_key, creds.session_token)

    # Parity check against botocore on S3 encoded path, '+' in query, and explicit :443 port
    for service, url in (
        ("s3", "https://my-bucket.s3.us-east-1.amazonaws.com/my%20file.txt"),
        ("logs", "https://logs.us-east-1.amazonaws.com:443/?q=a+b"),
    ):
        ours = sign_aws_sigv4_headers("GET", url, service=service, region="us-east-1", credentials=creds, amz_dt=fixed_dt)
        ref_req = AWSRequest(method="GET", url=url, headers={"X-Amz-Date": "20261206T120000Z"})
        (S3SigV4Auth if service == "s3" else SigV4Auth)(boto_creds, service, "us-east-1").add_auth(ref_req)
        assert ours["Authorization"] == ref_req.headers["Authorization"]

    class _FakeSts:
        def __init__(self) -> None:
            self.assumed: list[str] = []

        def assume_role(self, **kwargs):
            self.assumed.append(kwargs["RoleArn"])
            return {
                "Credentials": {
                    "AccessKeyId": creds.access_key_id,
                    "SecretAccessKey": creds.secret_access_key,
                    "SessionToken": creds.session_token,
                }
            }

    sts = _FakeSts()
    signed = sign_request_with_workload_identity(
        {"service": "logs", "region": "us-east-1", "role_arn": _TEST_ROLE_ARN},
        method="POST",
        url="https://logs.us-east-1.amazonaws.com/",
        body=b'{"limit":10}',
        workspace_id="ws-123",
        sts_client=sts,
        amz_dt=fixed_dt,
        db=audit_db,
        credential_id=77,
    )
    assert sts.assumed == [_TEST_ROLE_ARN]
    assert signed["Authorization"].startswith("AWS4-HMAC-SHA256 ")

    # Unpinned arbitrary host refused & audited
    with pytest.raises(AwsIamDriverError, match="official"):
        sign_request_with_workload_identity(
            {"service": "logs", "region": "us-east-1", "role_arn": _TEST_ROLE_ARN},
            method="GET",
            url="https://evil.example.com/",
            credentials=creds,
            amz_dt=fixed_dt,
            db=audit_db,
            credential_id=77,
        )
    assert [r.action for r in audit_db.query(CredentialAuditLog).all()] == ["aws_iam_sigv4_signed", "aws_iam_sigv4_refused"]

    with pytest.raises(AwsIamAuditError):
        sign_request_with_workload_identity(
            {"service": "logs", "region": "us-east-1", "role_arn": _TEST_ROLE_ARN},
            method="GET",
            url="https://logs.us-east-1.amazonaws.com/",
            credentials=creds,
            amz_dt=fixed_dt,
            db=_BrokenDb(),
            credential_id=77,
        )
