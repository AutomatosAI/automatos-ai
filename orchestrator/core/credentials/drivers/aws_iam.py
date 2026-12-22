"""Plane 1 AWS IAM workload-identity SigV4 authentication driver (PRD-296 Wave 3 · S3.1).

Uses ``botocore``'s standard workload-identity chain (EKS IRSA / Pod Identity / STS) to
assume a workspace-scoped ``role_arn`` and signs requests with ``botocore.auth.SigV4Auth``
(or ``S3SigV4Auth`` for ``s3``). Explicitly REFUSES static long-lived IAM keys in the
credential vault and refuses signing as the pod's own IAM role without a workspace role ARN.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Mapping, Optional, Tuple
from urllib.parse import urlparse

import botocore.session
from botocore.auth import S3SigV4Auth, SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.credentials import Credentials

from core.credentials.drivers.audit import DriverAuditError, record_driver_audit

ALLOWED_AWS_SERVICES = frozenset({
    "bedrock",
    "bedrock-agentcore",
    "bedrock-runtime",
    "cloudwatch",
    "ecs",
    "eks",
    "execute-api",
    "kms",
    "logs",
    "s3",
    "secretsmanager",
    "sts",
})
_REGION_RE = re.compile(r"^[a-z]{2}(?:-[a-z]+)+-\d+$")
_ROLE_ARN_RE = re.compile(r"^arn:aws(?:-[a-z-]+)?:iam::\d{12}:role/[\w+=,.@/-]{1,512}$")
_FORBIDDEN_STATIC_KEY_FIELDS = frozenset({
    "access_key_id",
    "secret_access_key",
    "aws_access_key_id",
    "aws_secret_access_key",
})
_BOTO_SESSION = botocore.session.get_session()


class AwsIamDriverError(ValueError):
    """Raised when AWS IAM workload-identity config or signing inputs are invalid."""


class AwsIamStaticKeyForbiddenError(AwsIamDriverError):
    """Raised when static long-lived AWS keys are supplied in vault fields or without STS token."""


class AwsIamAuditError(DriverAuditError):
    """Raised when fail-closed audit logging fails while signing an AWS request."""


@dataclass(frozen=True)
class AwsAmbientCredentials:
    """Short-lived temporary AWS credentials (must carry a session token and non-AKIA key)."""

    access_key_id: str
    secret_access_key: str
    session_token: str

    def __post_init__(self) -> None:
        ak = self.access_key_id.strip()
        sk = self.secret_access_key.strip()
        st = self.session_token.strip()
        if not ak or not sk:
            raise AwsIamDriverError("AWS temporary credentials are incomplete.")
        if ak.startswith("AKIA") or not st:
            raise AwsIamStaticKeyForbiddenError(
                "AWS IAM workload-identity driver requires short-lived temporary STS credentials "
                "(static AKIA keys and tokenless credentials are forbidden)."
            )


def load_ambient_workload_credentials(session: Any = None) -> AwsAmbientCredentials:
    """Resolve short-lived IRSA / Pod Identity / STS credentials via botocore's provider chain."""
    sess = session or _BOTO_SESSION
    creds = sess.get_credentials()
    if creds is None:
        raise AwsIamDriverError("No ambient AWS workload-identity credentials available.")
    frozen = creds.get_frozen_credentials()
    return AwsAmbientCredentials(
        access_key_id=str(frozen.access_key or ""),
        secret_access_key=str(frozen.secret_key or ""),
        session_token=str(frozen.token or ""),
    )


def assume_workspace_role(
    role_arn: str,
    *,
    region: str,
    workspace_id: Any = None,
    external_id: Optional[str] = None,
    sts_client: Any = None,
) -> AwsAmbientCredentials:
    """Assume a workspace-scoped IAM ``role_arn`` via STS so workspaces never sign as the pod role."""
    client = sts_client or _BOTO_SESSION.create_client("sts", region_name=region)
    session_name = f"automatos-ws-{str(workspace_id or 'default')[:48]}"
    params: Dict[str, Any] = {"RoleArn": role_arn, "RoleSessionName": session_name, "DurationSeconds": 900}
    if external_id:
        params["ExternalId"] = external_id
    resp = client.assume_role(**params)
    c = resp.get("Credentials") or {}
    return AwsAmbientCredentials(
        access_key_id=str(c.get("AccessKeyId") or ""),
        secret_access_key=str(c.get("SecretAccessKey") or ""),
        session_token=str(c.get("SessionToken") or ""),
    )


def validate_aws_iam_fields(fields: Mapping[str, Any]) -> Tuple[str, str, str, Optional[str]]:
    """Validate workload-identity vault fields, refusing static keys and requiring ``role_arn``."""
    for key in _FORBIDDEN_STATIC_KEY_FIELDS:
        if str(fields.get(key) or "").strip():
            raise AwsIamStaticKeyForbiddenError(
                f"Static AWS key field '{key}' is forbidden; use workload identity (IRSA / Pod Identity)."
            )
    service = str(fields.get("service") or "").strip().lower()
    region = str(fields.get("region") or "").strip().lower()
    role_arn = str(fields.get("role_arn") or "").strip()
    if service not in ALLOWED_AWS_SERVICES:
        raise AwsIamDriverError(f"AWS service '{service}' is not in ALLOWED_AWS_SERVICES.")
    if not _REGION_RE.match(region):
        raise AwsIamDriverError(f"Invalid AWS region '{region}'.")
    if not _ROLE_ARN_RE.match(role_arn):
        raise AwsIamDriverError("AWS IAM workload-identity credentials require a valid IAM role_arn.")
    allowed_host = str(fields.get("allowed_host") or "").strip().lower() or None
    return service, region, role_arn, allowed_host


def _validate_aws_target_host(url: str, *, service: str, region: str, allowed_host: Optional[str]) -> str:
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise AwsIamDriverError("AWS SigV4 signing requires an https:// URL.")
    host = parsed.hostname.lower()
    if allowed_host:
        if host != allowed_host:
            raise AwsIamDriverError(f"Target host '{host}' does not match pinned AWS allowed_host '{allowed_host}'.")
        return host
    expected_suffix = f".{region}.amazonaws.com"
    if host == f"{service}{expected_suffix}" or host.endswith(f".{service}{expected_suffix}"):
        return host
    raise AwsIamDriverError(
        f"Target host '{host}' is not an official {service}.{region}.amazonaws.com endpoint "
        "(configure allowed_host for custom execute-api domains)."
    )


def sign_aws_sigv4_headers(
    method: str,
    url: str,
    *,
    service: str,
    region: str,
    credentials: AwsAmbientCredentials,
    body: bytes = b"",
    headers: Optional[Mapping[str, str]] = None,
    amz_dt: Optional[datetime] = None,
) -> Dict[str, str]:
    """Compute AWS SigV4 headers via ``botocore`` (``S3SigV4Auth`` for S3, ``SigV4Auth`` otherwise)."""
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise AwsIamDriverError("AWS SigV4 signing requires an https:// URL.")
    req_headers = {k: v for k, v in (headers or {}).items()}
    if amz_dt is not None:
        req_headers["X-Amz-Date"] = amz_dt.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    aws_req = AWSRequest(method=method.upper(), url=url, data=body, headers=req_headers)
    boto_creds = Credentials(credentials.access_key_id, credentials.secret_access_key, credentials.session_token)
    signer = S3SigV4Auth(boto_creds, service, region) if service == "s3" else SigV4Auth(boto_creds, service, region)
    signer.add_auth(aws_req)
    signed = dict(aws_req.headers.items())
    return {
        "Authorization": signed["Authorization"],
        "x-amz-date": signed["X-Amz-Date"],
        "x-amz-security-token": signed["X-Amz-Security-Token"],
        **({"x-amz-content-sha256": signed["X-Amz-Content-SHA256"]} if "X-Amz-Content-SHA256" in signed else {}),
    }


def _audit_aws(
    db: Any, credential_id: Optional[int], *, action: str, success: bool,
    user_id: Optional[str], error_message: Optional[str] = None, metadata: Optional[dict[str, Any]] = None,
) -> None:
    if db is None or credential_id is None:
        return
    try:
        record_driver_audit(
            db, credential_id=credential_id, action=action, success=success,
            user_id=user_id, error_message=error_message, metadata=metadata,
        )
    except DriverAuditError as exc:
        raise AwsIamAuditError(str(exc)) from exc


def sign_request_with_workload_identity(
    fields: Mapping[str, Any],
    *,
    method: str,
    url: str,
    body: bytes = b"",
    headers: Optional[Mapping[str, str]] = None,
    credentials: Optional[AwsAmbientCredentials] = None,
    workspace_id: Any = None,
    sts_client: Any = None,
    amz_dt: Optional[datetime] = None,
    db: Any = None,
    credential_id: Optional[int] = None,
    user_id: Optional[str] = None,
) -> Dict[str, str]:
    """Validate workload-identity fields, assume workspace role, sign via SigV4, and audit fail-closed."""
    try:
        service, region, role_arn, allowed_host = validate_aws_iam_fields(fields)
        target_host = _validate_aws_target_host(url, service=service, region=region, allowed_host=allowed_host)
    except AwsIamDriverError as exc:
        _audit_aws(db, credential_id, action="aws_iam_sigv4_refused", success=False, user_id=user_id, error_message=str(exc))
        raise
    creds = credentials or assume_workspace_role(
        role_arn, region=region, workspace_id=workspace_id,
        external_id=str(fields.get("external_id") or "").strip() or None, sts_client=sts_client,
    )
    signed = sign_aws_sigv4_headers(
        method, url, service=service, region=region, credentials=creds,
        body=body, headers=headers, amz_dt=amz_dt,
    )
    _audit_aws(
        db, credential_id, action="aws_iam_sigv4_signed", success=True, user_id=user_id,
        metadata={"service": service, "region": region, "role_arn": role_arn, "target_host": target_host},
    )
    return signed
