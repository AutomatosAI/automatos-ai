"""PRD-327 Wave 2 (US-202) — Dual-auth (AssumeRole + HMAC ExternalId / IAM Keys), CFN Quick-Create & SSRF-safe PUT."""
from __future__ import annotations

import hashlib
import hmac
import ipaddress
import re
import shlex
from pathlib import Path
from typing import Any, Dict, Mapping, Optional
from urllib.parse import urlencode, urlparse

import boto3
import httpx
from botocore.exceptions import BotoCoreError, ClientError

from core import editions
from core.security import web_access
from services.deploy_targets.aws_amplify_errors import (
    AwsAmplifyHostingError,
    translate_aws_error,
    validate_amplify_app_id,
    validate_aws_access_key_id,
    validate_aws_region,
    validate_aws_role_arn,
    validate_external_id,
)

DEFAULT_AWS_REGION = "eu-north-1"
RECOMMENDED_AWS_REGIONS: tuple[str, ...] = (
    "eu-north-1",
    "eu-west-1",
    "eu-central-1",
    "us-east-1",
    "us-west-2",
    "ap-southeast-1",
)
ASSUME_ROLE_DURATION_SECONDS = 900
UPLOAD_TIMEOUT_SECONDS = 30.0
MIN_SECRET_ACCESS_KEY_LEN = 16

_LOCAL_DEV_EXTERNAL_ID_SECRET = b"automatos-local-dev-aws-amplify-external-id-v1"
_EXTERNAL_ID_DOMAIN_PREFIX = "aws-amplify-ext-v1:"
_STACK_NAME = "automatos-amplify-deploy"
_CFN_TEMPLATE_RELPATH = Path("deploy") / "cloudformation" / "automatos-amplify-deploy-target.yaml"

_S3_VIRTUAL_HOST_RE = re.compile(
    r"^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]\.s3(?:[.-][a-z]{2}(?:-[a-z]+)+-\d+)?\.amazonaws\.com$"
)
_S3_PATH_HOST_RE = re.compile(r"^s3(?:[.-][a-z]{2}(?:-[a-z]+)+-\d+)?\.amazonaws\.com$")
_PRINCIPAL_ARN_RE = re.compile(r"^arn:aws(?:-[a-z]+)?:iam::\d{12}:(?:role|user|root)[\w+=,.@/-]*$")
_SAFE_APP_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _resolve_external_id_signing_secret() -> bytes:
    """Resolve the server-side HMAC key for ExternalId derivation (local fallback only in local edition)."""
    from config import config

    for attr_name in ("CREDENTIAL_ENCRYPTION_KEY", "SECRET_KEY", "JWT_SECRET_KEY"):
        cfg_val = str(getattr(config, attr_name, "") or "").strip()
        if cfg_val:
            return cfg_val.encode("utf-8")
    if editions.current().generates_first_run_credential_key:
        return _LOCAL_DEV_EXTERNAL_ID_SECRET
    raise AwsAmplifyHostingError(
        "MISSING_SIGNING_SECRET",
        "Server encryption/signing secret is not configured; cannot derive workspace AWS ExternalId.",
        status_code=500,
    )


def derive_workspace_external_id(workspace_id: Any) -> str:
    """Derive an unpredictable per-workspace STS ExternalId (``amts-ws-<32-hex>``) via HMAC-SHA256."""
    ws_str = str(workspace_id or "").strip()
    if not ws_str:
        raise AwsAmplifyHostingError("INVALID_WORKSPACE_ID", "Workspace ID is required to derive AWS ExternalId.")
    secret = _resolve_external_id_signing_secret()
    msg = f"{_EXTERNAL_ID_DOMAIN_PREFIX}{ws_str}".encode("utf-8")
    digest = hmac.new(secret, msg, hashlib.sha256).hexdigest()[:32]
    return f"amts-ws-{digest}"


def infer_aws_auth_mode(cred_data: Mapping[str, Any]) -> str:
    """Infer AWS Amplify auth mode (``assume_role`` or ``iam_keys``) from credential fields."""
    explicit = str(cred_data.get("auth_mode") or "").strip().lower()
    if explicit in {"assume_role", "iam_keys"}:
        return explicit
    if explicit:
        raise AwsAmplifyHostingError(
            "INVALID_AUTH_MODE",
            "auth_mode must be 'assume_role' or 'iam_keys'.",
        )
    if str(cred_data.get("role_arn") or "").strip():
        return "assume_role"
    if str(cred_data.get("access_key_id") or "").strip():
        return "iam_keys"
    raise AwsAmplifyHostingError(
        "MISSING_AWS_CREDENTIALS",
        "Provide either a Cross-Account IAM Role ARN (assume_role) or scoped IAM Access Keys (iam_keys).",
    )


def _assume_amplify_role(
    cred_data: Mapping[str, Any],
    workspace_id: Any,
    region: str,
    sts_client: Any = None,
) -> Dict[str, Any]:
    """Assume the workspace-pinned IAM Role with server-derived ExternalId."""
    role_arn = validate_aws_role_arn(cred_data.get("role_arn"))
    external_id = derive_workspace_external_id(workspace_id)
    sts = sts_client if sts_client is not None else boto3.client("sts", region_name=region)
    try:
        resp = sts.assume_role(
            RoleArn=role_arn,
            RoleSessionName=f"automatos-amplify-{external_id[-12:]}",
            ExternalId=external_id,
            DurationSeconds=ASSUME_ROLE_DURATION_SECONDS,
        )
    except (ClientError, BotoCoreError) as exc:
        raise translate_aws_error(exc, region=region) from exc
    creds = resp.get("Credentials") if isinstance(resp, Mapping) else None
    if not isinstance(creds, Mapping) or not creds.get("AccessKeyId") or not creds.get("SecretAccessKey"):
        raise AwsAmplifyHostingError(
            "AWS_STS_INVALID_RESPONSE",
            "AWS STS AssumeRole returned incomplete temporary credentials.",
            status_code=502,
        )
    return {
        "aws_access_key_id": str(creds["AccessKeyId"]),
        "aws_secret_access_key": str(creds["SecretAccessKey"]),
        "aws_session_token": str(creds.get("SessionToken") or ""),
        "region_name": region,
        "auth_mode": "assume_role",
    }


def resolve_amplify_session_credentials(
    cred_data: Mapping[str, Any],
    workspace_id: Any,
    *,
    sts_client: Any = None,
) -> Dict[str, Any]:
    """Resolve short-lived STS or scoped IAM session credentials for boto3 Amplify calls."""
    region = validate_aws_region(cred_data.get("region"))
    auth_mode = infer_aws_auth_mode(cred_data)
    if auth_mode == "assume_role":
        return _assume_amplify_role(cred_data, workspace_id, region, sts_client=sts_client)

    access_key_id = validate_aws_access_key_id(cred_data.get("access_key_id"))
    secret_access_key = str(cred_data.get("secret_access_key") or "").strip()
    if len(secret_access_key) < MIN_SECRET_ACCESS_KEY_LEN:
        raise AwsAmplifyHostingError(
            "INVALID_AWS_SECRET_KEY",
            "AWS Secret Access Key is required and appears too short.",
        )
    out: Dict[str, Any] = {
        "aws_access_key_id": access_key_id,
        "aws_secret_access_key": secret_access_key,
        "region_name": region,
        "auth_mode": "iam_keys",
    }
    session_token = str(cred_data.get("session_token") or "").strip()
    if session_token:
        out["aws_session_token"] = session_token
    return out


def validate_s3_cfn_template_url(raw_url: Optional[str]) -> Optional[str]:
    """Validate that a CloudFormation template URL is strictly an HTTPS Amazon S3 URL on amazonaws.com."""
    cleaned = str(raw_url or "").strip()
    if not cleaned:
        return None
    try:
        parsed = urlparse(cleaned)
        port = parsed.port
    except ValueError:
        return None
    host = (parsed.hostname or "").lower().rstrip(".")
    if (
        parsed.scheme != "https"
        or port not in (None, 443)
        or "@" in parsed.netloc
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or not parsed.path
        or parsed.path == "/"
    ):
        return None
    if not (_S3_VIRTUAL_HOST_RE.fullmatch(host) or _S3_PATH_HOST_RE.fullmatch(host)):
        return None
    return cleaned


def _validate_principal_arn(raw_arn: Optional[str]) -> Optional[str]:
    cleaned = str(raw_arn or "").strip()
    if not cleaned or not _PRINCIPAL_ARN_RE.fullmatch(cleaned):
        return None
    return cleaned


def _build_cli_deploy_command(
    region: str, principal_arn: Optional[str], external_id: str, app_name: str, existing_app_id: str
) -> str:
    cli_principal = principal_arn or "arn:aws:iam::<AUTOMATOS_ACCOUNT_ID>:role/<AUTOMATOS_ROLE>"
    overrides = [
        f"AutomatosPrincipalArn={cli_principal}",
        f"ExternalId={external_id}",
        f"AppName={app_name}",
    ]
    if existing_app_id:
        overrides.append(f"ExistingAppId={existing_app_id}")
    quoted_overrides = " ".join(shlex.quote(item) for item in overrides)
    return (
        f"aws cloudformation deploy --region {shlex.quote(region)} "
        f"--stack-name {_STACK_NAME} "
        "--template-file automatos-amplify-deploy-target.yaml "
        "--capabilities CAPABILITY_IAM "
        f"--parameter-overrides {quoted_overrides}"
    )


def build_cfn_quick_create_url(
    region: str,
    external_id: str,
    app_name: str = "automatos-site",
    existing_app_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Build AWS Console CloudFormation Quick-Create metadata (or local CLI fallback when unconfigured)."""
    clean_region = validate_aws_region(region or DEFAULT_AWS_REGION)
    clean_ext = validate_external_id(external_id)
    clean_app_name = str(app_name or "automatos-site").strip()
    if not _SAFE_APP_NAME_RE.fullmatch(clean_app_name):
        raise AwsAmplifyHostingError("INVALID_APP_NAME", "App name must be 1-64 letters, digits, '.', '_', or '-'.")
    clean_existing = validate_amplify_app_id(existing_app_id) if str(existing_app_id or "").strip() else ""

    from config import config

    template_url = validate_s3_cfn_template_url(getattr(config, "AUTOMATOS_AWS_CFN_TEMPLATE_URL", ""))
    principal_arn = _validate_principal_arn(getattr(config, "AUTOMATOS_AWS_PRINCIPAL_ARN", ""))
    quick_create_available = bool(template_url and principal_arn)
    quick_create_url: Optional[str] = None
    if quick_create_available and template_url and principal_arn:
        params: Dict[str, str] = {
            "templateURL": template_url,
            "stackName": _STACK_NAME,
            "param_AutomatosPrincipalArn": principal_arn,
            "param_ExternalId": clean_ext,
            "param_AppName": clean_app_name,
        }
        if clean_existing:
            params["param_ExistingAppId"] = clean_existing
        quick_create_url = (
            f"https://{clean_region}.console.aws.amazon.com/cloudformation/home"
            f"?region={clean_region}#/stacks/quickcreate?{urlencode(params)}"
        )

    cli_cmd = _build_cli_deploy_command(clean_region, principal_arn, clean_ext, clean_app_name, clean_existing)
    return {
        "quick_create_available": quick_create_available,
        "quick_create_url": quick_create_url,
        "cli_deploy_command": cli_cmd,
        "default_region": clean_region,
        "recommended_regions": list(RECOMMENDED_AWS_REGIONS),
    }


def load_cfn_template_yaml() -> str:
    """Read the bundled CloudFormation template YAML (packaged inside orchestrator/ and deploy/)."""
    packaged = Path(__file__).resolve().parent / "templates" / "automatos-amplify-deploy-target.yaml"
    if packaged.is_file():
        return packaged.read_text(encoding="utf-8")
    repo_root = Path(__file__).resolve().parents[3]
    template_path = repo_root / _CFN_TEMPLATE_RELPATH
    if template_path.is_file():
        return template_path.read_text(encoding="utf-8")
    raise AwsAmplifyHostingError(
        "CFN_TEMPLATE_MISSING",
        "CloudFormation template file is not available on this server.",
        status_code=500,
    )


def validate_aws_upload_url(raw_url: str) -> str:
    """Strictly pin Amplify presigned ``zipUploadUrl`` to HTTPS ``*.amazonaws.com`` on port 443."""
    cleaned = str(raw_url or "").strip()
    if not cleaned or any(ord(c) < 0x20 or ord(c) == 0x7F for c in cleaned):
        raise AwsAmplifyHostingError(
            "UNTRUSTED_UPLOAD_URL",
            "AWS Amplify returned an untrusted upload URL; refusing to transmit files.",
            status_code=400,
        )
    try:
        parsed = urlparse(cleaned)
        port = parsed.port
    except ValueError as exc:
        raise AwsAmplifyHostingError(
            "UNTRUSTED_UPLOAD_URL",
            "AWS Amplify returned an untrusted upload URL; refusing to transmit files.",
            status_code=400,
        ) from exc
    host = (parsed.hostname or "").lower().rstrip(".")
    is_ip = False
    try:
        ipaddress.ip_address(host)
        is_ip = True
    except ValueError:
        is_ip = False
    if (
        parsed.scheme != "https"
        or not host
        or is_ip
        or not host.endswith(".amazonaws.com")
        or host == ".amazonaws.com"
        or port not in (None, 443)
        or "@" in parsed.netloc
        or parsed.username
        or parsed.password
        or parsed.fragment
    ):
        raise AwsAmplifyHostingError(
            "UNTRUSTED_UPLOAD_URL",
            "AWS Amplify returned an untrusted upload URL; refusing to transmit files.",
            status_code=400,
        )
    return cleaned


async def send_pinned_aws_put(
    url: str,
    data: bytes,
    *,
    timeout: float = UPLOAD_TIMEOUT_SECONDS,
    transport: Optional[httpx.AsyncBaseTransport] = None,
) -> httpx.Response:
    """Execute a DNS-pinned SSRF-safe HTTPS PUT to an AWS presigned URL (zero redirects, no env proxy)."""
    clean_url = validate_aws_upload_url(url)
    headers = {"Content-Type": "application/zip"}
    try:
        if transport is not None:
            async with httpx.AsyncClient(
                transport=transport, timeout=timeout, follow_redirects=False, trust_env=False
            ) as client:
                resp = await client.put(clean_url, content=data, headers=headers)
        else:
            target = await web_access.resolve_outbound_async(clean_url, purpose="partner", enforce_switch=False)
            if not target.ok:
                raise AwsAmplifyHostingError(
                    "UNTRUSTED_UPLOAD_URL",
                    "Outbound upload to AWS presigned URL was refused by network policy.",
                    status_code=403,
                )
            async with httpx.AsyncClient(
                timeout=timeout, follow_redirects=False, trust_env=False
            ) as client:
                req = web_access.build_pinned_request(
                    client, "PUT", clean_url, target, content=data, headers=headers
                )
                resp = await client.send(req)
    except AwsAmplifyHostingError:
        raise
    except httpx.HTTPError as exc:
        raise AwsAmplifyHostingError(
            "AWS_UPLOAD_NETWORK_ERROR",
            "Network error uploading static bundle to AWS Amplify presigned URL.",
            status_code=502,
            transient=True,
        ) from exc

    if 300 <= resp.status_code < 400:
        raise AwsAmplifyHostingError(
            "UNTRUSTED_UPLOAD_REDIRECT",
            "AWS presigned upload endpoint returned a redirect; refusing to follow redirects.",
            status_code=502,
        )
    return resp


__all__ = [
    "ASSUME_ROLE_DURATION_SECONDS",
    "DEFAULT_AWS_REGION",
    "RECOMMENDED_AWS_REGIONS",
    "UPLOAD_TIMEOUT_SECONDS",
    "build_cfn_quick_create_url",
    "derive_workspace_external_id",
    "infer_aws_auth_mode",
    "load_cfn_template_yaml",
    "resolve_amplify_session_credentials",
    "send_pinned_aws_put",
    "validate_aws_upload_url",
    "validate_s3_cfn_template_url",
]
