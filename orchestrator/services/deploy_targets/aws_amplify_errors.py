"""PRD-327 Wave 2 (US-201) — AWS Amplify Hosting validators, secret scrubbing & SCP-aware error translation."""
from __future__ import annotations

import re
from typing import Any, Dict, Mapping, Optional

from services.deploy_targets.protocol import DeployTargetError

AWS_AMPLIFY_CONSOLE_URL = "https://console.aws.amazon.com/amplify/home"

AWS_REGION_RE = re.compile(r"^[a-z]{2}(?:-[a-z]+)+-\d+$")
AMPLIFY_APP_ID_RE = re.compile(r"^[a-z0-9]{8,24}$")
AMPLIFY_BRANCH_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,63}$")
AWS_ROLE_ARN_RE = re.compile(r"^arn:aws(?:-[a-z]+)?:iam::\d{12}:role/[\w+=,.@/-]{1,512}$")
AWS_EXTERNAL_ID_RE = re.compile(r"^[\w+=,.@:/-]{16,128}$")
AWS_ACCESS_KEY_ID_RE = re.compile(r"^(?:AKIA|ASIA)[A-Z0-9]{16}$")
DOMAIN_NAME_RE = re.compile(r"^(?=.{1,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$")

_SCRUB_PATTERNS = (
    # Presigned URL and SigV4 query parameters (redact values, keep key names for debuggability).
    (re.compile(r"(?i)(X-Amz-Signature|X-Amz-Credential|X-Amz-Security-Token)=[^&\s\"'<>]+"), r"\1=[REDACTED]"),
    # AWS SigV4 Authorization headers.
    (re.compile(r"(?i)AWS4-HMAC-SHA256\s+[^\r\n]+"), "AWS4-HMAC-SHA256 [REDACTED]"),
    # JSON secret fields.
    (
        re.compile(r'"(secret_access_key|SecretAccessKey|aws_secret_access_key|session_token|SessionToken|aws_session_token)"\s*:\s*"[^"]*"'),
        r'"\1":"[REDACTED]"',
    ),
    # Key=value or key: value env/log assignments for AWS secrets & session tokens.
    (
        re.compile(
            r"(?i)\b(AWS_SECRET_ACCESS_KEY|AWS_SESSION_TOKEN|secret_access_key|SecretAccessKey|session_token|SessionToken)\s*([:=])\s*['\"]?[A-Za-z0-9/+=._-]{8,}['\"]?"
        ),
        r"\1\2[REDACTED]",
    ),
    # AWS Access Key IDs (AKIA/ASIA/etc.).
    (re.compile(r"\b(?:AKIA|ASIA|AGPA|AIDA|AROA|AIPA|ANPA|ANVA)[A-Z0-9]{16}\b"), "[REDACTED]"),
)

_SCP_MARKERS = (
    "service control policy",
    "explicit deny in a service control policy",
    "explicit deny in a scp",
)


def scrub_aws_secret_text(text: Any) -> str:
    """Redact AWS access keys, secret keys, session tokens, and SigV4 query params from diagnostic text."""
    cleaned = str(text or "")
    for pattern, repl in _SCRUB_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    return cleaned


class AwsAmplifyHostingError(DeployTargetError):
    """Safe, plain-English error for AWS Amplify Hosting operations (never echoes secrets)."""

    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 400,
        hint: Optional[str] = None,
        *,
        transient: bool = False,
    ) -> None:
        clean_message = scrub_aws_secret_text(message)
        self.hint: Optional[str] = scrub_aws_secret_text(hint) if hint else None
        super().__init__(code, clean_message, status_code=status_code, transient=transient)


def validate_aws_region(raw: Any) -> str:
    """Validate an AWS region code such as ``eu-north-1`` or ``us-east-1``."""
    val = str(raw or "").strip().lower()
    if not AWS_REGION_RE.fullmatch(val):
        raise AwsAmplifyHostingError(
            "INVALID_AWS_REGION",
            "AWS region must be a valid region identifier (for example 'eu-north-1' or 'us-east-1').",
        )
    return val


def validate_amplify_app_id(raw: Any) -> str:
    """Validate an AWS Amplify App ID (8-24 lowercase alphanumeric characters)."""
    val = str(raw or "").strip()
    if not AMPLIFY_APP_ID_RE.fullmatch(val):
        raise AwsAmplifyHostingError(
            "INVALID_AMPLIFY_APP_ID",
            "Amplify App ID must be 8-24 lowercase letters or digits (for example 'd1234567890abc').",
        )
    return val


def validate_amplify_branch_name(raw: Any) -> str:
    """Validate an AWS Amplify branch name without traversal or control characters."""
    val = str(raw or "").strip()
    if not AMPLIFY_BRANCH_RE.fullmatch(val) or ".." in val or val.endswith("/") or "//" in val:
        raise AwsAmplifyHostingError(
            "INVALID_AMPLIFY_BRANCH",
            "Amplify branch name must be 1-64 safe characters (letters, digits, '.', '_', '/', '-') without '..'.",
        )
    return val


def validate_aws_role_arn(raw: Any) -> str:
    """Validate an AWS IAM Role ARN (including gov/cn partitions, rejecting traversal)."""
    val = str(raw or "").strip()
    if not AWS_ROLE_ARN_RE.fullmatch(val) or ".." in val or "//" in val.split(":role/", 1)[-1]:
        raise AwsAmplifyHostingError(
            "INVALID_AWS_ROLE_ARN",
            "IAM Role ARN must match arn:aws:iam::<12-digit-account-id>:role/<role-name>.",
        )
    return val


def validate_external_id(raw: Any) -> str:
    """Validate a server-derived AWS STS ExternalId."""
    val = str(raw or "").strip()
    if not AWS_EXTERNAL_ID_RE.fullmatch(val):
        raise AwsAmplifyHostingError(
            "INVALID_EXTERNAL_ID",
            "ExternalId must be 16-128 safe STS ExternalId characters.",
        )
    return val


def validate_aws_access_key_id(raw: Any) -> str:
    """Validate an AWS IAM Access Key ID (AKIA... or ASIA...)."""
    val = str(raw or "").strip()
    if not AWS_ACCESS_KEY_ID_RE.fullmatch(val):
        raise AwsAmplifyHostingError(
            "INVALID_AWS_ACCESS_KEY_ID",
            "AWS Access Key ID must be 20 uppercase alphanumeric characters starting with AKIA or ASIA.",
        )
    return val


def validate_domain_name(raw: Any) -> str:
    """Validate a DNS domain name (e.g. ``example.com`` or ``app.example.com``)."""
    val = str(raw or "").strip().lower().rstrip(".")
    if not DOMAIN_NAME_RE.fullmatch(val):
        raise AwsAmplifyHostingError(
            "INVALID_DOMAIN_NAME",
            "Custom domain must be a valid fully qualified domain name (for example 'www.example.com').",
        )
    return val


def _extract_aws_error_parts(exc: Exception) -> tuple[str, str, int]:
    """Extract ``(error_code, message, http_status)`` from a botocore ClientError or generic exception."""
    resp = getattr(exc, "response", None)
    if isinstance(resp, Mapping):
        err = resp.get("Error") if isinstance(resp.get("Error"), Mapping) else {}
        meta = resp.get("ResponseMetadata") if isinstance(resp.get("ResponseMetadata"), Mapping) else {}
        code = str(err.get("Code") or "").strip()
        msg = str(err.get("Message") or str(exc) or "").strip()
        status = int(meta.get("HTTPStatusCode") or 502)
        return code, msg, status
    status_attr = getattr(exc, "status_code", None)
    status = int(status_attr) if isinstance(status_attr, int) else 502
    return type(exc).__name__, str(exc), status


def _translate_access_denied(lower_msg: str, region: Optional[str]) -> AwsAmplifyHostingError:
    region_label = region or "the selected region"
    if any(marker in lower_msg for marker in _SCP_MARKERS):
        return AwsAmplifyHostingError(
            "AWS_SCP_DENIED",
            (
                f"AWS Organizations Service Control Policy (SCP) denied access in {region_label}. "
                "Your AWS account appears to have a region-lock SCP enabled."
            ),
            status_code=403,
            hint=(
                "Select an AWS region allowed by your organization's Service Control Policy "
                "(for example eu-north-1, eu-west-1, or eu-central-1) and redeploy the stack in that region."
            ),
        )
    return AwsAmplifyHostingError(
        "AWS_ACCESS_DENIED",
        (
            f"Permission denied by AWS in {region_label}. Verify the IAM Role trust policy "
            "(including sts:ExternalId) or IAM permissions for amplify:GetApp, GetBranch, "
            "CreateDeployment, StartDeployment, and GetJob."
        ),
        status_code=403,
        hint="Redeploy the Automatos CloudFormation template or verify the pinned App ID and branch ARNs.",
    )


def translate_aws_error(exc: Exception, region: Optional[str] = None) -> AwsAmplifyHostingError:
    """Translate botocore/HTTP errors into safe, plain-English ``AwsAmplifyHostingError`` values."""
    if isinstance(exc, AwsAmplifyHostingError):
        return exc
    code, raw_msg, http_status = _extract_aws_error_parts(exc)
    lower_msg = raw_msg.lower()
    region_label = region or "the selected region"

    if code in {"InvalidClientTokenId", "UnrecognizedClientException", "SignatureDoesNotMatch", "InvalidSignatureException", "ExpiredToken", "ExpiredTokenException"} or http_status == 401:
        return AwsAmplifyHostingError(
            "AWS_AUTH_INVALID",
            "AWS rejected the credentials as invalid or expired. Check your IAM Role ARN or Access Key pair.",
            status_code=401,
            hint="Verify your AWS credentials or re-run the CloudFormation setup.",
        )
    if code in {"AccessDenied", "AccessDeniedException", "UnauthorizedOperation"} or http_status == 403:
        return _translate_access_denied(lower_msg, region)
    if code in {"NotFoundException", "ResourceNotFoundException"} or http_status == 404:
        return AwsAmplifyHostingError(
            "AMPLIFY_NOT_FOUND",
            f"The configured AWS Amplify app, branch, or domain was not found in {region_label}.",
            status_code=404,
            hint=f"Verify app_id, region, and preview/live branch names in {AWS_AMPLIFY_CONSOLE_URL}.",
        )
    if code in {"LimitExceededException", "TooManyRequestsException", "ThrottlingException", "Throttling"} or http_status == 429:
        return AwsAmplifyHostingError(
            "AWS_LIMIT_EXCEEDED",
            "AWS Amplify API rate limit or quota reached. Retry shortly.",
            status_code=429,
            hint="Wait a few seconds and retry, or check AWS Amplify service quotas.",
            transient=True,
        )
    if code in {"BadRequestException", "ValidationException"} or http_status == 400:
        return AwsAmplifyHostingError(
            "AWS_BAD_REQUEST",
            f"AWS Amplify rejected the request parameters in {region_label}: {scrub_aws_secret_text(raw_msg)[:200]}",
            status_code=400,
            hint="Check the configured region, app_id, and branch names.",
        )
    return AwsAmplifyHostingError(
        "AWS_API_ERROR",
        f"AWS Amplify request failed in {region_label} (HTTP {http_status}). Verify credentials and retry.",
        status_code=http_status if 400 <= http_status < 600 else 502,
        hint="Check AWS connectivity and service health, then retry.",
        transient=(http_status >= 500 or http_status == 0),
    )


def _validate_optional_plain_auth(out: Dict[str, str]) -> None:
    if out.get("role_arn"):
        out["role_arn"] = validate_aws_role_arn(out["role_arn"])
    if out.get("access_key_id"):
        out["access_key_id"] = validate_aws_access_key_id(out["access_key_id"])


def _validate_required_auth(out: Dict[str, str], min_secret_len: int) -> None:
    explicit = str(out.get("auth_mode") or "").strip().lower()
    if explicit in {"assume_role", "iam_keys"}:
        auth_mode = explicit
    elif str(out.get("role_arn") or "").strip():
        auth_mode = "assume_role"
    elif str(out.get("access_key_id") or "").strip() or str(out.get("secret_access_key") or "").strip():
        auth_mode = "iam_keys"
    else:
        raise AwsAmplifyHostingError(
            "MISSING_AWS_AUTH",
            "Provide either an IAM Role ARN (recommended) or an IAM Access Key ID and Secret Access Key.",
        )
    out["auth_mode"] = auth_mode
    if auth_mode == "assume_role":
        out["role_arn"] = validate_aws_role_arn(out.get("role_arn", ""))
        out.pop("access_key_id", None)
        out.pop("secret_access_key", None)
        return
    out["access_key_id"] = validate_aws_access_key_id(out.get("access_key_id", ""))
    secret_key = str(out.get("secret_access_key") or "").strip()
    if len(secret_key) < min_secret_len:
        raise AwsAmplifyHostingError(
            "INVALID_AWS_SECRET_KEY",
            "AWS Secret Access Key is required and appears too short.",
        )
    out["secret_access_key"] = secret_key
    out.pop("role_arn", None)


def validate_aws_amplify_setup_fields(
    cleaned: Dict[str, str],
    *,
    require_auth_material: bool = True,
    default_preview_branch: str = "preview",
    default_live_branch: str = "main",
    min_secret_len: int = 16,
) -> Dict[str, str]:
    """Pin and validate AWS Amplify Hosting coordinates & dual-auth material (PRD-327 D4)."""
    out = dict(cleaned)
    out["region"] = validate_aws_region(out.get("region", ""))
    out["app_id"] = validate_amplify_app_id(out.get("app_id", ""))
    preview_branch = validate_amplify_branch_name(out.get("preview_branch") or default_preview_branch)
    live_branch = validate_amplify_branch_name(out.get("live_branch") or default_live_branch)
    if preview_branch == live_branch:
        raise AwsAmplifyHostingError("INVALID_AMPLIFY_BRANCH", "Preview branch and live branch must be distinct.")
    out["preview_branch"] = preview_branch
    out["live_branch"] = live_branch
    if out.get("custom_domain"):
        out["custom_domain"] = validate_domain_name(out["custom_domain"])
    if require_auth_material:
        _validate_required_auth(out, min_secret_len)
    else:
        _validate_optional_plain_auth(out)
    return out


def prune_aws_amplify_credential_data(
    target: Dict[str, Any],
    incoming: Optional[Mapping[str, Any]] = None,
) -> None:
    """Strip server-managed/stale AWS Amplify auth fields during create or mode-switch update."""
    for protected_key in ("external_id", "aws_session_token"):
        target.pop(protected_key, None)
    if incoming is None:
        return
    mode = str(incoming.get("auth_mode") or "").strip().lower()
    if mode == "assume_role":
        for stale_key in ("access_key_id", "secret_access_key", "session_token"):
            target.pop(stale_key, None)
    elif mode == "iam_keys":
        target.pop("role_arn", None)


__all__ = [
    "AMPLIFY_APP_ID_RE",
    "AMPLIFY_BRANCH_RE",
    "AWS_ACCESS_KEY_ID_RE",
    "AWS_AMPLIFY_CONSOLE_URL",
    "AWS_EXTERNAL_ID_RE",
    "AWS_REGION_RE",
    "AWS_ROLE_ARN_RE",
    "AwsAmplifyHostingError",
    "DOMAIN_NAME_RE",
    "prune_aws_amplify_credential_data",
    "scrub_aws_secret_text",
    "translate_aws_error",
    "validate_amplify_app_id",
    "validate_amplify_branch_name",
    "validate_aws_access_key_id",
    "validate_aws_amplify_setup_fields",
    "validate_aws_region",
    "validate_aws_role_arn",
    "validate_domain_name",
    "validate_external_id",
]
