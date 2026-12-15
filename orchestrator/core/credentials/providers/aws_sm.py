"""PRD-309 Wave 1: AWS Secrets Manager external secret source provider.

Uses STS ``AssumeRole`` with mandatory ``ExternalId = str(workspace_id)`` (confused-deputy defense)
on multi-person installs, or Pod Identity on single-operator local installs. Never uses static AKIA keys.
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Any, Dict

from core.credentials.external_sources import (
    ExternalSourceValidationError,
    map_remote_secret_to_fields,
)

logger = logging.getLogger(__name__)


def _workspace_session_name(workspace_id: Any) -> str:
    try:
        hex_id = uuid.UUID(str(workspace_id)).hex[:16]
    except ValueError:
        hex_id = str(workspace_id).replace("-", "")[:16] or "workspace"
    return f"automatos-ws-{hex_id}"


def _build_sm_client(cfg: Dict[str, Any], *, workspace_id: Any):
    import boto3
    from botocore.config import Config as BotoConfig

    region = cfg["region"]
    role_arn = cfg.get("role_arn")
    boto_cfg = BotoConfig(connect_timeout=5, read_timeout=10, retries={"max_attempts": 2})

    if role_arn:
        sts = boto3.client("sts", region_name=region, config=boto_cfg)
        assumed = sts.assume_role(
            RoleArn=role_arn,
            RoleSessionName=_workspace_session_name(workspace_id),
            ExternalId=str(workspace_id),
            DurationSeconds=900,
        )
        creds = assumed["Credentials"]
        return boto3.client(
            "secretsmanager",
            region_name=region,
            aws_access_key_id=creds["AccessKeyId"],
            aws_secret_access_key=creds["SecretAccessKey"],
            aws_session_token=creds["SessionToken"],
            config=boto_cfg,
        )

    return boto3.client("secretsmanager", region_name=region, config=boto_cfg)


def fetch_aws_secret_sync(
    cfg: Dict[str, Any],
    schema_definition: Any,
    *,
    workspace_id: Any,
) -> Dict[str, Any]:
    """Fetch a secret from AWS Secrets Manager synchronously."""
    client = _build_sm_client(cfg, workspace_id=workspace_id)
    params: Dict[str, Any] = {"SecretId": cfg["secret_arn"]}
    if cfg.get("version_stage"):
        params["VersionStage"] = cfg["version_stage"]
    response = client.get_secret_value(**params)
    raw_secret = response.get("SecretString")
    if raw_secret is None:
        raise ExternalSourceValidationError(
            "AWS Secrets Manager secret has no SecretString payload (binary secrets are unsupported)"
        )
    return map_remote_secret_to_fields(str(raw_secret), cfg, schema_definition)


async def fetch_aws_secret_async(
    cfg: Dict[str, Any],
    schema_definition: Any,
    *,
    workspace_id: Any,
) -> Dict[str, Any]:
    """Run AWS Secrets Manager fetch off the event loop."""
    return await asyncio.to_thread(fetch_aws_secret_sync, cfg, schema_definition, workspace_id=workspace_id)
