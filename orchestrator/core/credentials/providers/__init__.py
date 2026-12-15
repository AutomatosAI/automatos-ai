"""PRD-309 Wave 1: Pluggable External Secret Source providers (AWS Secrets Manager & Azure Key Vault)."""
from __future__ import annotations

from typing import Any, Dict

from core.credentials.external_sources import (
    ExternalSourceValidationError,
    SOURCE_AWS_SM,
    SOURCE_AZURE_KV,
    validate_external_source_config,
)
from core.credentials.providers.aws_sm import fetch_aws_secret_async, fetch_aws_secret_sync
from core.credentials.providers.azure_kv import fetch_azure_secret_async, fetch_azure_secret_sync


def resolve_external_sync(
    *,
    source_kind: str,
    external_source_config: Dict[str, Any],
    schema_definition: Any,
    workspace_id: Any,
) -> Dict[str, Any]:
    """Re-validate policy + fetch external secret synchronously (zero secrets persisted)."""
    cfg = validate_external_source_config(
        source_kind, external_source_config, schema_definition, workspace_id=workspace_id
    )
    if source_kind == SOURCE_AWS_SM:
        return fetch_aws_secret_sync(cfg, schema_definition, workspace_id=workspace_id)
    if source_kind == SOURCE_AZURE_KV:
        return fetch_azure_secret_sync(cfg, schema_definition)
    raise ExternalSourceValidationError(f"Unsupported external source_kind: {source_kind!r}")


async def resolve_external_async(
    *,
    source_kind: str,
    external_source_config: Dict[str, Any],
    schema_definition: Any,
    workspace_id: Any,
) -> Dict[str, Any]:
    """Re-validate policy + fetch external secret asynchronously (zero secrets persisted)."""
    cfg = validate_external_source_config(
        source_kind, external_source_config, schema_definition, workspace_id=workspace_id
    )
    if source_kind == SOURCE_AWS_SM:
        return await fetch_aws_secret_async(cfg, schema_definition, workspace_id=workspace_id)
    if source_kind == SOURCE_AZURE_KV:
        return await fetch_azure_secret_async(cfg, schema_definition)
    raise ExternalSourceValidationError(f"Unsupported external source_kind: {source_kind!r}")
