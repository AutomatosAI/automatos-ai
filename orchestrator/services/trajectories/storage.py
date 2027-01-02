"""PRD-328 D2 / US-103: Workspace-scoped ATIF v2.0 trajectory & blob storage.

Uses ``core.storage`` (MinIO locally / S3 hosted) under the workspace's own
prefix ``workspaces/{workspace_id}/trajectories/...`` so whole-workspace GDPR
purges (``services.workspace_purge_stores.s3_purge_targets``) automatically
erase all trajectory files and blobs. When object storage is unconfigured,
large tool outputs (> 16 KiB) fall back cleanly to bounded inline truncation.
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass

from botocore.exceptions import BotoCoreError, ClientError
from core.storage import StorageNotConfigured
from typing import List, Optional, Tuple
from uuid import UUID

from services.trajectories.atif_v2 import MediaSource, OutputContentPart, SHA256_URN_RE
from services.trajectories.redaction import scrub_text_bounded

logger = logging.getLogger(__name__)

BLOB_OFFLOAD_THRESHOLD_BYTES = 16 * 1024
MAX_SINGLE_BLOB_BYTES = 2 * 1024 * 1024
INLINE_PREVIEW_BYTES = 512
INLINE_FALLBACK_MAX_BYTES = 256 * 1024


def validate_sha256_urn(digest: str) -> str:
    """Strictly validate ``urn:sha256:<64-lowercase-hex>`` to block S3 key traversal."""
    cleaned = (digest or "").strip()
    if not SHA256_URN_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid ATIF SHA-256 URN digest: {digest!r}")
    return cleaned


def trajectory_object_key(workspace_id: UUID, record_id: UUID) -> str:
    return f"workspaces/{workspace_id}/trajectories/{record_id}/trajectory.atif.jsonl"


def blob_object_key(workspace_id: UUID, digest_urn: str) -> str:
    valid = validate_sha256_urn(digest_urn)
    hex_digest = valid.split(":", 2)[2]
    return f"workspaces/{workspace_id}/trajectories/blobs/sha256/{hex_digest}"


def _documents_bucket() -> str:
    from config import config

    return str(getattr(config, "S3_DOCUMENTS_BUCKET", None) or "automatos-documents")


def storage_configured() -> bool:
    try:
        from core.storage import is_storage_configured

        return bool(is_storage_configured())
    except (BotoCoreError, ClientError, StorageNotConfigured, OSError, RuntimeError, ValueError):
        return False


def put_trajectory_jsonl(workspace_id: UUID, record_id: UUID, jsonl_text: str) -> Optional[str]:
    """Upload a redacted `.atif.jsonl` document to workspace object storage."""
    if not storage_configured():
        return None
    from core.storage import ensure_bucket, get_s3_client

    bucket = _documents_bucket()
    key = trajectory_object_key(workspace_id, record_id)
    try:
        ensure_bucket(bucket)
        get_s3_client().put_object(
            Bucket=bucket,
            Key=key,
            Body=jsonl_text.encode("utf-8"),
            ContentType="application/x-ndjson",
        )
        return key
    except (BotoCoreError, ClientError, StorageNotConfigured, OSError, RuntimeError, ValueError) as exc:
        logger.warning("Failed to upload trajectory object %s: %s", key, exc)
        return None


def get_trajectory_jsonl(storage_key: str) -> Optional[str]:
    if not storage_key or not storage_configured():
        return None
    from core.storage import get_s3_client

    bucket = _documents_bucket()
    try:
        resp = get_s3_client().get_object(Bucket=bucket, Key=storage_key)
        return resp["Body"].read().decode("utf-8")
    except (BotoCoreError, ClientError, StorageNotConfigured, OSError, RuntimeError, ValueError) as exc:
        logger.warning("Failed to read trajectory object %s: %s", storage_key, exc)
        return None


def delete_object_if_exists(key: str) -> bool:
    if not key or not storage_configured():
        return False
    from core.storage import get_s3_client

    bucket = _documents_bucket()
    try:
        get_s3_client().delete_object(Bucket=bucket, Key=key)
        return True
    except (BotoCoreError, ClientError, StorageNotConfigured, OSError, RuntimeError, ValueError) as exc:
        logger.warning("Failed to delete trajectory object %s: %s", key, exc)
        return False


def blob_exists_in_workspace(workspace_id: UUID, digest_urn: str) -> bool:
    if not storage_configured():
        return False
    from core.storage import get_s3_client

    key = blob_object_key(workspace_id, digest_urn)
    bucket = _documents_bucket()
    try:
        get_s3_client().head_object(Bucket=bucket, Key=key)
        return True
    except (BotoCoreError, ClientError, StorageNotConfigured, OSError, RuntimeError, ValueError):
        return False


@dataclass
class BlobOffloadTracker:
    """Tracks offloaded blobs and inline truncations during one export/consolidation."""

    workspace_id: UUID
    redact_pii: bool = True
    offload_enabled: bool = True
    offloaded_digests: List[str] = None  # type: ignore[assignment]
    truncated_count: int = 0

    def __post_init__(self) -> None:
        if self.offloaded_digests is None:
            self.offloaded_digests = []

    def process_text_output(
        self,
        raw_text: str,
        *,
        filename: str = "output.log",
        media_type: str = "text/plain",
    ) -> Tuple[List[OutputContentPart], bool]:
        """Scrub ``raw_text`` and offload (>16 KiB) to workspace S3/MinIO or truncate inline."""
        scrubbed = scrub_text_bounded(raw_text, redact_pii=self.redact_pii)
        encoded = scrubbed.encode("utf-8")
        if len(encoded) <= BLOB_OFFLOAD_THRESHOLD_BYTES:
            return [OutputContentPart(type="text", text=scrubbed)], False

        # Bound maximum single blob payload to 2 MiB
        capped_bytes = encoded[:MAX_SINGLE_BLOB_BYTES]
        was_capped = len(encoded) > MAX_SINGLE_BLOB_BYTES
        if self.offload_enabled and storage_configured():
            hex_digest = hashlib.sha256(capped_bytes).hexdigest()
            digest_urn = f"urn:sha256:{hex_digest}"
            key = blob_object_key(self.workspace_id, digest_urn)
            try:
                from core.storage import ensure_bucket, get_s3_client

                bucket = _documents_bucket()
                ensure_bucket(bucket)
                get_s3_client().put_object(
                    Bucket=bucket,
                    Key=key,
                    Body=capped_bytes,
                    ContentType=media_type,
                )
                if digest_urn not in self.offloaded_digests:
                    self.offloaded_digests.append(digest_urn)
                preview = capped_bytes[:INLINE_PREVIEW_BYTES].decode("utf-8", errors="ignore")
                suffix = "\n... [offloaded to blobs/sha256; capped at 2 MiB]" if was_capped else "\n... [offloaded to blobs/sha256]"
                return [
                    OutputContentPart(type="text", text=preview + suffix),
                    OutputContentPart(
                        type="document",
                        source=MediaSource(
                            digest=digest_urn,
                            uri=f"blobs/sha256/{hex_digest}",
                            media_type=media_type,
                            size_bytes=len(capped_bytes),
                            filename=filename,
                        ),
                    ),
                ], True
            except (BotoCoreError, ClientError, StorageNotConfigured, OSError, RuntimeError, ValueError) as exc:
                logger.warning("Blob offload failed, falling back to inline truncation: %s", exc)

        # Storage-less local fallback: truncate cleanly to <= 16 KiB inline
        self.truncated_count += 1
        truncated_text = encoded[: BLOB_OFFLOAD_THRESHOLD_BYTES - 64].decode("utf-8", errors="ignore")
        return [
            OutputContentPart(
                type="text",
                text=truncated_text + "\n... [truncated: true]",
            )
        ], True
