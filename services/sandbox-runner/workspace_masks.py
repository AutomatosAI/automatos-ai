"""What a workspace sandbox container may not see or change, shared by both backends.

A workspace session (``mount_workspace=True``) bind-mounts one workspace directory
at ``/workspace``. The worker keeps two pieces of its own state inside that
directory, at fixed names, and creates both before it asks for a session:

- ``.canvas/``: the Canvas session state and the Claude SDK config directory. A
  sandbox that could write there could plant SDK settings that run on the worker.
- ``.workspace_meta.json``: the worker's metadata for the workspace.

Both backends mask exactly these entries with an empty, read-only mount. Secrets
(deploy key, git identity, ``.task_env_*``) are never in the mounted directory
when a runner is configured: the worker writes them to a private directory
outside it, so they stay unreadable whenever they are written.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any, Mapping, Tuple

WORKSPACE_MOUNT_PATH = "/workspace"
MASKED_DIRS: Tuple[str, ...] = (".canvas",)
MASKED_FILES: Tuple[str, ...] = (".workspace_meta.json",)

# The spec fields that decide whether an existing container can serve a create
# request again; any difference means the old container is replaced.
_FINGERPRINT_FIELDS = (
    "workspace_id", "mount_workspace", "image_ref", "egress_mode",
    "cpu_limit", "memory_mb", "pids_limit", "ttl_seconds",
)
_FINGERPRINT_LENGTH = 40  # fits a Kubernetes label value (63 characters at most)


def is_canonical_workspace_id(value: object) -> bool:
    """Only a canonical lowercase UUID may name a workspace directory."""
    try:
        return isinstance(value, str) and str(uuid.UUID(value)) == value
    except ValueError:
        return False


def masked_dir_paths() -> Tuple[str, ...]:
    """Container paths masked with an empty read-only directory."""
    return tuple(f"{WORKSPACE_MOUNT_PATH}/{name}" for name in MASKED_DIRS)


def masked_file_paths() -> Tuple[str, ...]:
    """Container paths masked with an empty read-only file."""
    return tuple(f"{WORKSPACE_MOUNT_PATH}/{name}" for name in MASKED_FILES)


def spec_fingerprint(spec: Mapping[str, Any]) -> str:
    """A stable digest of the fields that make two session specs interchangeable."""
    picked = {field: spec.get(field) for field in _FINGERPRINT_FIELDS}
    picked["mount_workspace"] = bool(picked["mount_workspace"])
    raw = json.dumps(picked, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:_FINGERPRINT_LENGTH]
