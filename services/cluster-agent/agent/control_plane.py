"""Strictly outbound HTTPS client for the Automatos Cluster Agent Control Plane."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

import httpx
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from agent.config import AgentConfig
from agent.crypto import AgentKeyBundle, derive_control_plane_kid, sign_pop_request


class ControlPlaneError(RuntimeError):
    """Raised when an outbound control-plane API request fails."""

    def __init__(self, message: str, *, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class RegistrationResult:
    """Cluster registration response returned after single-use bootstrap exchange."""

    cluster_id: str
    key_id: str
    poll_credential: str
    poll_credential_expires_at: Optional[str]
    allowed_namespaces: tuple[str, ...]
    managed_secret_names: tuple[str, ...]
    control_plane_public_key_ed25519: Optional[str] = None
    control_plane_kid: Optional[str] = None


@dataclass(frozen=True)
class PollResponse:
    """Signed job batch and optional rotated poll credential from /poll."""

    jobs: tuple[dict[str, Any], ...]
    rotated_poll_credential: Optional[str] = None
    poll_credential_expires_at: Optional[str] = None
    rotate_keys_requested: bool = False


def _encode_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


class ControlPlaneClient:
    """Strictly outbound HTTPS client with Ed25519 PoP request signing."""

    def __init__(
        self,
        config: AgentConfig,
        *,
        transport: Optional[httpx.BaseTransport] = None,
        clock_epoch: Optional[Callable[[], int]] = None,
    ) -> None:
        self._base_url = config.control_plane_url.rstrip("/")
        verify: str | bool = config.ca_bundle_path or True
        self._client = httpx.Client(
            base_url=self._base_url,
            verify=verify,
            timeout=config.http_timeout_seconds,
            transport=transport,
        )
        self._clock_epoch = clock_epoch

    def close(self) -> None:
        """Close the outbound HTTP client."""
        self._client.close()

    def _signed_post(
        self,
        path: str,
        payload: Mapping[str, Any],
        *,
        bearer: str,
        signer: Ed25519PrivateKey,
    ) -> dict[str, Any]:
        body = _encode_json_bytes(payload)
        timestamp = self._clock_epoch() if self._clock_epoch is not None else None
        pop_headers = sign_pop_request(signer, "POST", path, body, timestamp=timestamp)
        headers = {
            "Authorization": f"Bearer {bearer}",
            "Content-Type": "application/json",
            **pop_headers,
        }
        resp = self._client.post(path, content=body, headers=headers)
        if resp.status_code >= 400:
            raise ControlPlaneError(
                f"POST {path} failed with HTTP {resp.status_code}",
                status_code=resp.status_code,
            )
        return resp.json() if resp.content else {}

    def register(
        self,
        *,
        bootstrap_token: str,
        key_bundle: AgentKeyBundle,
        agent_version: str,
    ) -> RegistrationResult:
        """Exchange single-use bootstrap token for cluster identity & poll credential."""
        path = "/api/v1/pdlc/clusters/register"
        body = _encode_json_bytes({
            "bootstrap_token": bootstrap_token,
            "agent_public_key_ed25519": key_bundle.ed25519_public_b64(),
            "secret_encryption_public_key_x25519": key_bundle.x25519_public_b64(),
            "agent_version": agent_version,
        })
        resp = self._client.post(
            path, content=body, headers={"Content-Type": "application/json"}
        )
        if resp.status_code >= 400:
            raise ControlPlaneError(
                f"Registration failed with HTTP {resp.status_code}",
                status_code=resp.status_code,
            )
        data = resp.json()
        cluster = data.get("cluster") if isinstance(data.get("cluster"), Mapping) else {}
        allowed_ns = data.get("allowed_namespaces") or cluster.get("allowed_namespaces") or ()
        managed_sec = data.get("managed_secret_names") or cluster.get("managed_secret_names") or ()
        cp_pub = data.get("control_plane_public_key_ed25519")
        cp_kid = data.get("control_plane_kid") or (
            derive_control_plane_kid(cp_pub) if cp_pub else None
        )
        return RegistrationResult(
            cluster_id=str(data["cluster_id"]),
            key_id=str(data["key_id"]),
            poll_credential=str(data["poll_credential"]),
            poll_credential_expires_at=data.get("poll_credential_expires_at"),
            allowed_namespaces=tuple(allowed_ns),
            managed_secret_names=tuple(managed_sec),
            control_plane_public_key_ed25519=cp_pub,
            control_plane_kid=cp_kid,
        )

    def poll(
        self,
        *,
        cluster_id: str,
        poll_credential: str,
        ed25519_private: Ed25519PrivateKey,
        max_jobs: int = 1,
    ) -> PollResponse:
        """Poll for queued signed jobs over PoP-authenticated outbound POST."""
        path = f"/api/v1/pdlc/clusters/{cluster_id}/poll"
        body = {"max_jobs": max(1, int(max_jobs))}
        data = self._signed_post(path, body, bearer=poll_credential, signer=ed25519_private)
        expires_at = (
            data.get("poll_credential_expires_at")
            or data.get("rotated_poll_credential_expires_at")
        )
        return PollResponse(
            jobs=tuple(data.get("jobs") or ()),
            rotated_poll_credential=data.get("rotated_poll_credential"),
            poll_credential_expires_at=expires_at,
            rotate_keys_requested=bool(data.get("rotate_keys_requested")),
        )

    def report_job(
        self,
        *,
        cluster_id: str,
        job_id: str,
        poll_credential: str,
        ed25519_private: Ed25519PrivateKey,
        status: str,
        summary: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Report job progress or completion via PoP-authenticated outbound POST."""
        path = f"/api/v1/pdlc/clusters/{cluster_id}/jobs/{job_id}/report"
        return self._signed_post(
            path,
            {"status": status, "result_summary": dict(summary)},
            bearer=poll_credential,
            signer=ed25519_private,
        )

    def rotate_keys(
        self,
        *,
        cluster_id: str,
        poll_credential: str,
        current_ed25519_private: Ed25519PrivateKey,
        new_bundle: AgentKeyBundle,
    ) -> dict[str, Any]:
        """Rotate Ed25519 and X25519 keys via PoP-authenticated outbound POST."""
        path = f"/api/v1/pdlc/clusters/{cluster_id}/rotate-keys"
        return self._signed_post(
            path,
            {
                "agent_public_key_ed25519": new_bundle.ed25519_public_b64(),
                "secret_encryption_public_key_x25519": new_bundle.x25519_public_b64(),
            },
            bearer=poll_credential,
            signer=current_ed25519_private,
        )
