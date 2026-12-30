"""Outbound-only signed job polling runner with identity persistence & rotation."""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

import httpx
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

from agent.config import AgentConfig
from agent.control_plane import (
    ControlPlaneClient,
    ControlPlaneError,
    PollResponse,
    RegistrationResult,
)
from agent.crypto import (
    MAX_CLOCK_SKEW_SECONDS,
    AgentKeyBundle,
    CryptoError,
    derive_control_plane_kid,
    generate_key_bundle,
    parse_envelope_timestamp,
    verify_signed_envelope,
)
from agent.identity_store import (
    PersistedIdentity,
    load_persisted_identity,
    prune_retained_x25519_keys,
    save_persisted_identity,
)
from agent.k8s_applier import JobApplyResult, JobRejectedError, K8sJobApplier
from agent.k8s_client import K8sApiError, K8sClientProtocol
from agent.replay_cache import NonceReplayCache, ReplayDetectedError
from agent.sealed_box import decode_b64

logger = logging.getLogger(__name__)
MIN_EFFECTIVE_REPLAY_TTL_SECONDS = 360.0
MAX_PENDING_TERMINAL_REPORTS = 64
TERMINAL_REPORT_STATUSES = frozenset({"succeeded", "failed", "rolled_back"})


@dataclass(frozen=True)
class _PendingReport:
    job_id: str
    status: str
    summary: dict[str, Any]


def _is_transient_report_error(exc: Exception) -> bool:
    if isinstance(exc, httpx.HTTPError):
        return True
    if isinstance(exc, ControlPlaneError):
        return exc.status_code is None or exc.status_code >= 500
    return False


class ClusterAgentRunner:
    """Coordinates outbound registration, identity persistence, polling, apply, and reporting."""

    def __init__(
        self,
        config: AgentConfig,
        control_plane: ControlPlaneClient,
        k8s_client: K8sClientProtocol,
        *,
        key_bundle: Optional[AgentKeyBundle] = None,
        replay_cache: Optional[NonceReplayCache] = None,
        trusted_ed25519_keys: Optional[Mapping[str, str]] = None,
        trusted_hmac_keys: Optional[Mapping[str, bytes | str]] = None,
        clock_epoch: Callable[[], float] = time.time,
        persist_sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._config = config
        self._control_plane = control_plane
        self._k8s = k8s_client
        self._key_bundle = key_bundle or generate_key_bundle()
        self._replay_cache = replay_cache or NonceReplayCache(config.replay_cache_ttl_seconds)
        self._trusted_ed25519_keys: dict[str, str] = dict(trusted_ed25519_keys or {})
        self._trusted_hmac_keys: dict[str, bytes | str] = dict(trusted_hmac_keys or {})
        self._clock_epoch = clock_epoch
        self._persist_sleep = persist_sleep_fn
        self._cluster_id: Optional[str] = None
        self._poll_credential: Optional[str] = None
        self._poll_credential_expires_at: Optional[str] = None
        self._control_plane_pub_key: Optional[str] = config.control_plane_public_key_ed25519
        self._control_plane_kid: Optional[str] = (
            derive_control_plane_kid(config.control_plane_public_key_ed25519)
            if config.control_plane_public_key_ed25519
            else None
        )
        self._retained_x25519_keys: dict[str, dict[str, Any]] = {}
        self._pending_reports: deque[_PendingReport] = deque(maxlen=MAX_PENDING_TERMINAL_REPORTS)
        self._applier = K8sJobApplier(
            config,
            k8s_client,
            {self._key_bundle.key_id: self._key_bundle.x25519_private}
            if self._key_bundle.key_id
            else {},
        )

    @property
    def cluster_id(self) -> Optional[str]:
        return self._cluster_id

    @property
    def key_bundle(self) -> AgentKeyBundle:
        return self._key_bundle

    @property
    def pending_report_count(self) -> int:
        return len(self._pending_reports)

    def _register_control_plane_key(self, cp_pub: Optional[str], cp_kid: Optional[str]) -> None:
        if not cp_pub:
            return
        resolved_kid = cp_kid or derive_control_plane_kid(cp_pub)
        self._control_plane_pub_key = cp_pub
        self._control_plane_kid = resolved_kid
        self._trusted_ed25519_keys[resolved_kid] = cp_pub

    def _restore_retained_x25519_keys(self, entries: Mapping[str, Mapping[str, Any]]) -> None:
        pruned = prune_retained_x25519_keys(entries, now=self._clock_epoch())
        self._retained_x25519_keys = pruned
        for kid, meta in pruned.items():
            x_priv = X25519PrivateKey.from_private_bytes(decode_b64(meta["private_key_b64"]))
            self._applier.register_x25519_key(kid, x_priv)

    def _persist_identity(self) -> None:
        if not self._cluster_id or not self._poll_credential or not self._key_bundle.key_id:
            return
        now = self._clock_epoch()
        self._retained_x25519_keys = prune_retained_x25519_keys(
            self._retained_x25519_keys, now=now
        )
        save_persisted_identity(
            self._k8s,
            namespace=self._config.agent_namespace,
            secret_name=self._config.identity_secret_name,
            identity=PersistedIdentity(
                cluster_id=self._cluster_id,
                key_id=self._key_bundle.key_id,
                poll_credential=self._poll_credential,
                poll_credential_expires_at=self._poll_credential_expires_at,
                ed25519_private_key_b64=self._key_bundle.ed25519_private_b64(),
                x25519_private_key_b64=self._key_bundle.x25519_private_b64(),
                control_plane_public_key_ed25519=self._control_plane_pub_key,
                control_plane_kid=self._control_plane_kid,
                retained_x25519_keys=self._retained_x25519_keys,
            ),
            sleep_fn=self._persist_sleep,
            now=now,
        )

    def bootstrap_or_load_identity(self, bootstrap_token: Optional[str] = None) -> str:
        """Load persisted identity on restart, or register once with single-use bootstrap token."""
        loaded = load_persisted_identity(
            self._k8s,
            namespace=self._config.agent_namespace,
            secret_name=self._config.identity_secret_name,
            now=self._clock_epoch(),
        )
        if loaded is not None:
            self._cluster_id = loaded.cluster_id
            self._poll_credential = loaded.poll_credential
            self._poll_credential_expires_at = loaded.poll_credential_expires_at
            self._key_bundle = AgentKeyBundle.from_private_b64(
                loaded.ed25519_private_key_b64,
                loaded.x25519_private_key_b64,
                key_id=loaded.key_id,
            )
            self._applier.register_x25519_key(loaded.key_id, self._key_bundle.x25519_private)
            self._restore_retained_x25519_keys(loaded.retained_x25519_keys)
            cp_pub = loaded.control_plane_public_key_ed25519 or self._config.control_plane_public_key_ed25519
            self._register_control_plane_key(cp_pub, loaded.control_plane_kid)
            logger.info("Restored persisted cluster identity cluster_id=%s kid=%s", loaded.cluster_id, loaded.key_id)
            return loaded.cluster_id
        return self.register(bootstrap_token=bootstrap_token).cluster_id

    def register(self, bootstrap_token: Optional[str] = None) -> RegistrationResult:
        """Register with control plane using single-use bootstrap token and persist identity."""
        token = bootstrap_token or self._config.bootstrap_token
        if not token:
            raise ValueError("bootstrap_token is required for initial registration")
        reg = self._control_plane.register(
            bootstrap_token=token,
            key_bundle=self._key_bundle,
            agent_version=self._config.agent_version,
        )
        self._cluster_id = reg.cluster_id
        self._poll_credential = reg.poll_credential
        self._poll_credential_expires_at = reg.poll_credential_expires_at
        self._key_bundle = AgentKeyBundle(
            ed25519_private=self._key_bundle.ed25519_private,
            x25519_private=self._key_bundle.x25519_private,
            key_id=reg.key_id,
        )
        self._applier.register_x25519_key(reg.key_id, self._key_bundle.x25519_private)
        cp_pub = reg.control_plane_public_key_ed25519 or self._config.control_plane_public_key_ed25519
        self._register_control_plane_key(cp_pub, reg.control_plane_kid)
        if self._config.control_plane_hmac_key:
            self._trusted_hmac_keys[reg.key_id] = self._config.control_plane_hmac_key
        self._persist_identity()
        logger.info("Registered cluster agent cluster_id=%s kid=%s", reg.cluster_id, reg.key_id)
        return reg

    def rotate_keys(self) -> str:
        """Rotate Ed25519/X25519 keys, retain previous X25519 key for TTL, and persist identity."""
        if not self._cluster_id or not self._poll_credential:
            raise RuntimeError("Agent must be registered before rotating keys")
        prev_bundle = self._key_bundle
        new_bundle = generate_key_bundle()
        resp = self._control_plane.rotate_keys(
            cluster_id=self._cluster_id,
            poll_credential=self._poll_credential,
            current_ed25519_private=prev_bundle.ed25519_private,
            new_bundle=new_bundle,
        )
        new_kid = str(resp.get("key_id") or "")
        if prev_bundle.key_id:
            self._retained_x25519_keys[prev_bundle.key_id] = {
                "private_key_b64": prev_bundle.x25519_private_b64(),
                "retained_at": self._clock_epoch(),
            }
        if resp.get("poll_credential"):
            self._poll_credential = str(resp["poll_credential"])
        if resp.get("poll_credential_expires_at"):
            self._poll_credential_expires_at = str(resp["poll_credential_expires_at"])
        self._key_bundle = AgentKeyBundle(
            ed25519_private=new_bundle.ed25519_private,
            x25519_private=new_bundle.x25519_private,
            key_id=new_kid or None,
        )
        if new_kid:
            self._applier.register_x25519_key(new_kid, new_bundle.x25519_private)
        self._persist_identity()
        return new_kid

    def _safe_report(
        self,
        job_id: str,
        status: str,
        summary: Mapping[str, Any],
        *,
        enqueue_on_transient: bool = True,
    ) -> bool:
        if not self._cluster_id or not self._poll_credential or not job_id:
            return True
        try:
            self._control_plane.report_job(
                cluster_id=self._cluster_id,
                job_id=job_id,
                poll_credential=self._poll_credential,
                ed25519_private=self._key_bundle.ed25519_private,
                status=status,
                summary=summary,
            )
            return True
        except (ControlPlaneError, httpx.HTTPError) as exc:
            logger.warning("Failed to report status=%s for job_id=%s: %s", status, job_id, exc)
            if enqueue_on_transient and status in TERMINAL_REPORT_STATUSES and _is_transient_report_error(exc):
                self._pending_reports.append(_PendingReport(job_id, status, dict(summary)))
            return False

    def _flush_pending_reports(self) -> None:
        if not self._pending_reports:
            return
        retry_later: list[_PendingReport] = []
        while self._pending_reports:
            item = self._pending_reports.popleft()
            try:
                self._control_plane.report_job(
                    cluster_id=str(self._cluster_id),
                    job_id=item.job_id,
                    poll_credential=str(self._poll_credential),
                    ed25519_private=self._key_bundle.ed25519_private,
                    status=item.status,
                    summary=item.summary,
                )
            except (ControlPlaneError, httpx.HTTPError) as exc:
                if _is_transient_report_error(exc):
                    retry_later.append(item)
                else:
                    logger.warning("Dropping permanent report failure for job_id=%s: %s", item.job_id, exc)
        for item in retry_later:
            self._pending_reports.append(item)

    def _replay_ttl_for_envelope(self, verified: Mapping[str, Any]) -> float:
        expires_ts = parse_envelope_timestamp(verified["expires_at"], "expires_at")
        remaining = max(0.0, expires_ts - self._clock_epoch())
        return max(
            float(self._config.replay_cache_ttl_seconds),
            remaining + float(MAX_CLOCK_SKEW_SECONDS),
            MIN_EFFECTIVE_REPLAY_TTL_SECONDS,
        )

    def process_envelope(self, envelope: Mapping[str, Any]) -> JobApplyResult:
        """Verify, deduplicate, execute, and report one signed job envelope."""
        job_id = str(envelope.get("job_id") or "").strip()
        try:
            verified = verify_signed_envelope(
                envelope,
                trusted_ed25519_keys=self._trusted_ed25519_keys,
                trusted_hmac_keys=self._trusted_hmac_keys,
            )
            self._replay_cache.require_fresh(
                str(verified["nonce"]),
                ttl_seconds=self._replay_ttl_for_envelope(verified),
            )
            self._safe_report(job_id, "running", {"job_type": verified["job_type"]})
            result = self._applier.apply_job(
                verified,
                on_progress=lambda st, info: self._safe_report(job_id, st, info),
            )
            self._safe_report(job_id, result.status, result.summary)
            return result
        except (CryptoError, ReplayDetectedError, JobRejectedError, K8sApiError, httpx.HTTPError) as exc:
            logger.warning("Job %s rejected or failed: %s", job_id, exc)
            failure = JobApplyResult(status="failed", summary={"error": str(exc)})
            self._safe_report(job_id, failure.status, failure.summary)
            return failure

    def poll_once(self, *, max_jobs: int = 1) -> list[JobApplyResult]:
        """Flush pending reports, poll outbound (default max_jobs=1), and process jobs."""
        if not self._cluster_id or not self._poll_credential:
            raise RuntimeError("Agent must be registered before polling")
        self._flush_pending_reports()
        response = self._control_plane.poll(
            cluster_id=self._cluster_id,
            poll_credential=self._poll_credential,
            ed25519_private=self._key_bundle.ed25519_private,
            max_jobs=max_jobs,
        )
        if response.rotated_poll_credential:
            self._poll_credential = response.rotated_poll_credential
            if response.poll_credential_expires_at:
                self._poll_credential_expires_at = response.poll_credential_expires_at
            self._persist_identity()
        if response.rotate_keys_requested:
            self.rotate_keys()
        results: list[JobApplyResult] = []
        for job in response.jobs:
            envelope = job.get("signed_envelope", job) if isinstance(job, Mapping) else job
            results.append(self.process_envelope(envelope))
        return results

    def run_forever(self, stop_event: threading.Event) -> None:
        """Continuously poll outbound until stop_event is set (zero inbound sockets)."""
        while not stop_event.is_set():
            try:
                self.poll_once()
            except (ControlPlaneError, httpx.HTTPError) as exc:
                logger.warning("Control-plane poll cycle failed: %s", exc)
            stop_event.wait(self._config.poll_interval_seconds)


__all__ = [
    "ClusterAgentRunner",
    "ControlPlaneClient",
    "ControlPlaneError",
    "PollResponse",
    "RegistrationResult",
]
