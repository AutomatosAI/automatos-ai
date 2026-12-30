"""PRD-326 Wave 3 (US-303): Multi-replica shared-state guardrails for HA production apps.

Detects ``replicas > 1`` on ``prod`` environments when an app or Living Spec lacks an
explicit shared-state backend (``redis`` / ``postgres``) or declares in-memory-only
deduplication/metrics. Emits structured advisories for ``VerificationScorecard`` and
``automation_blueprint@1``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence
from uuid import UUID

from sqlalchemy.orm import Session

from core.models.pdlc_apps import PdlcApp
from core.models.pdlc_environments import ENV_STATUS_ARCHIVED, PdlcAppEnvironment

ADVISORY_CODE_MULTI_REPLICA = "multi_replica_shared_state"
SHARED_STATE_BACKENDS = frozenset({
    "redis",
    "postgres",
    "postgresql",
    "mysql",
    "mariadb",
    "dynamodb",
    "memcached",
    "cockroachdb",
    "mongodb",
})
IN_MEMORY_BACKENDS = frozenset({"memory", "in_memory", "in-memory", "local", "dict", "none"})
RECOMMENDED_DEDUP_HEADERS: tuple[str, ...] = ("X-Ddef-Delivery-Id", "X-Shopify-Webhook-Id")


def _extract_state_backend(
    app: Optional[PdlcApp],
    spec_extra: Optional[Mapping[str, Any]] = None,
) -> Optional[str]:
    sources: List[Mapping[str, Any]] = []
    if isinstance(spec_extra, Mapping):
        sources.append(spec_extra)
    detected = getattr(app, "detected_config", None) if app is not None else None
    if isinstance(detected, Mapping):
        sources.append(detected)
    # Explicit in-memory deduplication/state declarations take precedence over general state_backend.
    for src in sources:
        if src.get("in_memory_dedup") is True or src.get("in_memory_state") is True:
            return "in_memory"
        for key in ("dedup_store", "dedup_backend"):
            raw = src.get(key)
            if isinstance(raw, str) and raw.strip().lower() in IN_MEMORY_BACKENDS:
                return raw.strip().lower()
    for src in sources:
        for key in ("shared_state_backend", "state_backend", "dedup_store", "dedup_backend"):
            raw = src.get(key)
            if isinstance(raw, str) and raw.strip():
                return raw.strip().lower()
    return None


def _has_declared_shared_state(
    app: Optional[PdlcApp],
    spec_extra: Optional[Mapping[str, Any]] = None,
) -> bool:
    backend = _extract_state_backend(app, spec_extra)
    if backend is None:
        return False
    if backend in IN_MEMORY_BACKENDS:
        return False
    return any(tok in backend for tok in SHARED_STATE_BACKENDS)


def build_multi_replica_advisory(
    *,
    replicas: int,
    env_name: str = "prod",
    declared_backend: Optional[str] = None,
) -> Dict[str, Any]:
    """Build the canonical ``multi_replica_shared_state`` advisory dict."""
    return {
        "code": ADVISORY_CODE_MULTI_REPLICA,
        "severity": "warning",
        "env_name": env_name,
        "replicas": int(replicas),
        "declared_state_backend": declared_backend or "in_memory_or_unspecified",
        "recommended_backends": ["redis", "postgres"],
        "recommended_dedup_headers": list(RECOMMENDED_DEDUP_HEADERS),
        "message": (
            f"Production runs {int(replicas)} replicas without a declared shared state backend "
            "(redis/postgres). In-memory deduplication or metrics will diverge across pods; "
            "back state with Redis/Postgres and rely on upstream X-Ddef-Delivery-Id / "
            "X-Shopify-Webhook-Id deduplication."
        ),
    }


def _safe_replicas(raw: Any) -> int:
    if raw is None or isinstance(raw, bool):
        return 1
    try:
        return int(raw)
    except (TypeError, ValueError):
        return 1


def evaluate_multi_replica_advisories(
    app: Optional[PdlcApp],
    envs: Sequence[PdlcAppEnvironment],
    *,
    spec_extra: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Return ``multi_replica_shared_state`` advisories for any ``prod`` env with ``replicas > 1``."""
    if _has_declared_shared_state(app, spec_extra):
        return []
    declared = _extract_state_backend(app, spec_extra)
    advisories: List[Dict[str, Any]] = []
    for env in envs:
        if str(env.env_name or "").strip().lower() != "prod":
            continue
        if str(env.status or "").strip().lower() == ENV_STATUS_ARCHIVED:
            continue
        replicas = _safe_replicas(env.replicas)
        if replicas > 1:
            advisories.append(
                build_multi_replica_advisory(
                    replicas=replicas,
                    env_name=env.env_name,
                    declared_backend=declared,
                )
            )
    return advisories


def evaluate_app_multi_replica_advisories(
    db: Session,
    workspace_id: UUID,
    app: Optional[PdlcApp],
    *,
    spec_extra: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Read-only lookup of ``prod`` environments for ``app`` and multi-replica guardrail check."""
    if app is None:
        return []
    envs = (
        db.query(PdlcAppEnvironment)
        .filter(
            PdlcAppEnvironment.workspace_id == workspace_id,
            PdlcAppEnvironment.app_id == app.id,
            PdlcAppEnvironment.env_name == "prod",
            PdlcAppEnvironment.status != ENV_STATUS_ARCHIVED,
        )
        .all()
    )
    return evaluate_multi_replica_advisories(app, envs, spec_extra=spec_extra)
