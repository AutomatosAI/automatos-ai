"""PRD-326 Wave 1 (US-102): Plain-English readiness diagnostics translator.

Translates internal ``verify_releasable_readiness`` reasons and missing-field codes
into non-technical ``human_checks`` entries with actionable setup card hints.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

_RULES: Tuple[Tuple[Tuple[str, ...], str, str, str, str, str], ...] = (
    (
        ("checkable",),
        "baseline_required",
        "Run your first automated check",
        "Before releasing, Automatos needs one green test check on your main branch so it knows your app builds cleanly.",
        "run_baseline",
        "pdlc_baseline",
    ),
    (
        ("image_repository", "ghcr"),
        "container_registry_missing",
        "Connect your container registry (GHCR)",
        "Set your app's container image repository (for example ghcr.io/your-org/your-app) so builds produce signed, immutable images.",
        "configure_registry",
        "gitops_pr",
    ),
    (
        ("provenance", "cosign"),
        "build_provenance_missing",
        "Enable signed build provenance",
        "Enable GitHub Build Provenance Attestations (or provide a Cosign public key) so only verified builds can deploy.",
        "configure_provenance",
        "gitops_pr",
    ),
    (
        ("gitops", "secret_sync"),
        "gitops_bridge_missing",
        "Connect your GitOps deployment repository",
        "Point this app at your GitOps repository (watched by ArgoCD or Flux) with External Secrets or Sealed Secrets enabled.",
        "setup_card",
        "gitops_pr",
    ),
    (
        ("cluster_agent", "cluster_slug"),
        "cluster_agent_offline",
        "Connect your private Kubernetes cluster agent",
        "Install the outbound Automatos Cluster Agent in your cluster using Helm so deployments stream live with zero open firewall ports.",
        "setup_card",
        "cluster_agent",
    ),
    (
        ("release_executor", "executor", "release_digest_field"),
        "deploy_bridge_missing",
        "Choose how to deploy this app",
        "Pick a deployment bridge — GitOps Pull Request (recommended for ArgoCD/Flux), Cluster Agent, or a custom Release Executor.",
        "setup_card",
        "gitops_pr",
    ),
)


def _check_entry(
    code: str, title: str, plain_english: str, action_kind: str, setup_card_hint: str,
) -> Dict[str, str]:
    return {
        "code": code,
        "title": title,
        "plain_english": plain_english,
        "action_kind": action_kind,
        "setup_card_hint": setup_card_hint,
    }


def _classify_reason(reason: str) -> Dict[str, str]:
    lower = reason.lower()
    for needles, code, title, plain_english, action_kind, hint in _RULES:
        if any(needle in lower for needle in needles):
            return _check_entry(code, title, plain_english, action_kind, hint)
    return _check_entry("setup_check_required", "Complete release setup", reason, "configure_app", "pdlc_environments")


def translate_readiness_reasons(reasons: Sequence[str]) -> List[Dict[str, str]]:
    """Translate a sequence of internal readiness reasons into deduplicated ``human_checks``."""
    checks: List[Dict[str, str]] = []
    seen: set[str] = set()
    for reason in reasons:
        item = _classify_reason(str(reason))
        if item["code"] not in seen:
            seen.add(item["code"])
            checks.append(item)
    return checks


def build_app_human_checks(
    *,
    level: str,
    deploy_bridge_mode: str,
    image_repository: str | None,
    has_environments: bool,
    bridge_configured: bool,
) -> List[Dict[str, Any]]:
    """Compute a read-only plain-English missing-setup checklist for ``platform_pdlc_get_app``."""
    reasons: List[str] = []
    if level == "connected":
        reasons.append("App must reach at least 'checkable' level before verifying releasable status.")
    if not (image_repository or "").strip():
        reasons.append("Missing container image_repository for signed GHCR builds.")
    if not has_environments:
        reasons.append("No environments configured yet; apply the 3-stage dev/stg/prod preset.")
    if not bridge_configured:
        if deploy_bridge_mode == "gitops_pr":
            reasons.append("GitOps repository is not configured for gitops_pr deploy bridge.")
        elif deploy_bridge_mode == "cluster_agent":
            reasons.append("No online cluster_agent is linked for cluster_agent deploy bridge.")
        else:
            reasons.append("Missing release_executor_name configuration.")
    return translate_readiness_reasons(reasons)
