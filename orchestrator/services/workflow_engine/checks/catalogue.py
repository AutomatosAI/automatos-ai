"""Every check that each workspace has, by the name a file uses. A workspace's own API packs add more: ``here``."""
from __future__ import annotations

from types import MappingProxyType
from typing import Dict, Mapping

from services.workflow_engine.checks import changes, github, github_review, gitlab_review, pdlc, tickets
from services.workflow_engine.checks.base import Check

_CHECKS: Dict[str, Check] = {
    "app.alert-rules-check": pdlc.APP_ALERT_RULES_CHECK,
    "app.check": pdlc.APP_CHECK,
    "app.container-build": pdlc.APP_CONTAINER_BUILD,
    "app.risk": pdlc.APP_RISK,
    "app.verified-build": pdlc.APP_VERIFIED_BUILD,
    "change.signed": changes.SIGNED,
    "github.branch-head": github.BRANCH_HEAD,
    "github.commit-check": pdlc.GITHUB_COMMIT_CHECK,
    "github.mark-pr-ready": github.MARK_PR_READY,
    "github.merge": github.MERGE,
    "github.open-draft-pr": github.OPEN_DRAFT_PR,
    "github.post-review": github_review.POST_REVIEW,
    "github.pr-diff": github.PR_DIFF,
    "github.pull-request": github.READ,
    "github.resolve-review-thread": github_review.RESOLVE_REVIEW_THREAD,
    "github.review-check": github_review.REVIEW_CHECK,
    "gitlab.mr-diff": gitlab_review.MR_DIFF,
    "gitlab.post-review": gitlab_review.POST_REVIEW,
    "gitlab.resolve-discussion": gitlab_review.RESOLVE_DISCUSSION,
    "gitlab.review-check": gitlab_review.REVIEW_CHECK,
    "pdlc.approval-policy": pdlc.PDLC_APPROVAL_POLICY,
    "pdlc.commit-site-draft": pdlc.PDLC_COMMIT_SITE_DRAFT,
    "pdlc.compile-context-packet": pdlc.PDLC_COMPILE_CONTEXT_PACKET,
    "pdlc.deploy-preview": pdlc.PDLC_DEPLOY_PREVIEW,
    "pdlc.load-living-spec": pdlc.PDLC_LOAD_LIVING_SPEC,
    "pdlc.merge-policy": pdlc.PDLC_MERGE_POLICY,
    "pdlc.merge-site-pr": pdlc.PDLC_MERGE_SITE_PR,
    "pdlc.promote-preview": pdlc.PDLC_PROMOTE_PREVIEW,
    "pdlc.release-change": pdlc.PDLC_RELEASE_CHANGE,
    "pdlc.run-pr-review": pdlc.PDLC_RUN_PR_REVIEW,
    "pdlc.site-approval-mode": pdlc.PDLC_SITE_APPROVAL_MODE,
    "pdlc.verified-head": pdlc.PDLC_VERIFIED_HEAD,
    "ticket.comment": tickets.COMMENT,
    "ticket.file": tickets.FILE,
    "ticket.move": tickets.MOVE,
    "ticket.read": tickets.READ,
}

CATALOGUE: Mapping[str, Check] = MappingProxyType(_CHECKS)
