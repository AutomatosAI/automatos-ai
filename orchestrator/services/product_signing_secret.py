"""A product reads the callback signing secret of a workspace it made (PRD-274 §5.1, §8-8).

A run a product's server starts in one of its customers' workspaces (``POST /api/agents/{id}/execute``) may
call back, signed with that workspace's signing secret (``services.run_callbacks``). Its product reads it here,
with the product's own key (``api/products.py``); the secret is the workspace's one, shared by design (PRD-274
decision 36, said in full on the route).

- **Only its own, and only open.** A workspace that does not carry the product's ``settings.product_id``, or
  that is closed, is ``NotTheirs``: the route answers 404 with the body it gives an unknown workspace.
- **The same secret.** ``signing_secret`` makes it on first use and answers the stored one after, so the
  product and a member of the workspace with ``workspace:manage`` (``GET /api/v1/callbacks/signing-secret``)
  read the same value, and a member's rotation leaves the product's copy stale until it reads again.
- **On record first.** Each read is written to the product's owner workspace's audit log, as a close or a
  restore is (``services.product_lifecycle``), naming the product, the workspace and the caller's address and
  user agent, never the secret. The row is committed before the secret is handed back: when it can't be written
  (``AuditService.save`` answers None), the read is ``ReadNotRecorded`` and the secret is not given.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

from core.models.products import Product
from services.product_lifecycle import NotTheirs, theirs

logger = logging.getLogger(__name__)

READ_ACTION = "product.workspace_signing_secret_read"


class ReadNotRecorded(Exception):
    """The read could not be written to the audit log, so the secret is not given."""


@dataclass(frozen=True)
class Caller:
    """Who asked, as the audit row records it: the request's address and user agent."""

    ip_address: Optional[str]
    user_agent: Optional[str]


def signing_secret_of(db: Any, product: Product, workspace_id: Any, caller: Caller) -> str:
    """The signing secret of the product's open workspace ``workspace_id``, made on its first use, once the read
    is in the audit log. ``NotTheirs`` for a workspace that is another's, unknown, or closed; ``ReadNotRecorded``
    when the audit row can't be written. Commits."""
    from services.run_callbacks import signing_secret

    workspace = theirs(db, product, workspace_id)
    if workspace.deleted_at is not None:
        raise NotTheirs(str(workspace_id))
    secret = signing_secret(db, workspace.id)
    if not _audit_read(db, product, workspace, caller):
        raise ReadNotRecorded(str(workspace.id))
    return secret


def _audit_read(db: Any, product: Product, workspace: Any, caller: Caller) -> bool:
    """Writes and commits the read's audit row; False when it couldn't be written (``AuditService.save`` has
    already rolled back and logged why)."""
    from core.auth.session_audit import browser_fields
    from core.workspaces.audit import AuditService

    ip_address, user_agent = browser_fields(caller.ip_address, caller.user_agent)
    row = AuditService(db).save(workspace_id=str(product.owner_workspace_id), user_id=None, actor_type="system",
                               action=READ_ACTION, resource_type="workspace", resource_id=str(workspace.id),
                               resource_name=workspace.name, ip_address=ip_address, user_agent=user_agent,
                               details={"product": product.slug,
                                        "external_id": (workspace.settings or {}).get("source_external_id")})
    if row is None:
        logger.error("[products] the read of workspace %s's signing secret by product %s was not recorded; "
                     "the secret was not given", workspace.id, product.slug)
        return False
    logger.info("[products] product %s read the signing secret of workspace %s", product.slug, workspace.id)
    return True
