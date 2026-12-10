"""A product reads the callback signing secret of a workspace it made (PRD-274 §5.1, §8-8).

A run a product's server starts in one of its customers' workspaces (``POST /api/agents/{id}/execute``) may
call back, signed with that workspace's signing secret (``services.run_callbacks``). A member reads it at
``GET /api/v1/callbacks/signing-secret``; a workspace a product made has no member, so its product reads it
here, with the product's own key (``api/products.py``).

- **Only its own, and only open.** A workspace that does not carry the product's ``settings.product_id``, or
  that is closed, is ``NotTheirs``: the route answers 404 with the body it gives an unknown workspace.
- **The same secret.** ``signing_secret`` makes it on first use and answers the stored one after, so the
  product and a member of the workspace (were there one) read the same value.
- **On record.** Each read is written to the product's owner workspace's audit log, as a close or a restore
  is (``services.product_lifecycle``), naming the product and the workspace, never the secret.
"""
from __future__ import annotations

import logging
from typing import Any

from core.models.products import Product
from services.product_lifecycle import NotTheirs, theirs

logger = logging.getLogger(__name__)

READ_ACTION = "product.workspace_signing_secret_read"


def signing_secret_of(db: Any, product: Product, workspace_id: Any) -> str:
    """The signing secret of the product's open workspace ``workspace_id``, made on its first use.
    ``NotTheirs`` for a workspace that is another's, unknown, or closed. Commits."""
    from services.run_callbacks import signing_secret

    workspace = theirs(db, product, workspace_id)
    if workspace.deleted_at is not None:
        raise NotTheirs(str(workspace_id))
    secret = signing_secret(db, workspace.id)
    _audit_read(db, product, workspace)
    return secret


def _audit_read(db: Any, product: Product, workspace: Any) -> None:
    from core.workspaces.audit import AuditService

    logger.info("[products] product %s read the signing secret of workspace %s", product.slug, workspace.id)
    AuditService(db).log(workspace_id=str(product.owner_workspace_id), user_id=None, actor_type="system",
                         action=READ_ACTION, resource_type="workspace", resource_id=str(workspace.id),
                         resource_name=workspace.name,
                         details={"product": product.slug,
                                  "external_id": (workspace.settings or {}).get("source_external_id")})
