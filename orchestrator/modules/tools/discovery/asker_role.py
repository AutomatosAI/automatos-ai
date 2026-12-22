"""PRD-312: the workspace role of the person a turn is made for, by ``users.id``.

``handlers_module_pages.role_of_user`` reads the member row, then the workspace's legacy owner. On an install one
person runs (the local edition) that person owns the workspace whether or not a row says so, as the permission gate
treats the operator (``core.auth.workspace_permission``: the ``anonymous`` lane).
"""
from __future__ import annotations

from typing import Any, Optional

from modules.policy.roles import WorkspaceRole


def asker_role(db: Any, workspace_id: Any, user_id: Optional[int], super_admin: bool) -> Optional[str]:
    """The person's role in the workspace, or None when they have none there."""
    from core import editions
    from modules.tools.discovery.handlers_module_pages import role_of_user

    role = role_of_user(db, workspace_id, user_id, super_admin)
    return role if role is not None or editions.current().multi_person else WorkspaceRole.OWNER.value


__all__ = ["asker_role"]
