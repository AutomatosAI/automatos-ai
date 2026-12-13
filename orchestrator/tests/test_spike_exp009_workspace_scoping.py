"""EXP-009 (IDEA-037) spike tests: fail-closed workspace boundaries across private endpoints, Git proxy, and field memory."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from core.security.outbound_allow import is_allowed_private_target, parse_outbound_private_allow
from modules.context.adapters.vector_field import VectorFieldSharedContext
from services.git_proxy.grants import GitGrantAuthError, is_repo_allowed_for_workspace, issue_git_grant


def test_workspace_scoped_outbound_private_allow_isolates_workspaces():
    raw = "ws-payments@partner=10.20.0.10:8443,ws-ledger@mcp=10.30.0.20:9000,model=10.10.0.5:8080"
    entries = parse_outbound_private_allow(raw, allow_private=True)
    assert [(e.workspace_id, e.purpose, e.host, e.port) for e in entries] == [
        ("ws-payments", "partner", "10.20.0.10", 8443),
        ("ws-ledger", "mcp", "10.30.0.20", 9000),
        (None, "model", "10.10.0.5", 8080),
    ]

    # Workspace A reaches its own private endpoint and install-wide model endpoint, never Workspace B's.
    assert is_allowed_private_target("partner", "10.20.0.10", 8443, raw, workspace_id="ws-payments") is True
    assert is_allowed_private_target("model", "10.10.0.5", 8080, raw, workspace_id="ws-payments") is True
    assert is_allowed_private_target("mcp", "10.30.0.20", 9000, raw, workspace_id="ws-payments") is False
    # Fail-closed when workspace_id is omitted against a workspace-scoped entry.
    assert is_allowed_private_target("partner", "10.20.0.10", 8443, raw, workspace_id=None) is False
    # Malformed workspace_id is rejected loudly.
    with pytest.raises(ValueError, match="invalid workspace_id"):
        parse_outbound_private_allow("bad ws!@partner=10.20.0.10:8443", allow_private=True)


def test_git_proxy_workspace_repo_allowlist_blocks_cross_workspace_repo():
    payments_scope = ["acme/payments-*", "acme/shared-sdk"]
    assert is_repo_allowed_for_workspace("acme/payments-api", payments_scope) is True
    assert is_repo_allowed_for_workspace("acme/shared-sdk", payments_scope) is True
    assert is_repo_allowed_for_workspace("acme/ledger-core", payments_scope) is False
    # Broad org wildcard 'acme/*' is rejected by design.
    assert is_repo_allowed_for_workspace("acme/ledger-core", ["acme/*"]) is False

    db = MagicMock()
    with pytest.raises(GitGrantAuthError, match="outside this workspace"):
        issue_git_grant(
            db,
            workspace_id=uuid4(),
            task_id="T-101",
            credential_id=1,
            repo="acme/ledger-core",
            proxy_base_url="http://127.0.0.1:8000",
            allowed_repos=payments_scope,
        )
    db.add.assert_not_called()


@pytest.mark.asyncio
async def test_vector_field_query_enforces_workspace_id_conjunct():
    vf = VectorFieldSharedContext.__new__(VectorFieldSharedContext)
    vf._scored_search = AsyncMock(return_value=[])
    await vf.query("field-123", "find secrets", agent_id=7, workspace_id="ws-payments")
    flt = vf._scored_search.call_args.args[0]
    keys = {cond.key: cond.match.value for cond in flt.must}
    assert keys == {"field_id": "field-123", "workspace_id": "ws-payments"}
