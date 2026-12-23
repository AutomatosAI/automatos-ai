"""The servers each telemetry datasource credential is sent to (23 Dec 2026).

PRD-300, with PRD-308 and PRD-309: a Credential Store credential bound by id to a telemetry datasource is sent only
to the servers (``scheme://host:port``) it was bound for. One addition:

- ``telemetry_credential_servers`` (a new table): the workspace, the credential, the server, who bound it and when.
  It goes with the workspace and with the credential; ``created_by`` is cleared when the person goes.

The upgrade then writes, for every datasource already bound to a credential, its server for that credential;
insert-if-absent, so a second run writes nothing. A datasource bound to a telemetry credential, or to one pinned to
its host (``allowed_host``), goes on working. One bound to any other credential keeps its binding, and can still be
renamed or switched off, but its runs are refused until it is bound to such a credential. A datasource whose address
does not read as a server's is left out (its run is refused until it is bound again).

``core/models/dashboards.py`` declares the same. Create_all-first safe: the table and its index are made only when
missing, and a server already written is left as it is. The downgrade removes the table.

Revision ID: prd300_credential_servers_20261223
Revises: prd307_w3_workspace_prompts_20261223
Create Date: 2026-12-23
"""
from typing import Optional
from urllib.parse import unquote, urlparse

from alembic import op
from sqlalchemy import text

revision = "prd300_credential_servers_20261223"
down_revision = "prd307_w3_workspace_prompts_20261223"
branch_labels = None
depends_on = None

DEFAULT_PORTS = {"http": 80, "https": 443}

_TABLE = """
CREATE TABLE IF NOT EXISTS telemetry_credential_servers (
    workspace_id UUID NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    credential_id INTEGER NOT NULL REFERENCES credentials(id) ON DELETE CASCADE,
    origin VARCHAR(300) NOT NULL,
    created_by INTEGER REFERENCES users(id) ON DELETE SET NULL,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT now(),
    PRIMARY KEY (workspace_id, credential_id, origin)
);
"""

_INDEX = ("CREATE INDEX IF NOT EXISTS ix_telemetry_credential_servers_credential "
          "ON telemetry_credential_servers (credential_id);")

_BOUND = ("SELECT workspace_id, credential_id, base_url FROM telemetry_datasources "
          "WHERE credential_id IS NOT NULL AND auth_mode NOT IN ('none', 'cluster_proxy')")

_WRITE = ("INSERT INTO telemetry_credential_servers (workspace_id, credential_id, origin) "
          "VALUES (:workspace_id, :credential_id, :origin) ON CONFLICT DO NOTHING")


def _reads_as_a_server(parsed) -> bool:
    """The address's form is one a datasource may have: http or https, no user in it, no query, no ``..``."""
    if (parsed.scheme or "").lower() not in DEFAULT_PORTS or "@" in (parsed.netloc or ""):
        return False
    if parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.params:
        return False
    return not any(segment == ".." for segment in unquote(parsed.path or "").split("/"))


def origin_of(base_url: Optional[str]) -> Optional[str]:
    """``scheme://host:port`` of a datasource's address, as the service reads it (``http_client.url_origin``); None
    when it reads as no server."""
    parsed = urlparse((base_url or "").strip())
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not _reads_as_a_server(parsed) or not host:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    if port == 0:
        return None
    scheme = parsed.scheme.lower()
    return f"{scheme}://{host}:{port if port is not None else DEFAULT_PORTS[scheme]}"


def _write_bound_servers() -> None:
    bind = op.get_bind()
    for workspace_id, credential_id, base_url in bind.execute(text(_BOUND)).fetchall():
        origin = origin_of(base_url)
        if origin is not None:
            bind.execute(text(_WRITE), {"workspace_id": workspace_id, "credential_id": credential_id,
                                        "origin": origin})


def upgrade() -> None:
    op.execute(_TABLE)
    op.execute(_INDEX)
    _write_bound_servers()


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS telemetry_credential_servers;")
