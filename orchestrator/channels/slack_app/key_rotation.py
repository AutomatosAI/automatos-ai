"""The shared Slack app's tokens as an encrypted store (PRD-314), for the encryption key's rotation.

``core.credentials.rotation`` re-encrypts and reports every store in its registry. This is the entry for
``channel_connections.config.bot_token_encrypted``, in that registry's own shape.
"""
from __future__ import annotations

from typing import Any, List, Optional, Tuple

from sqlalchemy.orm import Session

from channels.slack_app.tokens import ENCRYPTED_TOKEN_KEY
from core.credentials.rotation import EncryptedStoreSpec
from core.models.channels import ChannelConnection

STORE_NAME = "channel_connections.config.bot_token_encrypted"


def _sealed(config: Any) -> Optional[str]:
    value = config.get(ENCRYPTED_TOKEN_KEY) if isinstance(config, dict) else None
    return value if isinstance(value, str) and value else None


def _fetch(db: Session, last_id: Optional[Any], limit: int) -> Tuple[List[Tuple[Any, str]], Optional[Any]]:
    """A page of the rows that name a team (only those hold a token), after ``last_id``."""
    query = db.query(ChannelConnection.id, ChannelConnection.config).filter(
        ChannelConnection.slack_team_id.isnot(None))
    if last_id is not None:
        query = query.filter(ChannelConnection.id > last_id)
    rows = query.order_by(ChannelConnection.id.asc()).limit(limit).all()
    found = [(row_id, sealed) for row_id, config in rows if (sealed := _sealed(config))]
    return found, rows[-1][0] if len(rows) == limit else None


def _write(db: Session, row_id: Any, old_value: str, new_value: str) -> bool:
    """Swaps the ciphertext when it is still ``old_value``."""
    row = db.query(ChannelConnection).filter(ChannelConnection.id == row_id).with_for_update().first()
    if row is None or _sealed(row.config) != old_value:
        return False
    row.config = {**row.config, ENCRYPTED_TOKEN_KEY: new_value}
    return True


def slack_token_store() -> EncryptedStoreSpec:
    """The registry entry."""
    return EncryptedStoreSpec(
        name=STORE_NAME, table_name=ChannelConnection.__table__.name, schema=ChannelConnection.__table__.schema,
        fetch_batch=_fetch, write_cas=_write,
    )


__all__ = ["STORE_NAME", "slack_token_store"]
