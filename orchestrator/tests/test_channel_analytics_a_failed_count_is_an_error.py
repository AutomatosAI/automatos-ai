"""GET /api/channels/analytics answers a count it could not read as an error, never as zero messages.

The route logs the failure with its traceback and answers 500 with one plain sentence (``CHANNEL_STATS_UNREAD``),
so the dashboard does not draw a broken query as a quiet day.
"""
from __future__ import annotations

from types import SimpleNamespace as NS
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

RAW = 'relation "routing_decisions" does not exist'


def test_a_count_that_cannot_be_read_is_answered_500_with_a_plain_sentence(monkeypatch):
    from fastapi import HTTPException

    import services.channel_stats as channel_stats
    from api.channels import CHANNEL_STATS_UNREAD, get_channel_analytics

    def _fails(db, workspace_id):
        raise RuntimeError(RAW)

    monkeypatch.setattr(channel_stats, "messages_today_by_source", _fails)
    with pytest.raises(HTTPException) as failed:
        get_channel_analytics(ctx=NS(workspace_id=uuid4()), db=MagicMock())
    assert (failed.value.status_code, failed.value.detail) == (500, CHANNEL_STATS_UNREAD)
    assert RAW not in str(failed.value.detail)
