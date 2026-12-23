"""PRD-315 6.3: the document usage figures cover the period they were asked for.

Analytics offers 90 days, and GET /api/documents/analytics/usage read "90d" as the last 7: a longer period on screen,
fewer days in the figure. A value it does not know still reads as 7 days.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import pytest

SLACK = timedelta(minutes=1)


@pytest.mark.parametrize("period, days", [("24h", 1), ("7d", 7), ("30d", 30), ("90d", 90), ("a month", 7)])
def test_the_window_is_as_long_as_the_period(period, days):
    from api.documents import _get_usage_analytics_start_time

    started = _get_usage_analytics_start_time(period)
    assert abs((datetime.now() - started) - timedelta(days=days)) < SLACK
