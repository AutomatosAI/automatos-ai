"""PRD-300 D7: a dashboard composed for a server key or an agent keeps its series charts as composed.

A person's composed chart gets one line for each series a trial of its feed answered. For a key or an agent it is
left as composed, one line named for the tile, however many series came back: the number of lines would be a count.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from modules.tools.discovery import handlers_dashboards as hd

DOCUMENT = {"createSurface": {"components": [{"id": "pods", "component": "Chart",
                                               "series": [{"label": "Pods", "points": {"path": "/feeds/pods"}}]}]}}


def test_a_makers_compose_is_not_rebuilt_from_the_trials_series(monkeypatch):
    from services.dashboards import draft as draft_svc
    from services.dashboards import figureless

    three = {"status": "ok", "data": {"series": [{"label": f"s{n}", "points": []} for n in range(3)]}}

    async def states(*_args, **_kwargs):
        return SimpleNamespace(document=DOCUMENT), {"pods": three}

    def rebuilt(*_args, **_kwargs):
        raise AssertionError("a maker's composed chart is not rebuilt")

    monkeypatch.setattr(draft_svc, "draft_states", states)
    monkeypatch.setattr(figureless, "feeds_said", lambda _states, _doc: {"pods": {"status": "ok", "error": None}})
    monkeypatch.setattr(hd, "rebuild_composed_multi_series", rebuilt)

    async def work(fn, *args):
        return fn(None, *args)

    built = SimpleNamespace(document=DOCUMENT, composed=SimpleNamespace(tiles=[object()]))
    answer = asyncio.run(hd._compose_for_maker(object(), built, None, work))

    assert answer["document"] == DOCUMENT and answer["success"] is True
    assert "s1" not in str(answer) and "s2" not in str(answer)
