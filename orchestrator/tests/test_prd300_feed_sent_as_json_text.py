"""PRD-300 (12 Dec 2026, a real model): a feed sent as JSON text is read as the feed.

Auto called ``platform_try_dashboard_feed`` with ``feed`` as the JSON text of the feed and was refused "The feed
'trial' is not an object"; it sent the same call again (skipped by the tool loop as a repeat) and gave up. The
action is not promoted, so the executor's reading of an object sent as text (FX-013) never reached it. Now every
platform action's top-level object parameter sent as JSON text of an object is read as the object, at the one
boundary every call crosses (``params_text.decodes_nested_params``), by the tool's own name and inside
``platform_execute``. The call that failed is the test. Text that holds no object stays as it came, so the handler's
own refusal speaks; the caller's call is never changed.
"""
from __future__ import annotations

import asyncio
import json

import pytest

TRY, DRAFT, SAVE = "platform_try_dashboard_feed", "platform_draft_dashboard", "platform_save_dashboard"
FEED = {"source": {"kind": "automatos", "read": "board.stats", "params": {"period": "7d"}},
        "shape": {"kind": "value", "field": "/total_tasks"}}
DOCUMENT = {"version": "1.0", "createSurface": {"catalogId": "https://automatos.app/a2ui/catalogs/pages/v1/catalog.json",
                                                "components": [{"id": "root", "component": "Stack",
                                                                "children": ["t"]},
                                                               {"id": "t", "component": "Text", "text": "Hi"}]}}


def _executed(tool_name, parameters):
    """What ``execute_tool`` runs after the executor's decoder (``decodes_nested_params``)."""
    from modules.tools.execution.params_text import decodes_nested_params

    seen = {}

    async def execute(self, name, params, *args, **kwargs):
        seen.update(name=name, params=params)
        return {"success": True}

    asyncio.run(decodes_nested_params(execute)(None, tool_name, parameters))
    return seen["name"], seen["params"]


def test_the_trial_that_failed_runs_with_its_feed_as_an_object():
    sent = {"feed": json.dumps(FEED)}

    name, params = _executed(TRY, sent)

    assert (name, params) == (TRY, {"feed": FEED})
    assert sent == {"feed": json.dumps(FEED)}                       # the caller's call is not changed


def test_through_the_dispatcher_too():
    _, call = _executed("platform_execute", {"action": TRY, "params": {"feed": json.dumps(FEED)}})

    assert call == {"action": TRY, "params": {"feed": FEED}}


@pytest.mark.parametrize("name", [DRAFT, SAVE])
def test_a_draft_or_a_saves_document_sent_as_text_is_the_document(name):
    _, params = _executed(name, {"document": json.dumps(DOCUMENT), "title": "Board"})

    assert params == {"document": DOCUMENT, "title": "Board"}


@pytest.mark.parametrize("text", ["source: board.stats", "[1, 2]", "\"a feed\"", ""])
def test_text_that_holds_no_object_stays_as_sent_for_the_handlers_own_refusal(text):
    _, params = _executed(TRY, {"feed": text})

    assert params == {"feed": text}


def test_a_text_parameter_stays_text():
    _, params = _executed(DRAFT, {"document": DOCUMENT, "title": json.dumps({"a": 1})})

    assert params["title"] == json.dumps({"a": 1})
