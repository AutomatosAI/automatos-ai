"""platform_list_dashboard_sources with ``datasource``: a telemetry datasource's outline, fitted to what a chat keeps.

The outline (``telemetry.datasources.datasource_metadata_sync``, PRD-308 D7) is the datasource's id, name and
engine, up to 200 metric names, up to 100 label keys and the shapes it supports; never a label's value or a sample.
Answered as it was, a long list of metric names was cut part-way by the chat (a chat turn keeps 2,000 tokens of one
tool's answer), before ``supported_shapes``, and the model never learnt how to write or bind the feed (15 Dec 2026).

Now the answer puts first how to read and bind it: the feed's form with this datasource's ``connection_id`` and
``engine`` filled in (``SOURCE_FORMS``' own form, so the two never drift), its shape, and where its data is, in the
words the guide's charts part uses (``dashboard_guide_telemetry.TELEMETRY_BINDING``). Then the outline, and last
the metric names, as many whole as fit (``fitted_answers.fitted_page``), with the ``offset`` that reads on, as an
app's listing does. A name too long to show alone is left out with a sentence, so the next offset moves on.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Mapping

from modules.tools.discovery.dashboard_guide_telemetry import SHAPE_KINDS_SAID, TELEMETRY_BINDING
from modules.tools.discovery.fitted_answers import Answer, fitted_page, window_from
from services.dashboards.feeds.definition import KIND_DATASOURCE, SOURCE_FORMS

METRICS_KEY = "metric_names"
CONNECTION_ID, ENGINE = "connection_id", "engine"
FORM_KEY, BINDING_KEY = "feed_form", "binding"
FEED_FORM = "Each feed of this datasource: {{\"source\": {form}, \"shape\": {{\"kind\": {kinds}}}, \"every\"?}}."
READ_METRICS_ON = ("More metric names than fit in one answer: call platform_list_dashboard_sources again with this "
                   "datasource and offset {next_offset} for the next ones.")
METRIC_TOO_LONG = "This metric name is too long to show in one answer, so it is left out."


def _named(key: str, value: Any) -> str:
    """``"key"`` as the form writes it, with its value: ``"engine": "loki"``."""
    return f"{json.dumps(key)}: {json.dumps(value)}"


def filled_form(connection_id: Any, engine: Any) -> str:
    """The datasource source's form (``SOURCE_FORMS``) with this ``connection_id`` and ``engine`` filled in."""
    form = SOURCE_FORMS[KIND_DATASOURCE]
    form = form.replace(json.dumps(CONNECTION_ID), _named(CONNECTION_ID, str(connection_id)), 1)
    return form.replace(json.dumps(ENGINE), _named(ENGINE, str(engine)), 1)


def how_to_bind(outline: Mapping[str, Any]) -> Dict[str, str]:
    """What the answer says first (module docstring): the feed's form filled in and where its data is."""
    form = filled_form(outline.get(CONNECTION_ID), outline.get(ENGINE))
    return {FORM_KEY: FEED_FORM.format(form=form, kinds=SHAPE_KINDS_SAID), BINDING_KEY: TELEMETRY_BINDING}


def _too_long(name: Any) -> str:
    return METRIC_TOO_LONG


def datasource_answer(outline: Mapping[str, Any], offset: int) -> Answer:
    """The datasource's outline as it reaches the model whole (module docstring), its metric names from
    ``offset``."""
    names = outline.get(METRICS_KEY)
    listed: List[Any] = list(names) if isinstance(names, list) else []
    head = how_to_bind(outline)
    rest = {key: value for key, value in outline.items() if key != METRICS_KEY}

    def build(shown: List[Any], paging: Answer) -> Answer:
        return {"success": True, "datasource": {**head, **rest, METRICS_KEY: shown}, **paging}

    return fitted_page(build, window_from(listed, offset), READ_METRICS_ON, _too_long)


__all__ = ["FEED_FORM", "METRIC_TOO_LONG", "READ_METRICS_ON", "datasource_answer", "filled_form", "how_to_bind"]
