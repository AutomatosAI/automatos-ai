"""The charts of a legacy page: each ``{{ chart:name }}`` tag left in the rendered HTML becomes its picture."""
from __future__ import annotations

import re
from typing import Any, Mapping

CHART_TAG = re.compile(r"\{\{\s*chart:(\w+)\s*\}\}")
CHARTS_KEY = "_charts"


def embed_charts(html: str, data: Mapping[str, Any]) -> str:
    """``html`` with every chart ``data["_charts"]`` holds (a base64 PNG by name) in place of its tag;
    a tag that names no chart stays as it is."""
    charts = data.get(CHARTS_KEY) or {}

    def picture(tag: "re.Match[str]") -> str:
        name = tag.group(1)
        if name not in charts:
            return tag.group(0)
        return f'<img src="data:image/png;base64,{charts[name]}" style="max-width:100%"/>'

    return CHART_TAG.sub(picture, html)


__all__ = ["embed_charts"]
