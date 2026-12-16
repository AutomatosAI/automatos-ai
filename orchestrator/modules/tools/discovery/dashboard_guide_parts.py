"""PRD-300 (12 Dec 2026): the dashboard guide reaches Auto whole, one part at a time.

``platform_read_dashboard`` answered the dashboards with the whole guide beside them: the A2UI catalog document
(~11,400 tokens), the catalogue in words (~5,200), the rules (~2,100) and the worked example (~800). A chat turn keeps
2,000 tokens of one tool's answer, so the model read the list and the start of the catalog document: never the rules,
the example or most components, and every feed it tried was refused on its form.

Now the read answers the dashboards (or one) with ``GUIDE_INDEX``, a few lines that name the parts, and each part is
read with ``part``:

* ``page``: what a dashboard document is, the catalogue's own rules (``RULES``);
* ``rules``: feeds, their sources, ``every``, shapes, binding, time words, the reads only managers see, layout and
  choice (``dashboard_guide.feed_rules``);
* ``components``: each component a dashboard can place, one line each with its own properties, and the properties
  several share said once (``component_lines``), from the catalogue's words (``describe_catalogue``);
* ``charts``: every chart kind and when it fits, one scale, the pairs and grid shapes, a figure's trend and a
  target's ring (``dashboard_guide_charts.chart_lines``, more chart kinds, 14 Dec 2026);
* ``example``: the worked example, which the tests hold to the page check and the feeds check.

The A2UI catalog document is no longer given to Auto: its words say the same, and the browser and the save checks
still use the catalogue. Each part is paged by ``fitted_answers`` if it ever grows past what the chat keeps.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Dict, List, Mapping, Tuple

from modules.tools.discovery.actions_dashboards import GUIDE_PARTS
from modules.tools.discovery.dashboard_guide import feed_rules, worked_example
from modules.tools.discovery.dashboard_guide_charts import chart_lines
from services.a2ui_pages.catalogue import FEED_COMPONENTS, LAYOUT_COMPONENTS, RULES, describe_catalogue

# The part names are the tool's parameter's (``actions_dashboards.GUIDE_PARTS``), so the two never drift apart.
PARTS: Tuple[str, ...] = tuple(GUIDE_PARTS)
PAGE_PART, RULES_PART, COMPONENTS_PART, CHARTS_PART, EXAMPLE_PART = PARTS

GUIDE_INDEX: Tuple[str, ...] = (
    "Before you compose a dashboard or add a tile, read every part of the guide: call platform_read_dashboard with "
    "part \"page\", then \"rules\", \"components\", \"charts\" and \"example\", one part a call. Each part fits "
    "in one answer. "
    "A change to tiles already there needs no guide: use platform_change_dashboard. One tile in the chat needs only "
    "the rules: use platform_show_dashboard_tile. To build a multi-tile dashboard without writing raw A2UI JSON, "
    "use platform_compose_dashboard.",
    "page: what a dashboard document is (one A2UI createSurface message), its ids, its tree and its bindings.",
    "rules: feeds and the forms of a source, every in whole seconds, shapes and their field paths (each "
    "starts with /), binding a tile to a feed's data, time words, the reads only managers see, layout and choice.",
    "components: each component a dashboard can place, with its properties.",
    "charts: every chart kind, when to use each, the pairs and grid shapes and a figure's trend.",
    "example: one whole dashboard that passes every check: copy its form.",
)
EXAMPLE_SAYS = ("The worked example: one whole dashboard document that passes the page check and the feeds check, "
                "with a Stat, a Chart and a Table fed by one tool feed and one automatos feed. Its app and action are "
                "examples: name only what platform_list_dashboard_sources lists.")
COMPONENTS_SAY = ("The components a dashboard can place, one line each: its name, what it draws, then its own "
                  "properties. A property marked required must be given; one that binds takes a value or "
                  "{\"@path\": \"/feeds/<key>/data/...\"}. The properties several components share are said once, "
                  "first.")
SHARED_OPENING = "Shared properties, named on each component that takes them:"
TAKES_TOO = "Also takes: {names}."
REQUIRED, OPTIONAL, BINDS = "required", "optional", ", binds"

Prop = Tuple[str, bool, bool, str]


def _prop_key(prop: Mapping[str, Any]) -> Prop:
    return (prop["name"], bool(prop["required"]), bool(prop["binds"]), str(prop["what"]))


def _prop_words(prop: Prop) -> str:
    """``name (required, binds): what``."""
    name, required, binds, what = prop
    return f"{name} ({REQUIRED if required else OPTIONAL}{BINDS if binds else ''}): {what}"


def _dashboard_components() -> List[Dict[str, Any]]:
    """The catalogue's words for the components a dashboard may use, in the catalogue's order."""
    names = set(LAYOUT_COMPONENTS + FEED_COMPONENTS)
    return [entry for entry in describe_catalogue()["components"] if entry["name"] in names]


def _component_line(entry: Mapping[str, Any], shared: Tuple[Prop, ...]) -> str:
    """One component: its name, what it draws, its own properties, and the shared ones it takes, by name."""
    own = [_prop_words(_prop_key(prop)) for prop in entry["properties"] if _prop_key(prop) not in shared]
    takes = [prop["name"] for prop in entry["properties"] if _prop_key(prop) in shared]
    words = [f"{entry['name']}: {entry['draws']}", *own]
    if takes:
        words.append(TAKES_TOO.format(names=", ".join(takes)))
    return " ".join(words)


def component_lines() -> List[str]:
    """The ``components`` part (module docstring): the shared properties said once, then one line a component."""
    entries = _dashboard_components()
    counted = Counter(_prop_key(prop) for entry in entries for prop in entry["properties"])
    shared = tuple(prop for prop, times in counted.items() if times > 1)
    opening = [" ".join([SHARED_OPENING, *(_prop_words(prop) for prop in shared)])] if shared else []
    return [COMPONENTS_SAY, *opening, *(_component_line(entry, shared) for entry in entries)]


def _page_lines() -> List[Any]:
    return list(RULES)


def _example_lines() -> List[Any]:
    return [EXAMPLE_SAYS, worked_example()]


_PART_LINES: Mapping[str, Callable[[], List[Any]]] = {
    PAGE_PART: _page_lines,
    RULES_PART: feed_rules,
    COMPONENTS_PART: component_lines,
    CHARTS_PART: chart_lines,
    EXAMPLE_PART: _example_lines,
}


def part_lines(part: str) -> List[Any]:
    """The lines of one part of the guide, new on every call (``KeyError`` for a part that is not one of
    ``PARTS``)."""
    return list(_PART_LINES[part]())


def guide_index() -> List[str]:
    """The lines that name the guide's parts, given beside the dashboards (module docstring)."""
    return list(GUIDE_INDEX)


__all__ = [
    "CHARTS_PART", "COMPONENTS_PART", "EXAMPLE_PART", "EXAMPLE_SAYS", "GUIDE_INDEX", "PAGE_PART", "PARTS", "RULES_PART",
    "component_lines", "guide_index", "part_lines",
]
