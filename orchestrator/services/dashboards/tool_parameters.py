"""The ONE definition of the dashboard tools' parameters (PRD-300 §5.9, 15 Dec 2026).

The platform actions (``modules/tools/discovery/actions_dashboards.py`` and ``actions_dashboard_manage.py``, which Auto,
a server key and an API agent call) and a Claude Code session's tools (``services/session_dashboard_tools.py``) take the
same fields, so both build their schemas here, as the Socials tools do from ``core.social_post_schema``. A session
module may not import ``modules.tools`` at load time (its package imports the registry, the executor and the router),
so these live with the dashboards service; what each builder needs from it is imported when it is called, so importing
this module stays light. Every builder answers a fresh schema per call.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

from config import config

A_VERSION = "its id as platform_read_dashboard_history lists it."
# How a document is laid out (PRD-300 D23, D26): said where Auto writes one, beside the rules it reads.
LAYOUT_WORDS = ("Lay its parts out by width (quarter, third, half, two-thirds or full) under the root Stack or a "
                "Section, never in Columns, which are for a module's page; never repeat the title as a Heading; give "
                "a column of times a date or datetime format.")
# The guide's parts (``dashboard_guide_parts.PARTS``), named where Auto is told to read them first.
GUIDE_PARTS = ("page", "rules", "components", "charts", "example")
# Where a change starts (12 Dec 2026): the read answers the change waiting unsaved on the person's screen, marked
# unsaved, and a draft or a save builds on it, never on the saved version under it.
FROM_THE_READ = ("To change a dashboard, start from the document platform_read_dashboard returned: when that read says "
                 "unsaved, it is the change waiting on the person's screen, so build on it, never on the saved "
                 "version.")
BASE_VERSION_WORDS = ("Give it whenever you save a version of a dashboard that exists: the shown_version "
                      "platform_read_dashboard returned, the version your change was made from. The save is refused when "
                      "someone saved a newer version since, or when another person's change waits for approval, so "
                      "nobody's change is lost; read the dashboard again, then make the change on what it holds now.")
DRAFT_BASE_WORDS = ("Optional, for a dashboard that exists: the shown_version platform_read_dashboard returned, the "
                    "version your change was made from. Saving the draft names it, so a version someone saved since "
                    "is never overwritten. Left out, the version shown now is used.")
OFFSET_WORDS = ("Optional: where to start, as the answer's page.next_offset gives it, when an answer says there is "
                "more to read. Leave it out to start at the beginning.")


def sources_parameters() -> Dict[str, Any]:
    """platform_list_dashboard_sources: optionally an app, and words to narrow its actions (fresh per call)."""
    return {
        "type": "object",
        "properties": {
            "app": {
                "type": "string",
                "description": ("Optional: a connected app's name as this tool's apps list gives it. With it, the "
                                "answer lists that app's read actions, each with its parameters and fields."),
            },
            "search": {
                "type": "string",
                "description": ("Optional, with app: words of what to read, such as \"list orders\" or "
                                "\"events\", matched in each action's name, display name and description, "
                                "singular or plural, those that match every word first (when none matches, every "
                                "read action is listed); or one action's whole name to see what it takes and "
                                "answers."),
            },
            "offset": {"type": "integer", "minimum": 0, "description": OFFSET_WORDS},
            "datasource": {
                "type": "string",
                "description": ("Optional: a workspace telemetry datasource UUID from the datasources list. "
                                "Returns how to write and bind its feed, then its D7 metadata-only outline (scoped "
                                "metric names and label keys, zero sample values), the names paged by offset."),
            },
        },
        "required": [],
    }


def feed_words() -> str:
    """What one feed definition is, with the interval's bounds read from the setting and the definition's own
    constants (imported here, when the tools are registered, so the registry's import stays light)."""
    from services.dashboards.feeds.definition import (
        EVERY_DEFAULT_SECONDS, EVERY_MAX_SECONDS, KIND_AUTOMATOS, KIND_DATASOURCE, KIND_MODULE, KIND_TOOL, SOURCE_FORMS,
    )

    tool, automatos, module, datasource = (
        SOURCE_FORMS[kind] for kind in (KIND_TOOL, KIND_AUTOMATOS, KIND_MODULE, KIND_DATASOURCE)
    )
    return (
        "One feed definition, exactly as it will stand in the document under its key: {\"source\": {...}, "
        "\"shape\": {...}, \"every\"?: seconds}. source is one of four forms: " + tool + " (a connected app's "
        "read action), " + automatos + " (one of core's reads), " + module + " (a module's records) or "
        + datasource + " (a workspace telemetry datasource). app, "
        "action, read, params, module, type and where go inside source, never beside it. every is a tool or "
        f"datasource feed's alone: a whole number of seconds from {int(config.DASHBOARD_FEED_MIN_SECONDS)} to "
        f"{EVERY_MAX_SECONDS} ({EVERY_DEFAULT_SECONDS} when left out) for tool feeds, never a text such as \"1h\". "
        "In the shape, rows, field, by and x.field are JSON Pointers that start with /, such as \"/orders\"; a "
        "table shape's columns are each {\"key\", \"field\"}."
    )


def try_parameters() -> Dict[str, Any]:
    """platform_try_dashboard_feed: one feed definition (fresh per call)."""
    return {
        "type": "object",
        "properties": {
            "feed": {
                "type": "object",
                "description": feed_words(),
            },
        },
        "required": ["feed"],
    }


def read_parameters() -> Dict[str, Any]:
    """platform_read_dashboard: optionally a dashboard's id, a part of the guide and an offset (fresh per call)."""
    return {
        "type": "object",
        "properties": {
            "dashboard_id": {
                "type": "string",
                "description": ("Optional: the id of a dashboard, as this tool's list gives it. Leave it out to list "
                                "the dashboards the person may open."),
            },
            "part": {
                "type": "string",
                "enum": list(GUIDE_PARTS),
                "description": ("Optional: one part of the guide to read instead of the dashboards: page (what a "
                                "dashboard document is), rules (feeds, sources, shapes, layout and choice), "
                                "components (each component and its properties), charts (every chart kind and "
                                "when it fits) or example (one whole dashboard). Read all five before composing or "
                                "changing a dashboard."),
            },
            "offset": {"type": "integer", "minimum": 0, "description": OFFSET_WORDS},
        },
        "required": [],
    }


def save_parameters() -> Dict[str, Any]:
    """platform_save_dashboard: a new dashboard, or a new version of one (fresh per call)."""
    return {
        "type": "object",
        "properties": {
            "dashboard_id": {
                "type": "string",
                "description": ("The id of the dashboard to save a new version of. Leave it out to make a new "
                                "dashboard."),
            },
            "document": {
                "type": "object",
                "description": ("The whole dashboard document: ONE A2UI 1.0 createSurface message on core's "
                                "catalogue, with its feeds in metadata.extensions.app_automatos_feeds. " + LAYOUT_WORDS
                                + " " + FROM_THE_READ),
            },
            "title": {
                "type": "string",
                "description": "Making a dashboard only, and then required: its title, 1 to 120 characters.",
            },
            "described_as": {
                "type": "string",
                "description": "Making a dashboard only, optional: the person's own sentence of what they asked for.",
            },
            "audience": {
                "type": "string",
                "enum": ["managers", "workspace"],
                "description": ("Making a dashboard only, optional: who may open it, the workspace's owners and "
                                "admins (managers, when left out) or everyone in the workspace."),
            },
            "note": {
                "type": "string",
                "description": "Optional: one short sentence saying what this version is or what changed.",
            },
            "base_version": {"type": "string", "description": BASE_VERSION_WORDS},
        },
        "required": ["document"],
    }


def draft_parameters() -> Dict[str, Any]:
    """platform_draft_dashboard: the composed document and its title, for a new dashboard or one that exists
    (fresh per call)."""
    return {
        "type": "object",
        "properties": {
            "document": {
                "type": "object",
                "description": ("The whole dashboard document: ONE A2UI 1.0 createSurface message on core's "
                                "catalogue, with its feeds in metadata.extensions.app_automatos_feeds, each feed "
                                "tried first. " + LAYOUT_WORDS + " " + FROM_THE_READ),
            },
            "title": {
                "type": "string",
                "description": "The dashboard's title, 1 to 120 characters, as the person would name it.",
            },
            "described_as": {
                "type": "string",
                "description": "Optional: the person's own sentence of what they asked for.",
            },
            "dashboard_id": {
                "type": "string",
                "description": ("Optional: the id of the dashboard this draft changes. Leave it out for a new "
                                "dashboard."),
            },
            "base_version": {"type": "string", "description": DRAFT_BASE_WORDS},
        },
        "required": ["document", "title"],
    }


def change_parameters() -> Dict[str, Any]:
    """platform_change_dashboard: the dashboard, the tile and the changes, every one flat (fresh per call; the
    catalogue's kinds and widths imported here, when the tools are registered, so the registry's import stays
    light)."""
    from services.a2ui_pages.catalogue import CHART_KINDS, PART_WIDTHS

    return {
        "type": "object",
        "properties": {
            "dashboard_id": {"type": "string", "description": "The id of the dashboard, as platform_read_dashboard "
                             "lists it."},
            "tile": {"type": "string", "description": ("The tile to change: its id as the dashboard's document "
                                                       "gives it, or its label as the person sees it.")},
            "kind": {"type": "string", "enum": list(CHART_KINDS),
                     "description": ("Optional, a chart only: its new kind. It changes only where the chart's feed "
                                     "fits; a scatter and a heatmap keep their data's kind.")},
            "width": {"type": "string", "enum": list(PART_WIDTHS),
                      "description": "Optional: the tile's new width on the dashboard."},
            "label": {"type": "string", "description": "Optional, a figure, chart, table, list or progress only: its "
                      "new label."},
            "colour_each_bar": {"type": "boolean", "description": ("Optional, a chart only: true gives each bar its "
                                                                   "own colour, false one colour for all.")},
            "ring": {"type": "boolean", "description": ("Optional, a progress only: true draws its share as a ring, "
                                                        "false as a bar.")},
            "trend": {"type": "boolean", "description": ("Optional, a figure only: true shows its trend line, false "
                                                         "hides it. Its feed's shape needs a trend.")},
            "remove": {"type": "boolean", "description": ("Optional: true removes the tile (and a feed only it "
                                                          "reads). Send nothing else with it.")},
            "move_to": {"type": "integer", "minimum": 1, "description": ("Optional: the tile's new place among the "
                        "parts it sits with on the dashboard (or in its section), counted from 1.")},
            "base_version": {"type": "string", "description": DRAFT_BASE_WORDS},
        },
        "required": ["dashboard_id", "tile"],
    }


def _of_one_dashboard(required: Tuple[str, ...] = (), **properties: Any) -> Dict[str, Any]:
    """A schema whose ``dashboard_id`` is always asked for, with ``properties`` beside it."""
    the_dashboard = {"type": "string", "description": "The id of the dashboard, as platform_read_dashboard lists it."}
    return {"type": "object", "properties": {"dashboard_id": the_dashboard, **properties},
            "required": ["dashboard_id", *required]}


def one_dashboard_parameters() -> Dict[str, Any]:
    """platform_refresh_dashboard and platform_delete_dashboard: the dashboard and nothing else."""
    return _of_one_dashboard()


def history_parameters() -> Dict[str, Any]:
    """platform_read_dashboard_history: the dashboard, and one version or a comparison."""
    return _of_one_dashboard(
        version={"type": "string", "description": "Optional: one version to read with its document, " + A_VERSION},
        against={"type": "string", "enum": ["previous", "waiting"], "description": (
            "Optional, instead of version: what changed against the version shown before, or the one that waits.")},
        offset={"type": "integer", "minimum": 0, "description": OFFSET_WORDS},
    )


def update_parameters() -> Dict[str, Any]:
    """platform_update_dashboard: the dashboard's title and who may open it."""
    return _of_one_dashboard(
        title={"type": "string", "description": "Optional: the new title, 1 to 120 characters."},
        audience={"type": "string", "enum": ["managers", "workspace"], "description": (
            "Optional: who may open it, the workspace's owners and admins (managers) or everyone in the "
            "workspace.")},
    )


def restore_parameters() -> Dict[str, Any]:
    """platform_restore_dashboard_version: the dashboard and the older version to bring back."""
    return _of_one_dashboard(
        required=("version",),
        version={"type": "string", "description": "The version to bring back, " + A_VERSION},
        note={"type": "string", "description": "Optional: one short sentence saying why, kept in the history."},
        base_version={"type": "string", "description": BASE_VERSION_WORDS},
    )


def compose_parameters() -> Dict[str, Any]:
    """platform_compose_dashboard: deterministic server-side multi-tile dashboard composer (PRD-311 D5)."""
    from services.a2ui_pages.catalogue import CHART_KINDS, FEEDS_MAX, LABEL_MAX, PART_WIDTHS, SECTION_TITLE_MAX

    tile_schema: Dict[str, Any] = {
        "type": "object",
        "properties": {
            "label": {"type": "string", "description": f"Tile label, 1 to {LABEL_MAX} characters."},
            "feed": {"type": "object", "description": feed_words() + " Telemetry feeds keep thresholds and alert."},
            "kind": {"type": "string", "enum": list(CHART_KINDS), "description": "Optional chart kind for series/pairs/grid."},
            "width": {"type": "string", "enum": list(PART_WIDTHS), "description": "Optional tile width on the 12-column grid."},
            "section": {"type": "string", "description": f"Optional top-level Section title (1 to {SECTION_TITLE_MAX} chars)."},
            "target": {"type": "number", "description": "Optional positive target for a single-figure tile (Progress)."},
            "ring": {"type": "boolean", "description": "Optional, with target only: true draws a ring."},
            "currency": {"type": "string", "description": "Optional 3-letter ISO currency code such as EUR."},
        },
        "required": ["label", "feed"],
    }
    return {
        "type": "object",
        "properties": {
            "title": {"type": "string", "description": "The dashboard's title, 1 to 120 characters."},
            "tiles": {
                "type": "array",
                "minItems": 1,
                "maxItems": FEEDS_MAX,
                "items": tile_schema,
                "description": f"1 to {FEEDS_MAX} tiles to lay out in order on the dashboard.",
            },
            "described_as": {"type": "string", "description": "Optional: the person's own sentence of what they asked for."},
            "dashboard_id": {"type": "string", "description": "Optional: existing dashboard id to replace with a new draft."},
            "base_version": {"type": "string", "description": DRAFT_BASE_WORDS},
        },
        "required": ["title", "tiles"],
    }
