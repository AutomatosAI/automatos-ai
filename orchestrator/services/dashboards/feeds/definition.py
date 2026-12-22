"""PRD-300 §5.5 (US-109): a feed's definition, checked for its structure alone. Pure: no database.

A feed is ``{source, shape, every?}`` under a key. The source says where it reads:

* ``automatos``: ``{kind, read, params?}``, one of core's named reads, its parameters an object of text values;
* ``module``: ``{kind, module, type, where?}``, the records of a module's type, ``where`` an object of filters;
* ``tool``: ``{kind, app, action, params?}``, a connected app's action. The app and the action are stored in upper
  case, as Composio names them; a parameter may be a time word (Shapes' ``checked_params``).

``shape`` goes through Shapes' ``checked_shape``. ``every`` (seconds) is a tool feed's alone: from
``config.DASHBOARD_FEED_MIN_SECONDS`` to ``EVERY_MAX_SECONDS``, ``EVERY_DEFAULT_SECONDS`` when left out.

Whether the workspace may have the feed (the app connected, the action a read, the module on, the read one of
core's) is ``allowed.py``'s, with the database. A feed's ``digest`` is the sha256 of its checked definition's
canonical JSON, so the same definition, whatever the order of its keys, always has the same one.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, FrozenSet, Mapping, Optional, Sequence, Tuple

from config import config
from core import editions
from services.dashboards.feeds.errors import FeedRefused
from services.dashboards.shapes import check as shape_check
from services.dashboards.shapes import check_parts as shape_parts
from services.dashboards.shapes import check_where as shape_where
from services.dashboards.shapes.check import checked_shape
from services.dashboards.shapes.errors import ShapeRefused
from services.dashboards.shapes.times import checked_params
from services.marketplace_bundles.canonical import revision_of
from services.marketplace_bundles.errors import BundleError
from services.module_host.errors import shown
from services.module_host.ids import is_module_id
from services.module_host.records.declared import NAME_PATTERN

KIND_AUTOMATOS, KIND_MODULE, KIND_TOOL, KIND_DATASOURCE = "automatos", "module", "tool", "datasource"
KINDS = (KIND_AUTOMATOS, KIND_MODULE, KIND_TOOL, KIND_DATASOURCE)
DATASOURCE_ENGINES = ("prometheus", "loki")
DATASOURCE_SHAPE_KINDS = ("value", "series", "table")
DATASOURCE_EVERY_DEFAULT_SECONDS = 60
EVERY_DEFAULT_SECONDS = 3600
EVERY_MAX_SECONDS = 86400
DATASOURCE_QUERY_MAX = 4000
DATASOURCE_RANGE_MAX = 604800
DATASOURCE_LIMIT_MAX = 200

# §5.5: a feed's key is a lower-case letter, then up to 31 lower-case letters, digits or underscores.
KEY_PATTERN = re.compile(r"[a-z][a-z0-9_]{0,31}")
DEFINITION_KEYS = frozenset({"source", "shape", "every", "thresholds", "alert"})
REQUIRED_KEYS = ("source", "shape")
THRESHOLD_KEYS = frozenset({"warn", "critical"})
ALERT_OPS = frozenset({"gt", "gte", "lt", "lte"})
ALERT_SEVERITIES = frozenset({"warn", "critical"})
ALERT_ON_FIRE = frozenset({"notify", "create_task", "open_war_room"})
ALERT_KEYS = frozenset({
    "op", "value", "for_seconds", "cooldown_seconds", "resolve_ticks",
    "severity", "on_fire", "token_budget_cap", "summary",
})
ALERT_DEFAULT_COOLDOWN_SECONDS = 900
ALERT_DEFAULT_RESOLVE_TICKS = 2
ALERT_DEFAULT_TOKEN_BUDGET_CAP = 25_000
ALERT_SUMMARY_MAX = 240
SOURCE_KEYS: Mapping[str, frozenset] = {
    KIND_AUTOMATOS: frozenset({"kind", "read", "params"}),
    KIND_MODULE: frozenset({"kind", "module", "type", "where"}),
    KIND_TOOL: frozenset({"kind", "app", "action", "params"}),
    KIND_DATASOURCE: frozenset({"kind", "connection_id", "engine", "query", "range_seconds", "step_seconds", "limit"}),
}
# How a sentence writes each kind's source, when a source's key stands beside source instead of inside it.
SOURCE_FORMS: Mapping[str, str] = {
    KIND_TOOL: '{"kind": "tool", "app", "action", "params"?}',
    KIND_AUTOMATOS: '{"kind": "automatos", "read", "params"?}',
    KIND_MODULE: '{"kind": "module", "module", "type", "where"?}',
    KIND_DATASOURCE: '{"kind": "datasource", "connection_id", "engine", "query", "range_seconds"?, "step_seconds"?, "limit"?}',
}
SOURCE_ONLY_KEYS = frozenset().union(*SOURCE_KEYS.values()) - DEFINITION_KEYS


def _keys_of(lists: Any) -> frozenset:
    """Every key of ``(required, optional)`` key lists, as the shape checker writes them."""
    return frozenset(name for required, optional in lists for name in (*required, *optional))


# A shape's own keys and the keys of its parts, read from the shape checker's lists, never typed here: a feed that
# writes one beside shape is told it belongs inside shape (and in which part).
SHAPE_TOP_KEYS = _keys_of(shape_check.KEYS_OF.values()) - DEFINITION_KEYS
SHAPE_PARTS: Mapping[str, Any] = {
    shape_check.X: shape_parts.X_KEYS, shape_check.Y: shape_parts.Y_KEYS, shape_check.COMPARE: shape_parts.COMPARE_KEYS,
    shape_check.COLUMNS: shape_parts.COLUMN_KEYS, shape_check.SORT: shape_parts.SORT_KEYS,
    shape_check.WHERE: shape_where.TEST_KEYS, shape_check.TREND: shape_parts.TREND_KEYS,
    shape_check.GROUP: shape_parts.X_KEYS,
}
PARTS_WITH: Mapping[str, Tuple[str, ...]] = {
    name: tuple(part for part, lists in SHAPE_PARTS.items() if name in _keys_of((lists,)))
    for name in _keys_of(SHAPE_PARTS.values()) - SHAPE_TOP_KEYS - DEFINITION_KEYS
}
READ_NAME_MAX = 64
READ_PARAM_MAX = 64
TYPE_NAME = re.compile(NAME_PATTERN)
# Composio's names: letters, digits and underscores. An app's name is at most 100 characters and an action's at
# most 255, as the action cache's columns hold them.
APP_NAME = re.compile(r"[A-Za-z0-9_]{1,100}")
ACTION_NAME = re.compile(r"[A-Za-z0-9_]{1,255}")

NOT_A_KEY = ("A feed's key {key} is not a key: use a lower-case letter, then up to 31 lower-case letters, digits "
             "or underscores.")
NOT_AN_OBJECT = ("The feed '{key}' arrived as {sent}, not an object: write it as {{\"source\": ..., \"shape\": ...}}, "
                 "an object in the call itself, never JSON text.")
# What a feed that is not an object arrived as, in the refusal's words (a model sends JSON text, a list or nothing).
ARRIVED_AS: Tuple[Tuple[type, str], ...] = ((str, "text"), (list, "a list"), (bool, "true or false"),
                                            ((int, float), "a number"), (type(None), "nothing"))
SOMETHING_ELSE = "something else"
FEEDS_NOT_AN_OBJECT = "The feeds are not an object: write them as {\"<key>\": {\"source\": ..., \"shape\": ...}}."
UNKNOWN_KEY = "The feed '{key}' has the key {name}, which a feed does not have: use source, shape, every, thresholds and alert."
MISPLACED_KEY = ("The feed '{key}' has the key {name} beside source, and it belongs inside source: write the feed as "
                 "{{\"source\": {forms}, \"shape\": ...}}.")
MISPLACED_SHAPE_KEY = ("The feed '{key}' has the key {name} beside shape, and it belongs inside shape: write the feed "
                       "as {{\"source\": ..., \"shape\": {{{name}: ..., ...}}}}.")
MISPLACED_SHAPE_KIND = ("The feed '{key}' has the key {name}, which is a kind of shape, not a key: write the feed as "
                        "{{\"source\": ..., \"shape\": {{\"kind\": {name}, ...}}}}.")
MISPLACED_PART_KEY = ("The feed '{key}' has the key {name} beside shape, and it belongs inside the shape, in its "
                      "{parts}.")
MISSING_KEY = "The feed '{key}' has no {name}: every feed has a source and a shape."
SOURCE_NOT_AN_OBJECT = "The source of the feed '{key}' is not an object."
UNKNOWN_KIND = "The source of the feed '{key}' has the kind {kind}: use automatos, module, tool or datasource."
DATASOURCE_ID_HINT = "The source of the feed '{key}' uses datasource_id: rename it to connection_id (from the datasource UUID)."
UNKNOWN_SOURCE_KEY = ("The source of the feed '{key}' has the key {name}, which a source of the kind {kind} does not "
                      "have.")
MISSING_SOURCE_KEY = "The source of the feed '{key}' has no {name}, which a source of the kind {kind} needs."
BAD_READ = "The feed '{key}' names the read {value}: name one of core's reads, as the sources list gives them."
BAD_READ_PARAMS = "The parameters of the feed '{key}' are not an object of text values, as core's reads take."
BAD_MODULE = "The feed '{key}' names the module {value}, which is not a module id (<namespace>.<slug>)."
BAD_TYPE = "The feed '{key}' names the record type {value}, which is not a record type's name."
BAD_WHERE = "The where of the feed '{key}' is not an object of fields and the values they must have."
BAD_APP = "The feed '{key}' names the app {value}, which is not an app's name as the sources list gives it."
BAD_ACTION = "The feed '{key}' names the action {value}, which is not an action's name as the sources list gives it."
BAD_CONNECTION_ID = "The feed '{key}' names the connection_id {value}, which is not a valid datasource UUID."
BAD_ENGINE = "The feed '{key}' names the engine {value}: use prometheus or loki."
BAD_QUERY = "The feed '{key}' has an empty or oversized telemetry query (max {limit} characters)."
BAD_DS_BOUND = "The feed '{key}' has an invalid {name} value: must be a whole number from {low} to {high}."
BAD_DS_SHAPE = "The feed '{key}' has an unsupported datasource shape: use kind value, series or table."
EVERY_NOT_TOOL = ("The feed '{key}' has an every, and only a tool feed has one (or a telemetry datasource feed): "
                  "core's numbers and a module's records are read when the page is opened.")
BAD_EVERY = "The every of the feed '{key}' is not a whole number of seconds from {low} to {high}."
BAD_THRESHOLDS = "The thresholds of the feed '{key}' must be an object with numeric warn and/or critical values."
BAD_ALERT = "The alert rule of the feed '{key}' is invalid: {reason}"
ALERT_DATASOURCE_ONLY = "The feed '{key}' has {field}, which is only supported on telemetry datasource feeds."
ALERT_ON_A_TABLE = ("The feed '{key}' has an alert rule on a table shape, and a table gives rows, never one number "
                    "to watch: give the feed a value or series shape, or remove the alert rule.")
ALERT_ON_A_LOG_COUNT = ("The feed '{key}' has an alert rule on a LogQL log query's count of lines, and that count "
                        "stops at the feed's limit, so it cannot say how many lines there were past it: make it a "
                        "metric query such as sum(count_over_time(...)) for the alert, or remove the alert rule.")
NOT_JSON = "The feed '{key}' holds a value that cannot be written as JSON."


@dataclass(frozen=True)
class Feed:
    """A checked feed: its key, its kind, its source and shape as plain data, its interval (a tool or datasource
    feed's alone), optional thresholds/alert rule (datasource feeds), and the digest of its definition."""

    key: str
    kind: str
    source: Mapping[str, Any]
    shape: Mapping[str, Any]
    every: Optional[int]
    digest: str
    thresholds: Optional[Mapping[str, float]] = None
    alert: Optional[Mapping[str, Any]] = None


def where_of(key: str) -> str:
    """How a sentence names the feed: ``the feed 'orders_week'``."""
    return f"the feed '{key}'"


def arrived_as(value: Any) -> str:
    """What ``value``, a feed that is not an object, arrived as: the words NOT_AN_OBJECT says it in."""
    return next((words for kind, words in ARRIVED_AS if isinstance(value, kind)), SOMETHING_ELSE)


def _refused(template: str, key: str, **values: Any) -> FeedRefused:
    return FeedRefused(template.format(key=key, **values))


def _given(source: Mapping[str, Any], name: str) -> Any:
    """The source's ``name``, or an empty object when it leaves it out or gives null."""
    value = source.get(name)
    return {} if value is None else value


def _kinds_with(name: str, value: Mapping[str, Any]) -> Tuple[str, ...]:
    """The kinds of source ``name`` belongs to; only the feed's own kind when it says one (in its source, or as a
    misplaced kind) and ``name`` belongs to it."""
    source = value.get("source")
    said = [kind for kind in (source.get("kind") if isinstance(source, Mapping) else None, value.get("kind"))
            if isinstance(kind, str) and kind in KINDS and name in SOURCE_KEYS[kind]]
    return tuple(said[:1]) or tuple(kind for kind in KINDS if name in SOURCE_KEYS[kind])


def _misplaced(key: str, name: str, value: Mapping[str, Any]) -> FeedRefused:
    """The refusal of a source's key written beside source: where it goes, with the form of its kind."""
    forms = " or ".join(SOURCE_FORMS[kind] for kind in _kinds_with(name, value))
    return _refused(MISPLACED_KEY, key, name=shown(name), forms=forms)


def _shapes_own(value: Any) -> bool:
    """For a key both a source and a shape take (kind, where): whether its value is the shape's, a shape's kind or
    a list (a shape's where is a list of tests; a source's where is an object, its kind a source's kind)."""
    return value in shape_check.SHAPE_KINDS or isinstance(value, list)


def _placed_wrong(key: str, name: str, value: Mapping[str, Any]) -> Optional[FeedRefused]:
    """The refusal of a source's or a shape's key, or a shape's kind, written beside source and shape, saying where it
    goes; None for a key that is none of these."""
    in_source, in_shape = name in SOURCE_ONLY_KEYS, name in SHAPE_TOP_KEYS
    if in_shape and (not in_source or _shapes_own(value[name])):
        return _refused(MISPLACED_SHAPE_KEY, key, name=shown(name))
    if in_source:
        return _misplaced(key, name, value)
    if name in shape_check.SHAPE_KINDS:
        return _refused(MISPLACED_SHAPE_KIND, key, name=shown(name))
    parts = PARTS_WITH.get(name)
    if parts:
        return _refused(MISPLACED_PART_KEY, key, name=shown(name), parts=" or ".join(f"\"{part}\"" for part in parts))
    return None


def _check_keys(key: str, value: Mapping[str, Any]) -> None:
    for name in value:
        if name not in DEFINITION_KEYS:
            raise _placed_wrong(key, name, value) or _refused(UNKNOWN_KEY, key, name=shown(name))
    for name in REQUIRED_KEYS:
        if name not in value:
            raise _refused(MISSING_KEY, key, name=name)


def _check_source_keys(key: str, source: Mapping[str, Any], kind: str, required: Tuple[str, ...]) -> None:
    allowed = SOURCE_KEYS[kind]
    for name in source:
        if name not in allowed:
            raise _refused(UNKNOWN_SOURCE_KEY, key, name=shown(name), kind=kind)
    for name in required:
        if name not in source:
            raise _refused(MISSING_SOURCE_KEY, key, name=name, kind=kind)


def _automatos_source(key: str, source: Mapping[str, Any]) -> Dict[str, Any]:
    _check_source_keys(key, source, KIND_AUTOMATOS, ("read",))
    read = source["read"]
    if not isinstance(read, str) or not read or len(read) > READ_NAME_MAX:
        raise _refused(BAD_READ, key, value=shown(read))
    params = _given(source, "params")
    if not isinstance(params, dict) or not all(
            isinstance(name, str) and isinstance(item, str) and len(item) <= READ_PARAM_MAX
            for name, item in params.items()):
        raise _refused(BAD_READ_PARAMS, key)
    return {"kind": KIND_AUTOMATOS, "read": read, "params": dict(params)}


def _module_source(key: str, source: Mapping[str, Any]) -> Dict[str, Any]:
    _check_source_keys(key, source, KIND_MODULE, ("module", "type"))
    if not is_module_id(source["module"]):
        raise _refused(BAD_MODULE, key, value=shown(source["module"]))
    type_name = source["type"]
    if not isinstance(type_name, str) or TYPE_NAME.fullmatch(type_name) is None:
        raise _refused(BAD_TYPE, key, value=shown(type_name))
    where = _given(source, "where")
    if not isinstance(where, dict) or not all(isinstance(name, str) for name in where):
        raise _refused(BAD_WHERE, key)
    return {"kind": KIND_MODULE, "module": source["module"], "type": type_name, "where": dict(where)}


def _tool_source(key: str, source: Mapping[str, Any]) -> Dict[str, Any]:
    _check_source_keys(key, source, KIND_TOOL, ("app", "action"))
    app, action = source["app"], source["action"]
    if not isinstance(app, str) or APP_NAME.fullmatch(app) is None:
        raise _refused(BAD_APP, key, value=shown(app))
    if not isinstance(action, str) or ACTION_NAME.fullmatch(action) is None:
        raise _refused(BAD_ACTION, key, value=shown(action))
    try:
        params = checked_params(_given(source, "params"), where=where_of(key))
    except ShapeRefused as refused:
        raise FeedRefused(refused.message) from None
    return {"kind": KIND_TOOL, "app": app.upper(), "action": action.upper(), "params": params}


def _int_bound(key: str, source: Mapping[str, Any], name: str, low: int, high: int) -> Optional[int]:
    if name not in source or source[name] is None:
        return None
    val = source[name]
    if isinstance(val, bool) or not isinstance(val, int) or not low <= val <= high:
        raise _refused(BAD_DS_BOUND, key, name=name, low=low, high=high)
    return val


def _datasource_source(key: str, source: Mapping[str, Any]) -> Dict[str, Any]:
    from uuid import UUID

    if "datasource_id" in source and "connection_id" not in source:
        raise _refused(DATASOURCE_ID_HINT, key)
    _check_source_keys(key, source, KIND_DATASOURCE, ("connection_id", "engine", "query"))
    conn_raw = source["connection_id"]
    try:
        conn_id = str(UUID(str(conn_raw)))
    except (TypeError, ValueError):
        raise _refused(BAD_CONNECTION_ID, key, value=shown(conn_raw)) from None
    engine = source["engine"]
    if not isinstance(engine, str) or engine.strip().lower() not in DATASOURCE_ENGINES:
        raise _refused(BAD_ENGINE, key, value=shown(engine))
    query = source["query"]
    if not isinstance(query, str) or not query.strip() or len(query) > DATASOURCE_QUERY_MAX:
        raise _refused(BAD_QUERY, key, limit=DATASOURCE_QUERY_MAX)
    cleaned: Dict[str, Any] = {
        "kind": KIND_DATASOURCE,
        "connection_id": conn_id,
        "engine": engine.strip().lower(),
        "query": query.strip(),
    }
    rng = _int_bound(key, source, "range_seconds", 1, DATASOURCE_RANGE_MAX)
    if rng is not None:
        cleaned["range_seconds"] = rng
    step = _int_bound(key, source, "step_seconds", 5, DATASOURCE_RANGE_MAX)
    if step is not None:
        cleaned["step_seconds"] = step
    lim = _int_bound(key, source, "limit", 1, DATASOURCE_LIMIT_MAX)
    if lim is not None:
        cleaned["limit"] = lim
    return cleaned


_SOURCES: Mapping[str, Callable[[str, Mapping[str, Any]], Dict[str, Any]]] = {
    KIND_AUTOMATOS: _automatos_source,
    KIND_MODULE: _module_source,
    KIND_TOOL: _tool_source,
    KIND_DATASOURCE: _datasource_source,
}


def _checked_source(key: str, source: Any) -> Dict[str, Any]:
    if not isinstance(source, dict):
        raise _refused(SOURCE_NOT_AN_OBJECT, key)
    kind = source.get("kind")
    if kind not in KINDS:
        raise _refused(UNKNOWN_KIND, key, kind=shown(kind))
    return _SOURCES[kind](key, source)


def _datasource_min_every() -> int:
    if editions.current().hosts_automatos_cloud:
        return max(1, int(config.DASHBOARD_TELEMETRY_MIN_SECONDS_SAAS))
    return max(1, int(config.DASHBOARD_TELEMETRY_MIN_SECONDS_LOCAL))


def _checked_datasource_shape(key: str, raw_shape: Any) -> Dict[str, Any]:
    """Validate canonical datasource shape ``{"kind": "value"|"series"|"table"}`` or standard shape."""
    if isinstance(raw_shape, dict) and set(raw_shape.keys()) == {"kind"}:
        sk = raw_shape.get("kind")
        if isinstance(sk, str) and sk in DATASOURCE_SHAPE_KINDS:
            return {"kind": sk}
        raise _refused(BAD_DS_SHAPE, key)
    try:
        shape = checked_shape(raw_shape, where=where_of(key))
    except ShapeRefused as refused:
        raise FeedRefused(refused.message) from None
    # A query answers a value, series or a table: never a scatter's pairs, a heatmap's grid or a figure's trend.
    if shape["kind"] in (shape_check.PAIRS, shape_check.GRID) or shape_check.TREND in shape:
        raise _refused(BAD_DS_SHAPE, key)
    return shape


def _checked_every(key: str, kind: str, value: Mapping[str, Any]) -> Optional[int]:
    if kind not in (KIND_TOOL, KIND_DATASOURCE):
        if "every" in value:
            raise _refused(EVERY_NOT_TOOL, key)
        return None
    if kind == KIND_DATASOURCE:
        low = _datasource_min_every()
        default = max(low, DATASOURCE_EVERY_DEFAULT_SECONDS)
    else:
        low = int(config.DASHBOARD_FEED_MIN_SECONDS)
        default = EVERY_DEFAULT_SECONDS
    every = value.get("every", default)
    if isinstance(every, bool) or not isinstance(every, int) or not low <= every <= EVERY_MAX_SECONDS:
        raise _refused(BAD_EVERY, key, low=low, high=EVERY_MAX_SECONDS)
    return every


def _is_finite_number(val: Any) -> bool:
    import math

    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _checked_thresholds(key: str, kind: str, definition: Mapping[str, Any]) -> Optional[Dict[str, float]]:
    if "thresholds" not in definition or definition["thresholds"] is None:
        return None
    if kind != KIND_DATASOURCE:
        raise _refused(ALERT_DATASOURCE_ONLY, key, field="thresholds")
    raw = definition["thresholds"]
    if not isinstance(raw, dict) or not raw or not set(raw.keys()).issubset(THRESHOLD_KEYS):
        raise _refused(BAD_THRESHOLDS, key)
    out: Dict[str, float] = {}
    for level in ("warn", "critical"):
        if level in raw and raw[level] is not None:
            if not _is_finite_number(raw[level]):
                raise _refused(BAD_THRESHOLDS, key)
            out[level] = float(raw[level])
    if not out:
        raise _refused(BAD_THRESHOLDS, key)
    return out


def _checked_alert_int(key: str, raw: Mapping[str, Any], name: str, default: int, low: int, high: int) -> int:
    val = raw.get(name, default)
    if isinstance(val, bool) or not isinstance(val, int) or not low <= val <= high:
        raise _refused(BAD_ALERT, key, reason=f"{name} must be an integer from {low} to {high}.")
    return val


def _checked_alert_choice(key: str, raw: Mapping[str, Any], name: str, default: str, allowed: frozenset, msg: str) -> str:
    val = raw.get(name, default)
    if not isinstance(val, str) or val not in allowed:
        raise _refused(BAD_ALERT, key, reason=msg)
    return val


def _checked_alert(key: str, kind: str, definition: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    if "alert" not in definition or definition["alert"] is None:
        return None
    if kind != KIND_DATASOURCE:
        raise _refused(ALERT_DATASOURCE_ONLY, key, field="an alert rule")
    raw = definition["alert"]
    if not isinstance(raw, dict):
        raise _refused(BAD_ALERT, key, reason="must be an object.")
    extra = sorted(set(raw.keys()) - ALERT_KEYS)
    if extra:
        raise _refused(BAD_ALERT, key, reason=f"unknown key(s): {', '.join(extra)}.")
    op = _checked_alert_choice(key, raw, "op", "", ALERT_OPS, "op must be one of gt, gte, lt, lte.")
    if "value" not in raw or not _is_finite_number(raw["value"]) or "for_seconds" not in raw:
        raise _refused(BAD_ALERT, key, reason="value (finite number) and for_seconds are required.")
    cleaned: Dict[str, Any] = {
        "op": op,
        "value": float(raw["value"]),
        "for_seconds": _checked_alert_int(key, raw, "for_seconds", 0, 0, EVERY_MAX_SECONDS),
        "cooldown_seconds": _checked_alert_int(key, raw, "cooldown_seconds", ALERT_DEFAULT_COOLDOWN_SECONDS, 0, EVERY_MAX_SECONDS),
        "resolve_ticks": _checked_alert_int(key, raw, "resolve_ticks", ALERT_DEFAULT_RESOLVE_TICKS, 1, 20),
        "severity": _checked_alert_choice(key, raw, "severity", "critical", ALERT_SEVERITIES, "severity must be warn or critical."),
        "on_fire": _checked_alert_choice(key, raw, "on_fire", "notify", ALERT_ON_FIRE, "on_fire must be notify, create_task, or open_war_room."),
        "token_budget_cap": _checked_alert_int(key, raw, "token_budget_cap", ALERT_DEFAULT_TOKEN_BUDGET_CAP, 1000, 500_000),
    }
    summary = raw.get("summary")
    if summary is not None:
        if not isinstance(summary, str) or len(summary) > ALERT_SUMMARY_MAX:
            raise _refused(BAD_ALERT, key, reason=f"summary must be text up to {ALERT_SUMMARY_MAX} chars.")
        cleaned["summary"] = summary.strip()
    return cleaned


def check_new_alerts(feeds: Sequence[Feed], kept: FrozenSet[str] = frozenset()) -> None:
    """``FeedRefused`` for a new or changed feed whose alert rule watches a LogQL log query's count of lines, which
    stops at the feed's limit and so is never an exact number. ``kept`` holds the digests of the feeds the version
    shown now already has: those are left as they are, so a dashboard saved before keeps its tile and its alert (the
    tile saying the count is "at least" its limit) and a change elsewhere on it is still saved. Run where a
    definition is saved, drafted, tried or laid out, never on a stored one."""
    from services.dashboards.telemetry.shaped import is_log_query  # it reads this module's KIND_DATASOURCE

    for feed in feeds:
        if feed.digest in kept:
            continue
        if feed.alert is not None and feed.shape.get("kind") == "value" and is_log_query(feed.source):
            raise _refused(ALERT_ON_A_LOG_COUNT, feed.key)


def _digest(key: str, definition: Mapping[str, Any]) -> str:
    try:
        return revision_of(definition)
    except BundleError:
        raise _refused(NOT_JSON, key) from None


def checked_feed(key: str, definition: Any) -> Feed:
    """``definition`` under ``key`` as a ``Feed``: its structure only (the source's kind and keys, the shape, the
    interval, optional thresholds/alert rule). ``FeedRefused`` with a sentence that names the key."""
    if not isinstance(key, str) or KEY_PATTERN.fullmatch(key) is None:
        raise FeedRefused(NOT_A_KEY.format(key=shown(key)))
    if not isinstance(definition, dict):
        raise _refused(NOT_AN_OBJECT, key, sent=arrived_as(definition))
    _check_keys(key, definition)
    source = _checked_source(key, definition["source"])
    if source["kind"] == KIND_DATASOURCE:
        shape = _checked_datasource_shape(key, definition["shape"])
    else:
        try:
            shape = checked_shape(definition["shape"], where=where_of(key))
        except ShapeRefused as refused:
            raise FeedRefused(refused.message) from None
    every = _checked_every(key, source["kind"], definition)
    thresholds = _checked_thresholds(key, source["kind"], definition)
    alert = _checked_alert(key, source["kind"], definition)
    if alert is not None and shape.get("kind") == "table":
        raise _refused(ALERT_ON_A_TABLE, key)
    plain: Dict[str, Any] = {"source": source, "shape": shape}
    if every is not None:
        plain["every"] = every
    if thresholds is not None:
        plain["thresholds"] = thresholds
    if alert is not None:
        plain["alert"] = alert
    return Feed(key=key, kind=source["kind"], source=source, shape=shape, every=every,
                digest=_digest(key, plain), thresholds=thresholds, alert=alert)


def checked_feeds(definitions: Mapping[str, Any]) -> Tuple[Feed, ...]:
    """Each definition of a page's feeds checked by ``checked_feed``, in the order the page writes their keys.
    ``FeedRefused`` for the first that is not good."""
    if not isinstance(definitions, Mapping):
        raise FeedRefused(FEEDS_NOT_AN_OBJECT)
    return tuple(checked_feed(key, definition) for key, definition in definitions.items())


__all__ = [
    "EVERY_DEFAULT_SECONDS", "EVERY_MAX_SECONDS", "KINDS", "KIND_AUTOMATOS", "KIND_DATASOURCE",
    "KIND_MODULE", "KIND_TOOL", "Feed", "check_new_alerts", "checked_feed", "checked_feeds", "where_of",
]
