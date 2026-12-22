"""PRD-300 §5.5 (US-109): whether a workspace may run a tool feed now. Checked when a version is saved and again
before every run, so every check is a few indexed reads and nothing asks Composio.

In this order, the first that fails answers:

1. Composio is off on this install (``composio_disabled_reason``): ``unavailable``.
2. The app is not one the workspace has connected: ``not_connected``.
3. The action is on the Composio deny list: ``failed``.
4. The action is not in the action cache for that app: ``failed``.
5. It does not only read by the read rule (``read_rule.read_only_problem``: the provider's change mark on the
   cached row's ``tags``, a change verb in its name, or a name that does not begin with a read word after its
   app's name and carries no read mark in those ``tags``): ``failed``.
6. Its parameters, with every time word resolved at this moment (Shapes' ``resolved_params``), do not pass the
   action's cached input schema: ``failed``, naming the parameter.

The cached input schema (``ComposioActionCache.input_schema``) is the JSON Schema of the action's arguments that
Composio gives with each tool, in OpenAI's function-calling form: ``{"type": "object", "properties": {...},
"required": [...]}``, or ``{}`` when the sync had none for it. It is checked with ``jsonschema``'s Draft 2020-12
validator, as partner packs' arguments are (``modules/tools/partner/request.py``). ``{}`` takes anything. A stored
value that cannot be read as a schema at all (not an object, refused by ``check_schema``, or failing while it is
applied) is logged and the feed is let through: the trial run is the real test. A parameter the schema refuses is
a refusal.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, Mapping, Optional

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError, best_match
from sqlalchemy.orm import Session

from core.composio.deny_list import composio_action_denial
from core.composio.gate import composio_disabled_reason
from services.dashboards.feeds.connected import app_labels, cached_action, connected_apps, label_of
from services.dashboards.feeds.definition import Feed
from services.dashboards.feeds.problem import STATUS_FAILED, STATUS_NOT_CONNECTED, STATUS_UNAVAILABLE, FeedProblem
from services.dashboards.feeds.read_rule import read_only_problem
from services.dashboards.shapes.times import resolved_params
from services.module_host.errors import shown

logger = logging.getLogger(__name__)

REQUIRED, ADDITIONAL = "required", "additionalProperties"

APPS_OFF = ("Connected apps are switched off on this install, so the feed '{key}' cannot run. Use core's numbers "
            "or a module's records instead.")
NOT_CONNECTED = ("The feed '{key}' reads {label}, which this workspace has not connected. Connect {label} in Tools, "
                 "then save again.")
DENIED = "The feed '{key}' asks for {action}, which is blocked in Automatos. Choose another action of {label}."
NOT_CACHED = ("The feed '{key}' asks for {action}, which is not an action of {label} that Automatos knows. Choose one "
              "of the actions the sources list gives for {label}.")
NOT_A_READ = "The feed '{key}' asks for an action that may not only read. {problem}"
LEFT_OUT = "The feed '{key}' leaves out the parameter {name}, which {action} needs. Add it, then save again."
NOT_TAKEN = "The feed '{key}' gives {action} the parameter {name}, which it does not take."
DOES_NOT_FIT = ("The feed '{key}' gives {action} the parameter {name} in a form it does not take. The sources list "
                "gives the action's input.")
PARAMS_DO_NOT_FIT = ("The parameters of the feed '{key}' do not fit what {action} takes. The sources list gives the "
                     "action's input.")


def _problem(status: str, template: str, **values: Any) -> FeedProblem:
    return FeedProblem(status=status, message=template.format(**values))


def _validator(app: str, action: str, schema: Any) -> Optional[Draft202012Validator]:
    """A validator of the cached input schema, or None (logged) when it cannot be read as a schema."""
    if not isinstance(schema, dict):
        logger.warning("[dashboards] the cached input schema of %s %s is not an object; its feed is let through",
                       app, action)
        return None
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError:
        logger.warning("[dashboards] the cached input schema of %s %s is not a schema; its feed is let through",
                       app, action, exc_info=True)
        return None
    return Draft202012Validator(_asking_only_what_has_no_default(schema))


def _asking_only_what_has_no_default(schema: Mapping[str, Any]) -> Dict[str, Any]:
    """``schema`` without the required parameters that have a default: the provider fills those in itself."""
    required, known = schema.get(REQUIRED), schema.get("properties")
    if not isinstance(required, list) or not isinstance(known, Mapping):
        return dict(schema)
    filled = {name for name, node in known.items() if isinstance(node, Mapping) and node.get("default") is not None}
    return {**schema, REQUIRED: [name for name in required if name not in filled]}


def _first_error(validator: Draft202012Validator, app: str, action: str,
                 params: Mapping[str, Any]) -> Optional[ValidationError]:
    """The parameters' most telling error by the schema, or None when they fit or the schema fails as it is
    applied (an unresolvable reference, a bad pattern): that is logged and the feed is let through."""
    try:
        return best_match(validator.iter_errors(dict(params)))
    except Exception:  # a fault of the stored schema, not of the parameters: logged, and the feed let through
        logger.exception("[dashboards] the cached input schema of %s %s failed as it was applied; its feed is "
                         "let through", app, action)
        return None


def _named(error: ValidationError, params: Mapping[str, Any], schema: Mapping[str, Any]) -> Optional[str]:
    """The top-level parameter an error is about, when one can be named."""
    if error.absolute_path:
        return str(error.absolute_path[0])
    if error.validator == REQUIRED and isinstance(error.validator_value, list):
        return next((str(name) for name in error.validator_value if name not in params), None)
    if error.validator == ADDITIONAL:
        known = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        return next((str(name) for name in params if name not in known), None)
    return None


def params_problem(feed: Feed, schema: Any, now: datetime) -> Optional[FeedProblem]:
    """Whether the feed's parameters, their time words resolved at ``now``, pass the action's cached input
    schema; None when they do, or when the schema cannot be read as one (logged)."""
    app, action = feed.source["app"], feed.source["action"]
    validator = _validator(app, action, schema)
    if validator is None:
        return None
    params = resolved_params(feed.source.get("params") or {}, now)
    error = _first_error(validator, app, action, params)
    if error is None:
        return None
    name = _named(error, params, schema)
    if name is None:
        return _problem(STATUS_FAILED, PARAMS_DO_NOT_FIT, key=feed.key, action=action)
    return _problem(STATUS_FAILED, _template_for(error), key=feed.key, action=action, name=shown(name))


def _template_for(error: ValidationError) -> str:
    """The sentence for an error about one named parameter: left out, not taken, or in the wrong form."""
    if error.absolute_path:
        return DOES_NOT_FIT
    if error.validator == REQUIRED:
        return LEFT_OUT
    if error.validator == ADDITIONAL:
        return NOT_TAKEN
    return DOES_NOT_FIT


def tool_problem(db: Session, workspace_id: Any, feed: Feed, now: Optional[datetime] = None) -> Optional[FeedProblem]:
    """Why the tool feed may not run in this workspace now, in the module docstring's order, or None."""
    app, action = feed.source["app"], feed.source["action"]
    named = {"key": feed.key, "action": action}
    if composio_disabled_reason() is not None:
        return _problem(STATUS_UNAVAILABLE, APPS_OFF, **named)
    label = label_of(app_labels(db, (app,)), app)
    if app not in connected_apps(db, workspace_id):
        return _problem(STATUS_NOT_CONNECTED, NOT_CONNECTED, label=label, **named)
    if composio_action_denial(action) is not None:
        return _problem(STATUS_FAILED, DENIED, label=label, **named)
    row = cached_action(db, app, action)
    if row is None:
        return _problem(STATUS_FAILED, NOT_CACHED, label=label, **named)
    not_a_read = read_only_problem(action, app, row.tags)
    if not_a_read is not None:
        return _problem(STATUS_FAILED, NOT_A_READ, problem=not_a_read, **named)
    return params_problem(feed, row.input_schema, now or datetime.now(timezone.utc))


__all__ = ["params_problem", "tool_problem"]
