"""Socials post handlers (PRD-251 US-116, S4.1): agents draft posts; people approve them.

Thin wrappers over what the /api/socials routes run: the flows in ``api/socials.py`` (``create_post``,
``edit_post``, ``submit_post``, ``render_post``) and the service's workspace-scoped reads. An agent's post
therefore passes every check a person's does (its template, voice and footage, its sources resolved in the
workspace, the music credit), moves only by the status machine, and is committed by the same compare-and-set.
The fields are the REST bodies' own, validated by the same models, plus three:

* ``template``: the social template by id, or by name (its latest version);
* ``chart_report``: a chart template's rows filled from a report of the workspace
  (``report_charts.bind_report``, S1.7). An agent never types a chart's rows or its source chip;
* ``render``: render the post's template now: the US-104 render, within the plan's render minutes. Create
  renders by default, update when asked.

They also take the simpler shapes the Socials skills write (copy as ``{channel: text}``, a variable as its
bare value, sources as a list of ``{"claim", "kind", "ref"}``) and store the post's own. An update merges what
it sends into what the post has, so an agent sends only what changes. A variable the template marks as a claim
is one whenever it has a value (D7). Submit takes a ``note`` for the reviewer.

F379 (night 11): a post is checked as its render will check it before it is saved (a template format sent as
the post's, a template named in other words, a field the template doesn't have, a post to render with no
template: ``social_post_checks``), and create and update answer in a few lines, a refused render as a failed
call that says why (``social_post_results``).

Nothing here approves, schedules or publishes (D6, D14). PRD-251D (E6): ``planned_for`` with its ``timezone``
is the post's planned slot, where it waits for the owner, never its schedule: checked before anything is saved
(``social_post_checks.slot_asked``), then written alone with ``service.set_planned_for`` and the slot route's
compare-and-set, on a draft, a post waiting for approval or one sent back only. A person's approval schedules
it there (``service.approve``). With Socials off for the workspace (either switch, D1), every tool refuses and
reads or writes nothing. Each tool acts as its agent (``_agent_id`` / ``_agent_name``, minted by the server):
``agent:<id>`` is the actor of every ``review_log`` entry it causes, and a draft or an edit names the agent.
PRD-299 Wave 3: on a server key's turn the four writes act as the key and draft only (``social_key_writes``).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

from core.social_post_schema import LIST_DEFAULT_LIMIT, LIST_MAX_LIMIT, PLANNED_FOR, PLANNED_ZONE
from core.social_plan_schema import HISTORY_MAX_DAYS, HISTORY_MAX_LIMIT
from modules.tools.discovery.social_key_writes import CREATE, SUBMIT, TOPICS, UPDATE, a_keys_social_write, the_keys_actor

logger = logging.getLogger(__name__)

AGENT_ACTOR = "agent"
CHART_REPORT_KEYS = ("report_id", "chart", "column", "part")
SUBMIT_FIELDS = frozenset({"post_id", "note"})
CHANNELS = "channels"  # P256-FIX-SOC-4: where the post publishes, by channel name (its targets)
WENT_OUT = "went_out"  # P256-FIX-SOC-4: platform_get_social_history reads only what went out
WENT_OUT_LIMIT = 10
# F383: how a refused topic is fixed, said when none was added.
TOPIC_FIX = (
    "Fix and resend: take each fact's ref from your tool results (a search_knowledge source's document "
    "id, a Deliverable's id, a page's address), or make a fact from the plan's own notes a note, which "
    "needs no ref. Never ask the owner for an id."
)

SENT_FOR_APPROVAL = (
    "Sent for approval: a person approves it, asks for changes or rejects it in the Socials tab, "
    "and the platform publishes an approved post."
)
NOTHING_TO_CHANGE = "Nothing to change: send the fields to change, or render true."


class _Refused(Exception):
    """A call refused before anything is saved; its message is the answer."""


def _refused(message: str, **extra: Any) -> Dict[str, Any]:
    return {"success": False, "error": message, **extra}


def _refusal(exc: Exception) -> Dict[str, Any]:
    """A lifecycle error as the tool's answer, with what the REST 4xx carries."""
    extra: Dict[str, Any] = {}
    if getattr(exc, "names", None):
        extra["claims"] = exc.names
    if getattr(exc, "unresolved", None):
        extra["unresolved"] = exc.unresolved
    if getattr(exc, "current_hash", None):
        extra["content_hash"] = exc.current_hash
    return _refused(str(exc), **extra)


def _agent(params: Dict[str, Any]) -> Tuple[str, str]:
    """The acting agent, as the server minted it: the review_log actor
    ``agent:<id>``, and the name a draft or an edit shows. PRD-299: on a server key's turn, the key."""
    if keyed := the_keys_actor(params):
        return keyed
    agent_id = params.get("_agent_id")
    name = params.get("_agent_name")
    actor = f"{AGENT_ACTOR}:{agent_id}" if agent_id else AGENT_ACTOR
    return actor, str(name or (f"agent {agent_id}" if agent_id else "an agent"))


def _fields(params: Dict[str, Any]) -> Dict[str, Any]:
    """The model's own fields: keys starting with "_" are the server's."""
    return {key: value for key, value in params.items() if not key.startswith("_")}


def _open(db: Session, workspace_id: UUID) -> Tuple[Any, Optional[Dict[str, Any]]]:
    """The workspace, or the refusal when Socials is off for it (D1)."""
    from core.models.workspaces import Workspace
    from modules.socials.settings import socials_off_reason

    workspace = db.get(Workspace, workspace_id)
    reason = socials_off_reason(workspace)
    return (workspace, None) if reason is None else (None, _refused(reason, socials_off=True))


def _post(db: Session, workspace_id: UUID, post_id: Any) -> Any:
    """The post ``post_id`` names: its id, or a unique prefix of it (``social_post_ref``, P256-FIX-SOC-4)."""
    from modules.tools.discovery.social_post_ref import post_named

    post, problem = post_named(db, workspace_id, post_id)
    if problem:
        raise _Refused(problem)
    return post


def _channel_targets(db: Session, workspace_id: UUID, channels: Any, post_format: Any) -> Optional[List[Dict[str, Any]]]:
    """P256-FIX-SOC-4 (F431-b): the channels a call names (``["instagram"]``) as the post's targets,
    each with its kind for the post's format (``socials_targets.resolve_channels``); None when the
    call names none, [] to clear them. The registry may commit: read before anything is staged."""
    from api.socials_targets import resolve_channels

    return None if channels is None else resolve_channels(db, workspace_id, channels, post_format)


def _flag(fields: Dict[str, Any], name: str, default: bool) -> bool:
    value = fields.pop(name, None)
    if value is None:
        return default
    if not isinstance(value, bool):
        raise _Refused(f"{name} must be true or false.")
    return value


def _template(db: Session, workspace_id: UUID, ref: Any) -> Any:
    """The social template ``ref`` names in the workspace: its id, or its name (the latest
    active version), ignoring case and spacing (F379: ``social_post_checks.template_by_name``)."""
    from core.social_templates import is_social_format
    from modules.documents.template_service import DocumentTemplateService
    from modules.tools.discovery.social_post_checks import NO_SUCH_TEMPLATE, template_by_name

    text = str(ref).strip()
    try:
        template = DocumentTemplateService(db).get_template(UUID(text), workspace_id)
        problem = NO_SUCH_TEMPLATE.format(ref=text)
    except ValueError:
        template, problem = template_by_name(db, workspace_id, text)
    if template is None:
        raise _Refused(problem)
    if not is_social_format(template.format):
        raise _Refused(
            f"{template.name!r} is a {template.format} template: a post takes a social_video or "
            "social_image template."
        )
    return template


def _template_ref(fields: Dict[str, Any]) -> Any:
    """``template``, else ``template_id`` (the name other tools give it)."""
    ref = fields.pop("template", None)
    alias = fields.pop("template_id", None)
    return ref if ref not in (None, "") else alias


def _value(variable: Any) -> str:
    value = variable.get("value") if isinstance(variable, dict) else None
    return str(value).strip() if value is not None else ""


# ---------------------------------------------------------------------------
# An agent's fields as the post keeps them. The tools take the post's own shapes
# and the simpler ones the Socials skills write: copy as {channel: text}, a
# variable as its bare value, sources as a list of {"claim", "kind", "ref"}.
# An update merges what it sends into what the post has, key by key, so an
# agent sends only what changes (null drops a key).
# ---------------------------------------------------------------------------


def _schema_claims(template: Any) -> set:
    """The variables the template marks as claims: its facts and figures (D7)."""
    from core.social_templates import claim_names

    blocks = template.blocks if template is not None and isinstance(template.blocks, dict) else {}
    schema = blocks.get("variables_schema")
    return set(claim_names(schema)) if isinstance(schema, dict) else set()


def _copy_of(value: Any) -> Any:
    """``{"base", "channels"}`` from that shape or from ``{channel: text}``."""
    if not isinstance(value, dict):
        return value  # the service's validator says what is wrong with it
    copy: Dict[str, Any] = {}
    channels: Dict[str, Any] = {}
    for key, text in value.items():
        if key == "base":
            copy["base"] = text
        elif key == "channels" and isinstance(text, dict):
            channels.update(text)
        else:
            channels[key] = text
    if channels:
        copy["channels"] = channels
    return copy


def _variables_of(value: Any) -> Any:
    """``{name: {"value", "claim"}}`` from that shape or from ``{name: value}``
    (a variable's value is text, a number or a boolean, never an object)."""
    if not isinstance(value, dict):
        return value
    return {
        name: spec if spec is None or (isinstance(spec, dict) and "value" in spec) else {"value": spec, "claim": False}
        for name, spec in value.items()
    }


def _sources_of(value: Any) -> Any:
    """``{claim: {"kind", "ref", "as_of"}}`` from that shape or from a list of
    ``{"claim", "kind", "ref", "as_of"}``, each keyed by the variable it backs."""
    if not isinstance(value, list):
        return value
    sources: Dict[str, Any] = {}
    for n, item in enumerate(value):
        claim = item.get("claim") if isinstance(item, dict) else None
        if not isinstance(claim, str) or not claim.strip():
            raise _Refused(f"sources[{n}] needs claim: the name of the variable it backs.")
        sources[claim.strip()] = {key: part for key, part in item.items() if key != "claim"}
    return sources


def _merged(stored: Any, sent: Any) -> Any:
    """``sent`` merged into ``stored`` key by key; a key sent as null is dropped."""
    if not isinstance(sent, dict):
        return sent
    merged = dict(stored) if isinstance(stored, dict) else {}
    for key, value in sent.items():
        if value is None:
            merged.pop(key, None)
        else:
            merged[key] = value
    return merged


def _merged_copy(stored: Any, sent: Any) -> Any:
    """``stored`` copy with ``sent`` merged in: its base when sent, its channels
    key by key; a channel sent as "" or null drops its own text."""
    if not isinstance(sent, dict):
        return sent
    before = stored if isinstance(stored, dict) else {}
    copy = {"base": sent["base"]} if "base" in sent else ({"base": before["base"]} if "base" in before else {})
    channels = _merged(before.get("channels"), sent.get("channels") or {})
    channels = {name: text for name, text in channels.items() if text != ""}
    if channels:
        copy["channels"] = channels
    return copy


def _typed_chart_rows(template: Any, variables: Any, stored: Any) -> List[str]:
    """The chart variables (rows and source chip) ``variables`` sets to text other
    than the post already has: an agent never types a chart's rows (S1.7)."""
    from core.chart_binding import spec_of

    spec = spec_of(template.blocks) if template is not None else None
    if spec is None or not isinstance(variables, dict):
        return []
    names = {spec.source}
    for n in range(1, spec.rows + 1):
        names.update((spec.label_name(n), spec.value_name(n)))
    kept = stored if isinstance(stored, dict) else {}
    return sorted(
        name for name in names & set(variables)
        if _value(variables[name]) and _value(variables[name]) != _value(kept.get(name))
    )


def _refuse_typed_rows(template: Any, variables: Any, stored: Any) -> None:
    typed = _typed_chart_rows(template, variables, stored)
    if typed:
        raise _Refused(
            f"{', '.join(typed)}: a chart's rows and source chip come from a report of this "
            "workspace, never typed. Send chart_report with the report's id instead."
        )


async def _charted(db: Session, workspace_id: UUID, template: Any, chart: Any, variables: Any, sources: Any):
    """``variables`` and ``sources`` with the chart of ``template`` filled from a
    report (``report_charts.bind_report``): its rows, each figure bound to it."""
    from core.chart_binding import spec_of
    from core.social_templates import SocialTemplateError, validate_social_blocks
    from modules.socials import report_charts

    if not isinstance(chart, dict) or not chart.get("report_id"):
        raise _Refused("chart_report needs report_id: the id of a report of this workspace (platform_browse_reports).")
    unknown = sorted(set(chart) - set(CHART_REPORT_KEYS))
    if unknown:
        raise _Refused(f"chart_report takes {', '.join(CHART_REPORT_KEYS)}; not {', '.join(unknown)}.")
    if template is None:
        raise _Refused("chart_report fills a chart template: name the template too.")
    try:
        blocks = validate_social_blocks(template.blocks, template.format)
    except SocialTemplateError as exc:
        raise _Refused(f"The template {template.name!r} cannot be used: {exc}") from exc
    binding = await report_charts.bind_report(
        db, workspace_id, chart["report_id"], blocks,
        chart=chart.get("chart"), column=chart.get("column"), part=chart.get("part"),
    )
    figures = set(spec_of(blocks).value_names())
    kept_variables = {k: v for k, v in (variables or {}).items() if k not in binding.variables}
    kept_sources = {k: v for k, v in (sources or {}).items() if k not in figures}
    return {**kept_variables, **binding.variables}, {**kept_sources, **binding.sources}


def _invalid(exc: Exception) -> str:
    """A request model's ValidationError, read as one line (no ctx: it may hold the raised error)."""
    problems = "; ".join(
        f"{'.'.join(str(part) for part in error['loc']) or 'post'}: {error['msg']}"
        for error in exc.errors(include_context=False, include_url=False)
    )
    return f"Invalid post, nothing saved. {problems}"


async def _render(db: Session, workspace: Any, post: Any, actor: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """The US-104 render of ``post``, started now: the saved post and None, or None and why it
    was refused (a refusal changes nothing)."""
    from api import socials as socials_api
    from core import media_render_quota as render_quota
    from modules.socials import service

    try:
        return await socials_api.render_post(db, workspace, post, actor), None
    except (service.SocialsError, render_quota.RenderQuotaExceeded) as exc:
        db.rollback()
        return None, str(exc)


async def _answer(db: Session, workspace: Any, post: Any, actor: str, template: Any, *, render_now: bool,
                  message: str) -> Dict[str, Any]:
    """F379: the compact answer for a saved post, after its render when ``render_now``. A render
    that was refused is a failed call that says the post is a draft, why, and the call that fixes it."""
    from modules.tools.discovery import social_post_checks as checks
    from modules.tools.discovery import social_post_results as results

    name = getattr(template, "name", None)
    if not render_now:
        return results.saved(post.to_dict(), name, message)
    started, error = await _render(db, workspace, post, actor)
    if error is None:
        return results.rendering(started, name)
    kind = checks.VIDEO_TEMPLATE if post.format == checks.VIDEO_POST else checks.IMAGE_TEMPLATE
    names = checks.template_names(checks.social_templates(db, workspace.id), kind) if "template" in error.lower() else ""
    return results.not_rendered(post.to_dict(), template, error, names)


def _slot(fields: Dict[str, Any], post: Any = None) -> Any:
    """PRD-251D (E6): the planned slot ``fields`` asks for (``social_post_checks.slot_asked``), refused
    before anything is saved; None when it asks for none."""
    from modules.tools.discovery.social_post_checks import slot_asked

    slot, problem = slot_asked(fields.pop(PLANNED_FOR, None), fields.pop(PLANNED_ZONE, None), post)
    if problem is not None:
        raise _Refused(problem)
    return slot


def _planned(db: Session, post: Any, slot: Any, template: Any) -> Optional[Dict[str, Any]]:
    """PRD-251D (E6): the slot written alone once the post is saved, as PUT /posts/{id}/slot writes it
    before approval (``set_planned_for``, then the compare-and-set commit, nothing between): the hash,
    the status and an approval stay. None when written or not asked; else the failed answer."""
    from api import socials as socials_api
    from modules.socials import service
    from modules.tools.discovery.social_post_checks import slot_held
    from modules.tools.discovery.social_post_results import slot_not_set

    if slot is None:
        return None
    held = slot_held(post)  # checked before the save too; the save never moves these statuses
    why = None if held is None else f"it {held}"
    if why is None:
        status, content_hash = post.status, post.content_hash
        try:
            service.set_planned_for(post, *slot)
            socials_api._commit_unchanged(db, post, status=status, content_hash=content_hash)
        except service.SocialsError as exc:
            db.rollback()
            why = str(exc)
    return None if why is None else slot_not_set(post.to_dict(), getattr(template, "name", None), why)


def _set_format(fields: Dict[str, Any]) -> None:
    """F379: the post format ``fields`` sends, a template's format taken as the one it names."""
    from modules.tools.discovery.social_post_checks import post_format

    if "format" not in fields:
        return
    value, problem = post_format(fields["format"])
    if problem:
        raise _Refused(problem)
    fields["format"] = value


def _refuse_unknown_fields(template: Any, variables: Any) -> None:
    """F379: a field the template doesn't have is refused with the template's own fields."""
    from modules.tools.discovery.social_post_checks import unknown_fields

    problem = unknown_fields(template, variables)
    if problem:
        raise _Refused(problem)


async def _create_fields(db: Session, workspace_id: UUID, fields: Dict[str, Any], render_now: bool) -> Any:
    """``fields`` as a new post keeps them, checked as its render will check them; its template.
    A post to render with no template is refused with the templates to choose from (F379)."""
    from modules.tools.discovery.social_post_checks import TEXT_POST, needs_a_template

    chart = fields.pop("chart_report", None)
    ref = _template_ref(fields)
    template = _template(db, workspace_id, ref) if ref not in (None, "") else None
    _set_format(fields)
    if template is None and render_now and fields.get("format") != TEXT_POST:
        raise _Refused(needs_a_template(db, workspace_id, fields.get("format")))
    if "copy" in fields:
        fields["copy"] = _merged_copy({}, _copy_of(fields["copy"]))
    if "variables" in fields:
        fields["variables"] = _merged({}, _variables_of(fields["variables"]))
    if "sources" in fields:
        fields["sources"] = _merged({}, _sources_of(fields["sources"]))
    _refuse_typed_rows(template, fields.get("variables"), None)
    _refuse_unknown_fields(template, fields.get("variables"))
    if chart is not None:
        fields["variables"], fields["sources"] = await _charted(
            db, workspace_id, template, chart, fields.get("variables"), fields.get("sources")
        )
    if "variables" in fields:  # D7: an agent never un-claims a figure (the one rule, F433)
        from modules.socials.template_claims import with_template_claims

        fields["variables"] = with_template_claims(fields["variables"], _schema_claims(template))
    return template


@a_keys_social_write(CREATE)  # PRD-299 W3: a key's draft only (social_key_writes)
async def create_social_post(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """A new draft, through ``create_post``; then its planned slot when it asks for one (PRD-251D), and
    its render unless ``render`` is false or it is a text post. The answer is compact, and a refused
    render is a failed call (F379)."""
    from pydantic import ValidationError

    from api import socials as socials_api
    from modules.socials import service
    from modules.tools.discovery.social_post_checks import TEXT_POST
    from modules.tools.discovery.social_post_results import DRAFT_SAVED, planned_note

    workspace, refusal = _open(db, workspace_id)
    if refusal:
        return refusal
    actor, agent = _agent(params)
    fields = _fields(params)
    try:
        render_now = _flag(fields, "render", True)
        channels = fields.pop(CHANNELS, None)
        slot = _slot(fields)  # PRD-251D (E6): refused before the post is made
        template = await _create_fields(db, workspace_id, fields, render_now)
        body = socials_api.CreateSocialPostRequest.model_validate(
            {**fields, "template_id": template.id if template is not None else None}
        ).model_dump(by_alias=True)
        targets = _channel_targets(db, workspace_id, channels, body.get("format"))  # before anything is staged
        post = await socials_api.create_post(db, workspace_id, actor, {**body, "targets": targets}, agent=agent)
    except _Refused as exc:
        return _refused(str(exc))
    except ValidationError as exc:
        return _refused(_invalid(exc))
    except service.SocialsError as exc:
        db.rollback()
        return _refusal(exc)
    unset = _planned(db, post, slot, template)
    if unset:
        return unset
    render_now = render_now and post.format != TEXT_POST
    answer = await _answer(db, workspace, post, actor, template, render_now=render_now, message=DRAFT_SAVED)
    return planned_note(answer, slot)


async def _update_fields(db: Session, workspace_id: UUID, post: Any, fields: Dict[str, Any]) -> Any:
    """``fields`` merged into what ``post`` has, checked as its render will check them; its template."""
    from modules.documents.template_service import DocumentTemplateService

    chart = fields.pop("chart_report", None)
    ref = _template_ref(fields)
    if ref not in (None, ""):
        template = _template(db, workspace_id, ref)
        fields["template_id"] = template.id
    elif post.template_id is not None:
        template = DocumentTemplateService(db).get_template(post.template_id, workspace_id)
    else:
        template = None
    _set_format(fields)
    if "copy" in fields:
        fields["copy"] = _merged_copy(post.copy, _copy_of(fields["copy"]))
    if "variables" in fields:
        sent = _variables_of(fields["variables"])
        _refuse_typed_rows(template, sent, post.variables)
        _refuse_unknown_fields(template, sent)
        fields["variables"] = _merged(post.variables, sent)
    if "sources" in fields:
        fields["sources"] = _merged(post.sources, _sources_of(fields["sources"]))
    if chart is not None:
        fields["variables"], fields["sources"] = await _charted(
            db, workspace_id, template, chart,
            fields.get("variables", post.variables), fields.get("sources", post.sources),
        )
    if "variables" in fields or "template_id" in fields:  # D7: the one rule (F433)
        from modules.socials.template_claims import with_template_claims

        fields["variables"] = with_template_claims(fields.get("variables", post.variables), _schema_claims(template))
    return template


async def _edited(db: Session, post: Any, actor: str, agent: str, changes: Dict[str, Any], *, slot: Any,
                  render_now: bool) -> None:
    """The update's own save: its changes through ``edit_post`` (one compare-and-set commit). A call
    that changes nothing, sets no planned slot and renders nothing is refused."""
    from api import socials as socials_api

    if not changes and slot is None and not render_now:
        raise _Refused(NOTHING_TO_CHANGE)
    if changes:
        await socials_api.edit_post(db, post, actor, changes, agent=agent)


@a_keys_social_write(UPDATE)  # PRD-299 W3: a key's change to a post not yet approved (social_key_writes)
async def update_social_post(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Change a post, through ``edit_post``; then move its planned slot when it asks to (PRD-251D), and
    render it again when ``render`` is true. The answer is compact, and a refused render is a failed
    call (F379)."""
    from pydantic import ValidationError

    from api import socials as socials_api
    from modules.socials import service
    from modules.tools.discovery.social_post_results import CHANGED, planned_note

    workspace, refusal = _open(db, workspace_id)
    if refusal:
        return refusal
    actor, agent = _agent(params)
    fields = _fields(params)
    try:
        post = _post(db, workspace_id, fields.pop("post_id", None))
        render_now = _flag(fields, "render", False)
        channels = fields.pop(CHANNELS, None)
        slot = _slot(fields, post)  # PRD-251D (E6): the post's status and the time, before anything is saved
        template = await _update_fields(db, workspace_id, post, fields)
        changes = socials_api.UpdateSocialPostRequest.model_validate(fields).model_dump(
            exclude_unset=True, by_alias=True
        )
        targets = _channel_targets(db, workspace_id, channels, changes.get("format", post.format))
        changes = changes if targets is None else {**changes, "targets": targets}  # one compare-and-set commit
        await _edited(db, post, actor, agent, changes, slot=slot, render_now=render_now)
    except _Refused as exc:
        return _refused(str(exc))
    except ValidationError as exc:
        return _refused(_invalid(exc))
    except service.SocialsError as exc:
        db.rollback()
        return _refusal(exc)
    unset = _planned(db, post, slot, template)
    if unset:
        return unset
    answer = await _answer(db, workspace, post, actor, template, render_now=render_now, message=CHANGED)
    return planned_note(answer, slot)


@a_keys_social_write(SUBMIT)  # PRD-299 W3: sent by the key, never a signer from the call (social_key_writes)
async def submit_social_post(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """draft or changes_requested → needs_approval, through ``submit_post``; the
    note, when sent, tells the reviewer what to look at. A submit the owner's click ran is
    signed by who clicked (P256-FIX-SOC-4, ``owner_only.signed_by``), never by Auto alone."""
    from api import socials as socials_api
    from modules.socials import service
    from modules.tools.discovery.owner_only import signed_by

    _, refusal = _open(db, workspace_id)
    if refusal:
        return refusal
    actor = _agent(params)[0] if the_keys_actor(params) else (signed_by(params) or _agent(params)[0])
    unknown = sorted(set(_fields(params)) - SUBMIT_FIELDS)
    if unknown:
        return _refused(f"platform_submit_social_post takes post_id and note; not {', '.join(unknown)}. Nothing was sent.")
    try:
        post = _post(db, workspace_id, params.get("post_id"))
        saved = socials_api.submit_post(db, post, actor, note=params.get("note"))
    except _Refused as exc:
        return _refused(str(exc))
    except service.SocialsError as exc:
        db.rollback()
        return _refusal(exc)
    return {"success": True, "post": saved, "message": SENT_FOR_APPROVAL}


async def get_social_post(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """One post of the workspace, as GET /api/socials/posts/{id} returns it, read for an agent
    (``social_post_results.read_view``, P256-FIX-SOC-4); a server key's as ``social_post_key_view`` gives it."""
    from modules.tools.discovery.social_post_key_view import read_for_this_turn

    _, refusal = _open(db, workspace_id)
    if refusal:
        return refusal
    try:
        post = _post(db, workspace_id, params.get("post_id"))
    except _Refused as exc:
        return _refused(str(exc))
    return {"success": True, "post": read_for_this_turn(post.to_dict())}


def _statuses(value: Any) -> Optional[List[str]]:
    """One status, several (a list, or comma-separated), or none (every status)."""
    from core.models.socials import SOCIAL_POST_STATUSES

    if value in (None, "", []):
        return None
    items = value.split(",") if isinstance(value, str) else value
    if not isinstance(items, list):
        raise _Refused("status must be a list of statuses.")
    statuses = [str(item).strip() for item in items if str(item).strip()]
    unknown = [status for status in statuses if status not in SOCIAL_POST_STATUSES]
    if unknown:
        raise _Refused(f"Unknown status {', '.join(unknown)}: the statuses are {', '.join(SOCIAL_POST_STATUSES)}.")
    return statuses or None


def _limit(value: Any) -> int:
    if value is None:
        return LIST_DEFAULT_LIMIT
    number = int(value) if isinstance(value, str) and value.strip().isdigit() else value
    if isinstance(number, bool) or not isinstance(number, int) or not 1 <= number <= LIST_MAX_LIMIT:
        raise _Refused(f"limit must be a whole number from 1 to {LIST_MAX_LIMIT}.")
    return number


async def list_social_posts(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """The workspace's posts, newest first, in the statuses or the queue asked for: how many match,
    then each as a compact row saying what it still needs (F379, ``social_post_list``)."""
    from modules.socials import service
    from modules.tools.discovery.social_post_key_view import posts_for_this_turn
    from modules.tools.discovery.social_post_list import listed, queue_of

    _, refusal = _open(db, workspace_id)
    if refusal:
        return refusal
    try:
        statuses = _statuses(params.get("status"))
        limit = _limit(params.get("limit"))
        queued, keep, problem = queue_of(params.get("queue"))
        if problem:
            raise _Refused(problem)
    except _Refused as exc:
        return _refused(str(exc))
    posts = service.list_posts(db, workspace_id, statuses=statuses or queued)
    return listed(posts_for_this_turn(post.to_dict() for post in posts), keep, limit)


# ---- PRD-251B (B8, US-B204): a plan's content bank, for the research playbook ----


def _plan(db: Session, workspace_id: UUID, plan_id: Any) -> Any:
    from modules.socials import plan_store

    try:
        key = UUID(str(plan_id))
    except (TypeError, ValueError, AttributeError):
        raise _Refused(f"plan_id {plan_id!r} is not a plan's id: the research playbook's plan_id input names it.") from None
    plan = plan_store.get_plan(db, workspace_id, key)
    if plan is None:
        raise _Refused("Plan not found in this workspace.")
    return plan


async def get_social_plan(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """The plan as its research needs it: goal, audience, dates, cadence, sources, the bank's topics,
    and the workspace's history (PRD-251C C5): what it already posted, so nothing repeats."""
    from modules.socials import history, topics

    from modules.documents.brand_style import style_prompt

    workspace, refusal = _open(db, workspace_id)
    if refusal:
        return refusal
    try:
        plan = _plan(db, workspace_id, params.get("plan_id"))
    except _Refused as exc:
        return _refused(str(exc))
    keys = ("id", "name", "goal", "audience", "starts_on", "ends_on", "timezone", "cadence", "sources", "status")
    # 19 Nov 2026: "facts" says which unused topics research must give facts (topics.give_facts).
    bank = [{"title": t.title, "formats": list(t.formats or []), "used": t.used_at is not None, "facts": len(t.facts or [])}
            for t in topics.list_topics(db, plan)]
    plan_view = {key: plan.to_dict()[key] for key in keys}
    return {
        "success": True, "plan": plan_view, "bank": bank, "history": history.history(db, workspace_id),
        "brand_style": style_prompt(workspace.settings),
    }


async def get_social_plan_slots(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """P256-FIX-SOC-5 (F436): why a plan's slots are empty, one line a slot, and each plan's current
    batch (``social_plan_slots``); every active or paused plan when none is named. Read-only."""
    from modules.tools.discovery.social_plan_slots import SlotsRefused, slot_lines

    _, refusal = _open(db, workspace_id)
    if refusal:
        return refusal
    try:
        chosen = [_plan(db, workspace_id, params["plan_id"])] if params.get("plan_id") else None
        return slot_lines(db, workspace_id, chosen, params.get("from"), params.get("days"))
    except (_Refused, SlotsRefused) as exc:
        return _refused(str(exc))


def _nothing_added(refused: List[Dict[str, str]]) -> str:
    """F383 (night 11): why no topic was added, each refusal first, then how to fix it."""
    reasons = "; ".join(f'"{r["title"] or "topic " + r["index"]}": {r["reason"]}' for r in refused)
    return f"Nothing was added to the bank. {reasons}. {TOPIC_FIX}"


@a_keys_social_write(TOPICS)  # PRD-299 W3: topics recorded as the key's (social_key_writes)
async def add_social_topics(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Researched topics into the plan's bank: each added, or refused with why (no source, a
    title the bank holds, a never-say phrase). Draft-only: no post is made here."""
    from modules.socials import topics

    _, refusal = _open(db, workspace_id)
    if refusal:
        return refusal
    actor, _name = _agent(params)
    try:
        plan = _plan(db, workspace_id, params.get("plan_id"))
        added, refused = topics.add_topics(db, plan, params.get("topics"), created_by=actor, origin=topics.RESEARCH)
    except _Refused as exc:
        return _refused(str(exc))
    except topics.InvalidTopic as exc:
        db.rollback()
        return _refused(str(exc))
    db.commit()
    if not added:  # F383: six calls that added nothing each answered success
        return _refused(_nothing_added(refused), added=[], refused=refused)
    return {
        "success": True,
        "added": [{"id": str(t.id), "title": t.title} for t in added],
        "refused": refused,
        "message": f"{len(added)} added to the bank, {len(refused)} refused.",
    }


# ---- PRD-251C (C5, US-C103): the workspace's history, for research ----


def _whole(value: Any, name: str, most: int) -> Optional[int]:
    """A whole number from 1 to ``most``, or None when left out (the platform's default)."""
    if value is None:
        return None
    number = int(value) if isinstance(value, str) and value.strip().isdigit() else value
    if isinstance(number, bool) or not isinstance(number, int) or not 1 <= number <= most:
        raise _Refused(f"{name} must be a whole number from 1 to {most}.")
    return number


async def get_social_history(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """What the workspace posted, newest first (``modules/socials/history.py``). With ``went_out``
    (P256-FIX-SOC-4, F432-b): only what went out in the last ``days``, newest first by when it went
    out, each with its receipts (``modules/socials/posted.py``)."""
    from modules.socials import history

    _, refusal = _open(db, workspace_id)
    if refusal:
        return refusal
    try:
        days = _whole(params.get("days"), "days", HISTORY_MAX_DAYS)
        limit = _whole(params.get("limit"), "limit", HISTORY_MAX_LIMIT)
        went_out = _flag(dict(params), WENT_OUT, False)
    except _Refused as exc:
        return _refused(str(exc))
    posts = (_went_out(db, workspace_id, days, limit) if went_out
             else history.history(db, workspace_id, days=days, limit=limit))
    return {"success": True, "posts": posts, "count": len(posts)}


def _went_out(db: Session, workspace_id: UUID, days: Optional[int], limit: Optional[int]) -> List[Dict[str, Any]]:
    """The posts that went out in the last ``days`` (the history's own default when left out)."""
    from datetime import datetime, timedelta, timezone

    from config import config
    from modules.socials import posted

    since = datetime.now(timezone.utc) - timedelta(days=days or config.SOCIALS_HISTORY_DAYS)
    return posted.posted(db, workspace_id, since=since, limit=limit or WENT_OUT_LIMIT)
