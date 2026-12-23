"""The template tools agents and Auto read before generate_document (F346, night 10b).

``platform_list_templates`` and ``platform_get_template_schema`` (and the session
tools ``list_templates`` / ``get_template_schema``, which run them).

F346 (night 10b):

* **The list stopped at "Executive Summary".** Each template came back as an object
  with its description, social templates included (18 of them), and a chat turn
  keeps about 2,000 tokens of a tool's answer: the list was cut alphabetically and
  the owner's own templates (Invoice, Meeting Notes, anything after "E") were never
  seen. Now a template is one line (``name | format | category | makes … | id``,
  with F348's supported formats), the document templates are listed by default
  (social ones with ``format``), the count comes first, and ``name`` searches by
  part of a name.
* **A template made by POST had guessed columns.** The schema answer said a table
  was ``data.line_items`` and nothing more, so its columns were read off the
  sample data, and a template with no sample had none. Now the answer carries the
  template's ``tables`` (each one's columns, from its blocks or its schema, and the
  columns that may stay empty) with ``required_fields`` and ``fallback_fields``
  (``modules.documents.field_requirements``, F345): what blocks when empty and
  what fills itself.
* **Only an id named a template.** A name works too: ``template_name``, or a
  ``template_id`` that is not an id (matched exactly, then ignoring case).

F379 (night 11): Auto named social templates that don't exist ("instagram carousel template",
"Instagram Image"): the list without a format left the social ones out, and only a note said so.
Now it names them in one line (``social_templates``: "image: Carousel, Quote card; video: …"),
and a social template's schema gives the bare field names a post's variables take
(``post_variables``), beside ``data_fields`` (``data.<name>``, generate_document's).

F377 (night 11): a social template made for one kind of brief (``made_for``, the videos told
on a software product's screens) says so at the end of its row and in its schema answer.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

from sqlalchemy.orm import Session

TEMPLATE_ROW = "{name} | {format} | {category} | makes {makes} | {id}"
ROW_FORMAT = "name | format | category | makes (the formats generate_document may ask of it) | id"
FORMAT_JOINER = ", "
SOCIAL_NOTE = (
    "Document templates only, one per line. The social templates (for a Socials post, "
    "platform_create_social_post) are named in social_templates; pass format social_image or social_video "
    "for their rows. get_template_schema (by id or name) says what a template needs."
)
# F379 (night 11): what a Socials post's variables are, beside generate_document's data.<name> fields.
POST_VARIABLES_NOTE = (
    "For a Socials post (platform_create_social_post), send these in variables by their bare names, no "
    "\"data.\" (* needs a value); data_fields are what generate_document takes."
)
# F377: a social template made for one kind of brief says so at the end of its row.
MADE_FOR_ROW = " | made for {kind} only: pick it only when the brief is about {kind}"
NEEDS_A_TEMPLATE = "Name the template: template_id, or template_name, from platform_list_templates."


def _text(value: Any) -> Optional[str]:
    return value.strip() if isinstance(value, str) and value.strip() else None


def template_row(template: Any) -> str:
    """One template as one line of the list, with what it makes (F348's ``supported_formats``),
    and (F377) whom a social template is made for when it is not any business."""
    from core.social_templates import made_for
    from modules.documents.template_formats import supported_formats

    row = TEMPLATE_ROW.format(name=template.name, format=template.format, category=template.category,
                              makes=FORMAT_JOINER.join(supported_formats(template)), id=template.id)
    kind = made_for(getattr(template, "blocks", None))
    return f"{row}{MADE_FOR_ROW.format(kind=kind)}" if kind else row


def list_templates_answer(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """Every template of the workspace that matches: document ones unless ``format`` names one."""
    from core.social_templates import is_social_format
    from modules.documents.template_service import DocumentTemplateService

    from modules.tools.discovery.social_post_checks import social_rows, template_names

    fmt, name = _text(params.get("format")), _text(params.get("name"))
    rows = DocumentTemplateService(db).list_templates(workspace_id, format=fmt, category=_text(params.get("category")))
    if name:
        rows = [t for t in rows if name.casefold() in (t.name or "").casefold()]
    documents = rows if fmt else [t for t in rows if not is_social_format(t.format)]
    answer: Dict[str, Any] = {"success": True, "count": len(documents), "row_format": ROW_FORMAT}
    if not fmt:   # F379 (night 11): the social names too, in one line, so a post's template is never guessed
        answer = {**answer, "note": SOCIAL_NOTE, "social_templates": template_names(social_rows(rows))}
    return {**answer, "templates": [template_row(t) for t in documents]}


def _as_id(value: Optional[str]) -> Optional[UUID]:
    try:
        return UUID(value) if value else None
    except ValueError:
        return None


def find_template(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Tuple[Any, Optional[str]]:
    """The template ``params`` names (by id or by name) and ``None``, or ``None`` and why not.
    Names and ids are read as generate_document reads them (F383, ``template_lookup``)."""
    from modules.documents.template_lookup import TemplateNotFound, named_template, template_by_id
    from modules.documents.template_service import DocumentTemplateService

    service = DocumentTemplateService(db)
    ref = _text(params.get("template_id")) or _text(params.get("template_name"))
    if ref is None:
        return None, NEEDS_A_TEMPLATE
    template_id = _as_id(ref)
    try:
        if template_id is not None:
            return template_by_id(service, workspace_id, template_id), None
        return named_template(service, workspace_id, ref), None
    except TemplateNotFound as missing:
        return None, str(missing)


def _block_fields(blocks: Any) -> Tuple[List[Dict[str, Any]], List[str]]:
    """A block template's auto-resolved chips and the ``data.*`` fields the caller supplies."""
    from modules.documents.blocks import collect_variable_paths, validate_blocks
    from modules.documents.variables import CATALOG_BY_PATH

    variables: List[Dict[str, Any]] = []
    data_fields: List[str] = []
    for path in sorted(collect_variable_paths(validate_blocks(blocks))):
        if path.startswith("data."):
            data_fields.append(path)
        elif path in CATALOG_BY_PATH:
            entry = CATALOG_BY_PATH[path]
            variables.append({"path": path, "label": entry["label"], "category": entry["category"]})
    return variables, data_fields


def template_schema_answer(db: Session, workspace_id: UUID, params: Dict[str, Any]) -> Dict[str, Any]:
    """The data one template needs, its tables' columns, and what fills itself."""
    from core.social_templates import is_social_format
    from modules.documents.field_requirements import requirements_of
    from modules.documents.template_summary import social_variable_names

    template, problem = find_template(db, workspace_id, params)
    if problem:
        return {"success": False, "error": problem}
    social = is_social_format(template.format)
    variables: List[Dict[str, Any]] = []
    data_fields: List[str] = []
    if social:
        data_fields = [f"data.{name}" for name in social_variable_names(template.blocks)]
    elif template.blocks:
        variables, data_fields = _block_fields(template.blocks)
    schema = {
        "success": True,
        "id": str(template.id),
        "name": template.name,
        "format": template.format,
        "description": template.description,
        "uses_blocks": bool(template.blocks) and not social,
        "variables": variables,           # auto-resolved chips (user/company/brand/date)
        "data_fields": data_fields,       # data.* fields you must supply at generation
        **requirements_of(template),      # required_fields, fallback_fields, tables (F345/F346)
        "data_schema": template.data_schema or {},  # legacy templates
        "sample_data": template.sample_data or {},
    }
    if social:
        from modules.tools.discovery.social_post_checks import field_list
        from core.social_templates import made_for

        blocks = template.blocks if isinstance(template.blocks, dict) else {}
        schema["post_variables"] = field_list(template, limit=len(blocks.get("variables_schema") or {}))  # F379
        schema["post_variables_note"] = POST_VARIABLES_NOTE
        schema["variables_schema"] = blocks.get("variables_schema") or {}
        schema["sizes"] = blocks.get("sizes") or []
        schema["made_for"] = made_for(blocks)  # F377: "software", or None for any business
    return with_blocks(template, params, schema)


def with_blocks(template: Any, params: Dict[str, Any], schema: Dict[str, Any]) -> Dict[str, Any]:
    """PRD-299 W4: asked for (``include_blocks`` true), the schema with the template's ``blocks`` and
    ``template_content``, as ``GET /api/documents/templates/{id}`` gives them, so a caller can change it through
    platform_update_template. Its file path on the server's disk is never given: no caller of an action can use it."""
    said = params.get("include_blocks")
    if not (said is True or (isinstance(said, str) and said.strip().lower() == "true")):
        return schema
    return {**schema, "blocks": template.blocks, "template_content": template.template_content}


__all__ = ["find_template", "list_templates_answer", "template_row", "template_schema_answer", "with_blocks"]
