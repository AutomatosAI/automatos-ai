"""PRD-299 wave 4: what a server key holding ``documents:write`` sends and reads with ``platform_generate_document``.

``platform_generate_document`` makes a document from a template and files it as a Deliverable
(``handlers_document_generate``), as ``POST /api/documents/generate`` does. On a server key's turn:

- **The call is checked before anything is made or anyone asked** (``key_rule``, held on every call of a key's:
  ``key_pre_ask`` puts it there, and the handler again): ``title`` is text of 1 to ``TITLE_MAX`` characters,
  ``format`` one of ``FORMATS``, ``data`` an object of at most ``DATA_CHARS`` characters written out, ``tags``
  within the Deliverable's tag rules (``services.deliverable_tags``), and a ``template_id`` names an active template of the key's workspace; a social
  image or video names its template.
- **A social image or video waits for a person** (``key_waits``): it renders through the media-render service and
  books render seconds against the workspace's quota, which is spend. A PDF, Word or Excel document is rendered on
  the server and runs on the call.
- **What it reads back** (the handler's answer on a key's turn): the Deliverable's id, the file's name, format and size, and the
  template's id and name. Never ``share_url`` (a link to the file that needs no sign-in: on the workspace's volume a
  public link waits for a person), nor ``download_url`` or ``app_url`` (app routes behind a member's sign-in, left out
  as a Deliverable's preview link is). A key reads the file through ``platform_get_deliverable``.
- **A failure** reads in the platform's own words where it wrote them (the call's own fields, a template variable
  that did not resolve, a template not found, the month's render minutes); any other failure as ``KEY_NOT_MADE``,
  never the error behind it (the detail is in the log).
- **What it makes is the key's** (``recorded_as_the_keys``): the Deliverable's ``extra`` names the key
  (``made_by``: ``sdk:<key id>``), the only place its row has for a maker; no person's ``{{user.*}}`` values are
  filled (no user on a key's turn).

Every other turn reads the answer with its links, as the route gives them to a member.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, Mapping, Optional

from sqlalchemy import text

logger = logging.getLogger(__name__)

GENERATE = "platform_generate_document"
FORMATS = ("pdf", "docx", "xlsx", "social_image", "social_video")
SOCIAL_FORMATS = frozenset({"social_image", "social_video"})
TITLE_MAX = 255
DATA_CHARS = 200_000  # a key's data, written out as JSON: far more than any template's fields take
MADE_BY = "made_by"
LINKS = ("download_url", "app_url", "share_url")

TITLE_REFUSED = f"title must be text of 1 to {TITLE_MAX} characters. Nothing was made."
FORMAT_REFUSED = "format must be one of " + ", ".join(FORMATS) + ". Nothing was made."
DATA_REFUSED = ("data must be an object of the fields the template takes (platform_get_template_schema lists "
                "them). Nothing was made.")
TEMPLATE_ID_REFUSED = ("template_id {said!r} names no template of this workspace: platform_list_templates gives "
                       "each one's id. Nothing was made.")
SOCIAL_NEEDS_TEMPLATE = "A {fmt} is made from its template: name it by template_id or template_name. Nothing was made."
DATA_TOO_LARGE = (f"data is longer than a key may send ({DATA_CHARS} characters written out as JSON). "
                  "Nothing was made.")
RULE_UNREAD = "This call could not be checked just now, so nothing was made or asked. Try again later."
KEY_NOT_MADE = "The document could not be made just now. Nothing was filed. Try again later."

_MADE_BY_THE_KEY = text(
    "UPDATE deliverables SET extra = COALESCE(extra, '{}'::jsonb) || jsonb_build_object('made_by', CAST(:key AS text)) "
    "WHERE id = CAST(:id AS uuid) AND workspace_id = CAST(:ws AS uuid)"
)


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def on_a_keys_turn() -> bool:
    """Whether this is a server key's turn."""
    from core.security.surface import server_key_turn

    return server_key_turn()


def _title_ok(title: Any) -> bool:
    return isinstance(title, str) and 0 < len(title.strip()) and len(title) <= TITLE_MAX


def _tags_problem(raw: Any) -> Optional[str]:
    from services.deliverable_tags import TagsRefused, validated_tags

    try:
        validated_tags(raw)
    except TagsRefused as refused:
        return f"{refused} Nothing was made."
    return None


def _template_problem(db: Any, workspace_id: Any, params: Mapping[str, Any]) -> Optional[str]:
    from modules.tools.discovery.template_key_deletes import live_template

    said = params.get("template_id")
    if said not in (None, "") and live_template(db, workspace_id, said) is None:
        return TEMPLATE_ID_REFUSED.format(said=said)
    named = said not in (None, "") or params.get("template_name") not in (None, "")
    if params.get("format") in SOCIAL_FORMATS and not named:
        return SOCIAL_NEEDS_TEMPLATE.format(fmt=params.get("format"))
    return None


def call_refusal(db: Any, workspace_id: Any, params: Mapping[str, Any]) -> Optional[str]:
    """Why a key's call is refused (see the module); None when it may go on."""
    if not _title_ok(params.get("title")):
        return TITLE_REFUSED
    if params.get("format") not in FORMATS:
        return FORMAT_REFUSED
    if not isinstance(params.get("data"), dict):
        return DATA_REFUSED
    if len(json.dumps(params["data"], default=str)) > DATA_CHARS:
        return DATA_TOO_LARGE
    return _tags_problem(params.get("tags")) or _template_problem(db, workspace_id, params)


async def key_rule(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The rule a key's call is put to before anything is made or anybody asked: None when it may go on, else the
    refusal that is the call's answer. Fails closed."""
    from starlette.concurrency import run_in_threadpool

    try:
        said = await run_in_threadpool(call_refusal, db, workspace_id, dict(params or {}))
    except Exception:  # noqa: BLE001 — logged; fails closed: nothing is made or asked
        logger.exception("[generate] a key's call could not be checked")
        return _failed(RULE_UNREAD)
    return _failed(said) if said else None


def key_waits(db: Any, workspace_id: Any, action: str, params: Dict[str, Any]) -> bool:
    """Whether a key's call waits for a person: a social image or video, which spends render seconds."""
    return (params or {}).get("format") in SOCIAL_FORMATS


def failure_as_told(error: str, worded: bool) -> str:
    """What a failure reads as: the platform's own words where it wrote them (``worded``), and on a key's turn
    ``KEY_NOT_MADE`` for any other; any other turn's ``error`` as it is."""
    return error if worded or not on_a_keys_turn() else KEY_NOT_MADE


def recorded_as_the_keys(db: Any, workspace_id: Any, deliverable_id: Optional[str]) -> bool:
    """On a server key's turn, record the key (``sdk:<key id>``) as the Deliverable's maker in its ``extra`` and say
    True; on every other turn, or with no Deliverable, write nothing and say False."""
    from core.security.surface import server_key_principal

    key = server_key_principal()
    if key is None or not deliverable_id:
        return False
    db.execute(_MADE_BY_THE_KEY, {"key": key, "id": str(deliverable_id), "ws": str(workspace_id)})
    db.commit()
    return True


__all__ = ["DATA_CHARS", "DATA_TOO_LARGE", "FORMATS", "GENERATE", "KEY_NOT_MADE", "LINKS", "MADE_BY", "RULE_UNREAD",
           "SOCIAL_FORMATS",
           "call_refusal", "failure_as_told", "key_rule", "key_waits", "on_a_keys_turn", "recorded_as_the_keys"]
