"""
Widget Email API (US-012)
=========================

Backend API endpoints for the email widget.  Proxies Gmail / Outlook
operations through Composio so the frontend never talks to mail providers
directly.

All endpoints require workspace auth via ``get_request_context_hybrid``.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from email.utils import getaddresses
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from api.widget_email_attachment import (
    INVALID_LINK,
    NOT_CONNECTED,
    UNREADABLE,
    AttachmentError,
    attachment_file,
    download_headers,
    safe_content_type,
    safe_filename,
)
from core.auth.dependencies import RequestContext
from core.auth.workspace_permission import require_workspace_permission
from core.auth.hybrid import get_request_context_hybrid
from core.composio.entity_manager import EntityManager
from core.composio.gmail_attachments import (
    GET_ATTACHMENT_ACTION,
    GMAIL_APP,
    is_gmail_attachment_id,
    is_gmail_message_id,
)
from core.database.database import get_db
from core.workspaces.audit_route import records
from modules.tools.formatting.email_attachments import extract_attachments
from modules.tools.formatting.schema_detector import GenericDataExtractor

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/emails", tags=["Widget Emails"])

REPLY_ACTION = "GMAIL_REPLY_TO_THREAD"
READ_MESSAGE_ACTION = "GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID"
HEADERS_ONLY = "metadata"  # that action's format without the email's text
WHOLE_EMAIL = "full"  # and the one with its text and files
EMAIL_LIST_KEYS = ("messages", "emails", "data", "value")  # where a provider's answer puts its list of emails
EMAIL_UNREAD = "The reply was not sent: the email it answers could not be read ({reason})."
REPLY_TARGET_UNKNOWN = "The reply was not sent: the email it answers doesn't say its thread or its sender."


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class EmailAddress(BaseModel):
    email: str
    name: Optional[str] = None


class EmailAttachment(BaseModel):
    filename: str
    mime_type: Optional[str] = None
    size: Optional[int] = None
    url: Optional[str] = Field(None, description="The provider's link, or this API's own path for a Gmail attachment")


class EmailSummary(BaseModel):
    """Lightweight representation returned by the list endpoint."""

    id: str
    thread_id: Optional[str] = None
    subject: Optional[str] = None
    snippet: Optional[str] = None
    from_address: Optional[EmailAddress] = None
    to_addresses: List[EmailAddress] = Field(default_factory=list)
    date: Optional[str] = None
    is_read: bool = True
    has_attachments: bool = False
    labels: List[str] = Field(default_factory=list)


class EmailDetail(EmailSummary):
    """Full email body returned by the single-email endpoint."""

    body_text: Optional[str] = None
    body_html: Optional[str] = None
    cc_addresses: List[EmailAddress] = Field(default_factory=list)
    bcc_addresses: List[EmailAddress] = Field(default_factory=list)
    attachments: List[EmailAttachment] = Field(default_factory=list)
    in_reply_to: Optional[str] = None
    references: Optional[str] = None


class EmailListResponse(BaseModel):
    emails: List[EmailSummary]
    total: int
    next_page_token: Optional[str] = None
    provider: str = "composio"


class EmailDetailResponse(BaseModel):
    email: EmailDetail
    provider: str = "composio"


class SendEmailRequest(BaseModel):
    to: List[str] = Field(..., min_length=1)
    subject: str = Field(..., min_length=1, max_length=998)
    body: str = Field(..., min_length=1)
    cc: List[str] = Field(default_factory=list)
    bcc: List[str] = Field(default_factory=list)
    is_html: bool = False


class SendEmailResponse(BaseModel):
    success: bool
    message_id: Optional[str] = None
    thread_id: Optional[str] = None
    error: Optional[str] = None


class ReplyEmailRequest(BaseModel):
    body: str = Field(..., min_length=1)
    thread_id: Optional[str] = Field(None, description="The email's thread; read from the email when left out")
    recipient_email: Optional[str] = Field(None, description="Who to answer; the email's sender when left out")
    cc: List[str] = Field(default_factory=list)
    bcc: List[str] = Field(default_factory=list)
    is_html: bool = False


class ReplyEmailResponse(BaseModel):
    success: bool
    message_id: Optional[str] = None
    thread_id: Optional[str] = None
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _execute_email_action(
    ctx: RequestContext, action: str, params: Dict[str, Any]
) -> Dict[str, Any]:
    """Route a widget email action through the platform SPINE (PRD-192 S5).

    Previously these endpoints called the raw Composio client — no policy
    gate, no budget admission, no Art.12 audit row, no telemetry. They now
    dispatch through the same ``UnifiedToolExecutor`` chokepoint as every
    other tool, as the ``composio_execute`` meta-tool (the per-action name
    rides in ``action``), with the HUMAN-DIRECT actor marker: a user clicking
    Send in the widget IS the approval, so the route gate treats the ask as
    satisfied (locked #6) while budget admission and the audit row still
    apply. Agent-initiated calls on this integration carry no marker and
    still ask. Returns the executor's ``{success, data, error}`` envelope —
    the same shape the endpoints already parse.
    """
    from modules.tools.tool_router import execute_tool

    return await execute_tool(
        "composio_execute",
        {"action": action, "params": params},
        agent_id=0,  # no agent — a human-direct API request
        workspace_id=ctx.workspace_id,
        caller_context={
            "actor_type": "user_direct",
            "user_id": getattr(ctx.user, "id", None),
            "auth_type": ctx.auth_type,
            "surface": "widget_email",
        },
    )


async def _told_if_an_agent_asked(request: Request, db: Session, ctx: RequestContext, action: str,
                                  params: Dict[str, Any]) -> Dict[str, Any]:
    """PRD-264 EUAI-07: the send's params with the AI line at the top of its body when an
    agent's ``http_request`` tool made the request (``modules/tools/execution/agent_request``);
    a person's own Send is unchanged. The public name is read off the event loop."""
    from modules.tools.discovery.send_notice import told_if_an_agent_asked

    return await run_in_threadpool(told_if_an_agent_asked, request.headers, db, ctx.workspace_id, action, params)


class ReplyNotSent(Exception):
    """Why a reply was not sent, in the words the person sees."""


def _provider_fields(result: Dict[str, Any]) -> Dict[str, Any]:
    """What the mail provider answered, out of the envelopes Composio puts around it; {} when there is none."""
    data = result.get("data")
    while isinstance(data, dict) and isinstance(data.get("data"), dict):
        data = data["data"]
    return data if isinstance(data, dict) else {}


def _payload_header(email: Dict[str, Any], name: str) -> Optional[str]:
    """One header of Gmail's raw message, by its lower-case name."""
    payload = email.get("payload")
    headers = (payload.get("headers") if isinstance(payload, dict) else None) or []
    return next((h.get("value") for h in headers if isinstance(h, dict) and str(h.get("name")).lower() == name), None)


def _sender_address(email: Dict[str, Any]) -> Optional[str]:
    """The bare address a Gmail message came from ("Ana <ana@example.com>" is written with or without a name)."""
    sender = str(email.get("sender") or email.get("from") or _payload_header(email, "from") or "")
    address = sender[sender.rfind("<") + 1:].strip().rstrip(">")
    return address if "@" in address and not re.search(r"\s", address) else None


async def _reply_target(ctx: RequestContext, email_id: str, payload: ReplyEmailRequest) -> Tuple[str, str]:
    """The thread the reply goes in and who it goes to: what the caller said, else what the email says."""
    if payload.thread_id and payload.recipient_email:
        return payload.thread_id, payload.recipient_email
    result = await _execute_email_action(
        ctx, READ_MESSAGE_ACTION, {"message_id": email_id, "format": HEADERS_ONLY})
    if not result.get("success"):
        raise ReplyNotSent(EMAIL_UNREAD.format(reason=result.get("error") or "the mail provider gave no reason"))
    email = _provider_fields(result)
    thread_id = payload.thread_id or email.get("threadId")
    recipient = payload.recipient_email or _sender_address(email)
    if not (thread_id and recipient):
        raise ReplyNotSent(REPLY_TARGET_UNKNOWN)
    return str(thread_id), recipient


def _reply_params(payload: ReplyEmailRequest, thread_id: str, recipient: str) -> Dict[str, Any]:
    """The reply action's parameters."""
    return {
        "thread_id": thread_id,
        "recipient_email": recipient,
        "message_body": payload.body,
        **({"cc": payload.cc} if payload.cc else {}),
        **({"bcc": payload.bcc} if payload.bcc else {}),
        **({"is_html": True} if payload.is_html else {}),
    }


def _get_entity_id(db: Session, workspace_id: UUID) -> str:
    """Resolve the Composio entity_id for a workspace, or raise 404."""
    manager = EntityManager(db)
    entity = manager.get_entity_by_workspace(workspace_id)
    if not entity or not entity.get("composio_entity_id"):
        raise HTTPException(
            status_code=404,
            detail="No Composio entity found for this workspace. Connect a mail provider first.",
        )
    return entity["composio_entity_id"]


def _written_addresses(line: str) -> List[EmailAddress]:
    """The people on one line of a mail header ("Ana <ana@example.com>, bo@example.com"); the line itself when it
    holds no address."""
    people = [EmailAddress(email=address, name=name or None) for name, address in getaddresses([line]) if "@" in address]
    return people or [EmailAddress(email=line)]


def _addresses(said: Any) -> List[EmailAddress]:
    """Who an address field names: Gmail's line of them, Outlook's objects, or a list of either."""
    people: List[EmailAddress] = []
    for entry in said if isinstance(said, list) else [said]:
        if isinstance(entry, dict):
            address = entry.get("emailAddress", entry)
            people.append(EmailAddress(
                email=address.get("address", address.get("email", "")),
                name=address.get("name"),
            ))
        elif isinstance(entry, str) and entry.strip():
            people.extend(_written_addresses(entry))
    return people


def _parse_email_summary(raw: Dict[str, Any]) -> EmailSummary:
    """Best-effort parse of a Composio Gmail/Outlook email into our model."""
    # Gmail returns: messageId, threadId, sender, to, subject, messageTimestamp, labelIds, attachmentList, or its
    # raw message: id, threadId, snippet, payload.headers, labelIds
    # Outlook returns: id, subject, bodyPreview, from, toRecipients, receivedDateTime
    senders = _addresses(raw.get("from") or raw.get("sender") or _payload_header(raw, "from"))
    raw_labels = raw.get("labelIds") or raw.get("categories") or []
    labels = [str(lbl) for lbl in raw_labels] if isinstance(raw_labels, list) else []

    return EmailSummary(
        id=str(raw.get("id") or raw.get("messageId") or ""),
        thread_id=raw.get("threadId") or raw.get("conversationId"),
        subject=raw.get("subject") or _payload_header(raw, "subject"),
        snippet=raw.get("snippet") or raw.get("bodyPreview"),
        from_address=senders[0] if senders else None,
        to_addresses=_addresses(raw.get("toRecipients") or raw.get("to") or _payload_header(raw, "to")),
        date=raw.get("date") or raw.get("receivedDateTime") or raw.get("messageTimestamp") or raw.get("internalDate"),
        is_read=raw.get("isRead", not ("UNREAD" in labels)),
        has_attachments=bool(raw.get("hasAttachments") or raw.get("attachmentList")),
        labels=labels,
    )


def _listed_emails(result: Dict[str, Any]) -> Tuple[List[EmailSummary], Optional[str]]:
    """The emails a provider's answer lists, and the token of its next page when there is one."""
    data = result.get("data")
    fields = _provider_fields(result)
    listed = data if isinstance(data, list) else next((fields[key] for key in EMAIL_LIST_KEYS if fields.get(key)), [])
    emails = [_parse_email_summary(raw) for raw in listed if isinstance(raw, dict)]
    return emails, fields.get("nextPageToken") or fields.get("next_page_token")


def _bodies(raw: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    """The email's text or its HTML, whichever it was written in, told apart as for the chat's email widget."""
    body = raw.get("messageText") or raw.get("body")
    read = next(iter(GenericDataExtractor.extract_emails({"messages": [{**raw, "body": body}]})), {})
    html = read.get("bodyHtml")
    return (None, html) if html else (read.get("body"), None)


def _parse_email_detail(raw: Dict[str, Any]) -> EmailDetail:
    """Parse a full email response into our detail model."""
    summary = _parse_email_summary(raw)
    body_text, body_html = _bodies(raw)
    attachments = [
        EmailAttachment(
            filename=att["filename"],
            mime_type=att["mimeType"],
            size=att["size"],
            url=att["downloadUrl"] or att.get("downloadPath"),
        )
        for att in extract_attachments(raw) or []
    ]
    return EmailDetail(
        **summary.model_dump(exclude={"has_attachments"}),
        has_attachments=summary.has_attachments or bool(attachments),
        body_text=body_text,
        body_html=body_html,
        cc_addresses=_addresses(raw.get("ccRecipients") or raw.get("cc") or _payload_header(raw, "cc")),
        bcc_addresses=_addresses(raw.get("bccRecipients") or raw.get("bcc") or _payload_header(raw, "bcc")),
        attachments=attachments,
        in_reply_to=raw.get("inReplyTo") or raw.get("in_reply_to") or _payload_header(raw, "in-reply-to"),
        references=raw.get("references") or _payload_header(raw, "references"),
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.get("", response_model=EmailListResponse)
async def list_emails(
    limit: int = Query(20, ge=1, le=100),
    page_token: Optional[str] = Query(None, description="Pagination token from previous response"),
    query: Optional[str] = Query(None, description="Search filter (e.g. 'is:unread')"),
    label: Optional[str] = Query(None, description="Label/folder filter (e.g. 'INBOX')"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> EmailListResponse:
    """List emails from the connected Gmail or Outlook account via Composio."""
    _get_entity_id(db, ctx.workspace_id)  # 404 early when email isn't connected

    # Build Composio action params.  GMAIL_FETCH_EMAILS is the standard action.
    params: Dict[str, Any] = {"max_results": limit}
    if page_token:
        params["page_token"] = page_token
    if query:
        params["query"] = query
    if label:
        params["label_ids"] = [label]

    try:
        result = await _execute_email_action(ctx, "GMAIL_FETCH_EMAILS", params)
    except Exception as exc:
        logger.error("Composio GMAIL_FETCH_EMAILS failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"Email provider error: {exc}")

    if not result.get("success"):
        error_msg = result.get("error", "Unknown error fetching emails")
        logger.warning("list_emails failed: %s", error_msg)
        raise HTTPException(status_code=502, detail=error_msg)

    emails, next_token = _listed_emails(result)
    return EmailListResponse(
        emails=emails,
        total=len(emails),
        next_page_token=next_token,
        provider="composio",
    )


def _gmail_connected(db: Session, workspace_id: UUID) -> bool:
    """Whether this workspace's own Composio entity has an active Gmail connection."""
    apps = EntityManager(db).get_connected_apps(workspace_id)
    return GMAIL_APP in {str(app).upper().strip() for app in apps}


@router.get("/attachments/gmail/{message_id}/{attachment_id}")
async def download_gmail_attachment(
    message_id: str,
    attachment_id: str,
    filename: Optional[str] = Query(None, max_length=1024, description="The name to save the file under"),
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> Response:
    """One attachment of a Gmail message in the caller's workspace, as a download.

    Gmail attachments carry no URL: the bytes come from Composio's Gmail
    get-attachment action on the workspace's own connection, through the spine
    like every widget email call. Only Gmail-shaped ids are taken; the response
    is always ``Content-Disposition: attachment`` with a sanitised name, a safe
    Content-Type and the size cap (``api/widget_email_attachment.py``).
    """
    if not (is_gmail_message_id(message_id) and is_gmail_attachment_id(attachment_id)):
        raise HTTPException(status_code=400, detail=INVALID_LINK)
    name = safe_filename(filename)
    if not await run_in_threadpool(_gmail_connected, db, ctx.workspace_id):
        raise HTTPException(status_code=404, detail=NOT_CONNECTED)
    params = {"message_id": message_id, "attachment_id": attachment_id, "file_name": name}
    try:
        result = await _execute_email_action(ctx, GET_ATTACHMENT_ACTION, params)
        data, mimetype = await attachment_file(result)
    except AttachmentError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from None
    except Exception:
        logger.exception("[EmailAttachment] %s failed for workspace %s", GET_ATTACHMENT_ACTION, ctx.workspace_id)
        raise HTTPException(status_code=502, detail=UNREADABLE) from None
    return Response(content=data, media_type=safe_content_type(mimetype, name), headers=download_headers(name))


@router.get("/{email_id}", response_model=EmailDetailResponse)
async def get_email(
    email_id: str,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> EmailDetailResponse:
    """Return a single email by its provider ID."""
    _get_entity_id(db, ctx.workspace_id)  # 404 early when email isn't connected

    try:
        result = await _execute_email_action(
            ctx, READ_MESSAGE_ACTION, {"message_id": email_id, "format": WHOLE_EMAIL})
    except Exception as exc:
        logger.exception("Composio %s failed", READ_MESSAGE_ACTION)
        raise HTTPException(status_code=502, detail=f"Email provider error: {exc}") from exc

    if not result.get("success"):
        error_msg = result.get("error") or "Unknown error fetching email"
        logger.warning("get_email(%s) failed: %s", email_id, error_msg)
        raise HTTPException(status_code=502, detail=error_msg)

    email = _parse_email_detail(_provider_fields(result))
    if not email.id:
        email.id = email_id

    return EmailDetailResponse(email=email, provider="composio")


@router.post("", response_model=SendEmailResponse, dependencies=[Depends(require_workspace_permission("agents:execute"))])
@records("email:sent", "email", attempts=True)
async def send_email(
    payload: SendEmailRequest,
    request: Request,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> SendEmailResponse:
    """Send a new email via the connected mail provider.

    PRD-192 S5: an external side-effect on the spine — the user's click IS the
    approval (human-direct rule), budget admission + the audit row still apply.
    """
    _get_entity_id(db, ctx.workspace_id)  # 404 early when email isn't connected

    params: Dict[str, Any] = {
        "recipient_email": payload.to[0] if len(payload.to) == 1 else payload.to,
        "subject": payload.subject,
        "body": payload.body,
    }
    if payload.cc:
        params["cc"] = payload.cc
    if payload.bcc:
        params["bcc"] = payload.bcc
    if payload.is_html:
        params["is_html"] = True
    params = await _told_if_an_agent_asked(request, db, ctx, "GMAIL_SEND_EMAIL", params)  # PRD-264 EUAI-07

    try:
        result = await _execute_email_action(ctx, "GMAIL_SEND_EMAIL", params)
    except Exception as exc:
        logger.error("Composio GMAIL_SEND_EMAIL failed: %s", exc)
        return SendEmailResponse(success=False, error=str(exc))

    if not result.get("success"):
        return SendEmailResponse(
            success=False,
            error=result.get("error", "Failed to send email"),
        )

    data = _provider_fields(result)
    return SendEmailResponse(
        success=True,
        message_id=data.get("id") or data.get("messageId") or data.get("message_id"),
        thread_id=data.get("threadId") or data.get("thread_id"),
    )


@router.post("/{email_id}/reply", response_model=ReplyEmailResponse, dependencies=[Depends(require_workspace_permission("agents:execute"))])
@records("email:replied", "email", id="email_id", attempts=True)
async def reply_to_email(
    email_id: str,
    payload: ReplyEmailRequest,
    request: Request,
    ctx: RequestContext = Depends(get_request_context_hybrid),
    db: Session = Depends(get_db),
) -> ReplyEmailResponse:
    """Reply to an existing email thread. The caller names the thread and who to answer; what it leaves out
    is read from the email itself, and a reply whose thread or recipient stays unknown is not sent.

    PRD-192 S5: an external side-effect on the spine — human-direct rule
    applies (the click is the approval); budget + audit still fire.
    """
    _get_entity_id(db, ctx.workspace_id)  # 404 early when email isn't connected

    try:
        thread_id, recipient = await _reply_target(ctx, email_id, payload)
        params = await _told_if_an_agent_asked(  # PRD-264 EUAI-07
            request, db, ctx, REPLY_ACTION, _reply_params(payload, thread_id, recipient))
        result = await _execute_email_action(ctx, REPLY_ACTION, params)
    except ReplyNotSent as unsent:
        logger.warning("A reply was not sent: %s", unsent)
        return ReplyEmailResponse(success=False, error=str(unsent))
    except Exception as exc:  # noqa: BLE001 — logged; the person is told the reply did not go
        logger.exception("Composio %s failed", REPLY_ACTION)
        return ReplyEmailResponse(success=False, error=str(exc))

    if not result.get("success"):
        return ReplyEmailResponse(
            success=False,
            error=result.get("error") or "Failed to reply to email",
        )

    data = _provider_fields(result)
    return ReplyEmailResponse(
        success=True,
        message_id=data.get("id") or data.get("messageId") or data.get("message_id"),
        thread_id=data.get("threadId") or data.get("thread_id"),
    )
