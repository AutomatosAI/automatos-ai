"""
Base Channel Adapter (PRD-55 US-019)
=====================================
Abstract base class for all channel adapters.

Each platform (Telegram, Slack, Discord, etc.) subclasses
BaseChannelAdapter and implements the abstract methods to
translate platform-specific messages into RequestEnvelopes
and route them through the UniversalRouter.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional
from uuid import UUID
import logging

logger = logging.getLogger(__name__)

NO_ROUTE_REPLY = "I'm not sure how to handle that request. Please try rephrasing."
FAILED_REPLY = "Sorry, I encountered an error processing your request. Please try again."
NOT_SENT = "the reply was not sent"  # in the channel's record; the adapter logs why


def record_channel_activity(db, connection_id: Any) -> None:
    """Count one message on the channel's row and set when it last had one (``message_count``,
    ``last_activity_at``): what Settings → Channels draws as its last message. The one write of those
    columns, for a polled message (``BaseChannelAdapter._update_activity_stats``) and one that arrives by
    webhook (``api.webhooks``). Scoped to that one row. Best effort: a failed write is logged and rolled
    back, and never stops the message."""
    from datetime import datetime

    from sqlalchemy import text

    try:
        db.execute(
            text(
                "UPDATE channel_connections "
                "SET message_count = COALESCE(message_count, 0) + 1, "
                "    last_activity_at = :now, "
                "    updated_at = :now "
                "WHERE id = :conn_id"
            ),
            {"conn_id": str(connection_id), "now": datetime.utcnow()},
        )
        db.commit()
    except Exception:  # noqa: BLE001 — the count is best effort; the message goes on
        logger.exception("[Channel:%s] Failed to update activity stats", connection_id)
        db.rollback()


class RunFailed(RuntimeError):
    """The agent a message was handed to did not do the work. Its text is for the channel's record and the log,
    never for the person who wrote."""


@dataclass(frozen=True)
class Turn:
    """How one message ended: the ``reply`` its writer gets, and what the channel's record says of it.

    ``failure`` is why there is no answer, None when the message was dealt with. ``counted`` is False only for a
    message nothing took on.
    """

    reply: str
    detail: str = "ok"
    failure: Optional[str] = None
    counted: bool = True


class BaseChannelAdapter(ABC):
    """Abstract base for platform channel adapters."""

    def __init__(self, connection_id: str, workspace_id: str, config: Dict[str, Any]):
        self.connection_id = connection_id
        self.workspace_id = workspace_id
        self.config = config
        self.is_running = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @abstractmethod
    async def start(self):
        """Start listening for messages on this channel."""
        ...

    @abstractmethod
    async def stop(self):
        """Stop the adapter gracefully."""
        ...

    # ------------------------------------------------------------------
    # Messaging
    # ------------------------------------------------------------------

    @abstractmethod
    async def send_message(self, channel_id: str, text: str, **kwargs) -> bool:
        """Send a message to a specific channel/conversation; False when the platform did not take it."""
        ...

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------

    @abstractmethod
    async def test_connection(self) -> Dict[str, Any]:
        """Test if the connection credentials are valid.

        Returns a dict with at least ``{"ok": bool, "detail": str}``.
        """
        ...

    # ------------------------------------------------------------------
    # PRD-127: Attachment handling
    # ------------------------------------------------------------------

    async def upload_attachment(
        self,
        content: bytes,
        filename: str,
        mime_type: Optional[str] = None,
    ) -> Optional[str]:
        """Upload media bytes to AttachmentStore and return the attachment_id.

        Subclasses call this when they receive inbound images/files from the
        platform. Returns None on failure (logged, doesn't crash the pipeline).
        """
        try:
            from modules.attachments.store import get_attachment_store

            store = get_attachment_store()
            ref = await store.put(
                workspace_id=UUID(self.workspace_id),
                uploaded_by=f"channel:{self.connection_id}",
                filename=filename,
                content=content,
                declared_mime=mime_type,
            )
            logger.debug(
                "[Channel:%s] Uploaded attachment %s (%s bytes)",
                self.connection_id,
                ref.attachment_id,
                len(content),
            )
            return str(ref.attachment_id)
        except Exception as e:
            logger.warning(
                "[Channel:%s] Failed to upload attachment %s: %s",
                self.connection_id,
                filename,
                e,
            )
            return None

    # ------------------------------------------------------------------
    # Ingest pipeline
    # ------------------------------------------------------------------

    async def handle_message(self, platform_message: Dict[str, Any]):
        """Process an incoming platform message through the
        ingest -> route -> execute -> respond pipeline.

        1. Convert platform message to RequestEnvelope
        2. Take the turn (:meth:`_take_turn`): route the message and run the
           agent it goes to
        3. Send the turn's reply back via _send_reply(), which adds the AI
           notice (PRD-264 EUAI-03) and is the only caller of send_message()
        4. Update activity stats on the channel connection

        PRD-127: If platform_message contains 'attachment_ids' (list of UUIDs),
        they are forwarded to execute_with_prompt for multimodal resolution.
        Subclass adapters should call upload_attachment() for inbound media
        and populate this field before calling handle_message().

        PRD-142 W3-S13: Emits the ``channels`` primitive heartbeat finding
        at the terminal boundary of the turn — green when the message was
        dealt with, down when it failed. The emit is best-effort and NEVER
        raises (heartbeat must not break message handling).
        """
        try:
            envelope = self._to_envelope(platform_message)
            if not envelope:
                return

            # Lazy import to avoid circular dependency at module load
            from core.database.database import SessionLocal

            db = SessionLocal()
            try:
                turn = await self._take_turn(
                    db, envelope, platform_message, workspace_id=str(envelope.workspace_id),
                )
                turn = await self._reply_with(db, platform_message, turn, inbound_text=envelope.content)
                if turn.counted:
                    await self._update_activity_stats(db)
                if turn.failure is None:
                    self._emit_channel_heartbeat(success=True, detail=turn.detail)
                else:
                    self._emit_channel_heartbeat(success=False, detail=turn.failure)
            finally:
                db.close()

        except Exception as e:  # noqa: BLE001 — logged and recorded; one message never stops the channel
            logger.exception("[Channel:%s] Failed to handle message", self.connection_id)
            self._emit_channel_heartbeat(success=False, detail=f"{type(e).__name__}: {e}")

    async def _take_turn(
        self, db, envelope: Any, platform_message: Dict[str, Any], *, workspace_id: str,
    ) -> Turn:
        """Route the message and run what it goes to. A failure is a turn too: the person who wrote hears that
        there is no answer, without the reason, and the channel's record keeps the reason."""
        from core.routing.engine import UniversalRouter
        from services.budgets.errors import VISITOR_MESSAGE, SpendingStop

        try:
            decision = await UniversalRouter(db=db).route(envelope)
            agent_id = self._answering_agent(db, decision, workspace_id)
            if agent_id is not None:
                return Turn(await self._run_agent(
                    db, agent_id, envelope, platform_message, workspace_id=workspace_id,
                ))
        except SpendingStop as stop:
            # PRD-307: the workspace's spending limit stopped the answer; the person hears no figures.
            logger.warning("[Channel:%s] A message was not answered: %s", self.connection_id, stop)
            return Turn(VISITOR_MESSAGE, failure=f"spending_limit: {stop}")
        except Exception as e:  # noqa: BLE001 — logged; the person is told and the channel's record says why
            logger.exception("[Channel:%s] A message was not answered", self.connection_id)
            db.rollback()  # the reply and the activity count use this session next
            return Turn(FAILED_REPLY, failure=f"{type(e).__name__}: {e}")
        logger.warning("[Channel:%s] No route found for message, sending fallback", self.connection_id)
        return Turn(NO_ROUTE_REPLY, detail="no_route_fallback", counted=False)

    def _answering_agent(self, db, decision: Any, workspace_id: str) -> Optional[int]:
        """The agent the message was routed to, or None."""
        # F149: only an agent of this channel's workspace answers it.
        from core.security.workspace_scope import agent_in_workspace

        agent_id = decision.agent_id if decision else None
        return agent_id if agent_id and agent_in_workspace(db, agent_id, workspace_id) else None

    async def _reply_with(
        self, db, platform_message: Dict[str, Any], turn: Turn, *, inbound_text: Optional[str],
    ) -> Turn:
        """Send the turn's reply. One that cannot be sent makes the turn a failure, but never replaces the
        reason of a turn that had failed already."""
        try:
            sent = await self._send_reply(db, platform_message, turn.reply, inbound_text=inbound_text)
        except Exception as e:  # noqa: BLE001 — logged; the channel's record says why
            logger.exception("[Channel:%s] A reply could not be sent", self.connection_id)
            db.rollback()
            return replace(turn, failure=turn.failure or f"{type(e).__name__}: {e}")
        return turn if sent else replace(turn, failure=turn.failure or NOT_SENT)

    async def _run_agent(
        self,
        db,
        agent_id: Any,
        envelope: Any,
        platform_message: Dict[str, Any],
        *,
        workspace_id: str,
    ) -> str:
        """Run the agent on the message and return its reply text; ``RunFailed`` when the run ends in an error.

        PRD-234 S3: a Claude Code agent's mention becomes a board ticket the
        paired host runs as the user's own session; the channel hears that it
        is queued (the factory refuses cli agents by design).
        """
        from services.cli_ticket_lane import file_cli_ticket, is_cli_agent, queued_line, source_id_for

        source = envelope.source.value if hasattr(envelope.source, "value") else str(envelope.source)
        if is_cli_agent(db, agent_id):
            _text = (envelope.content or "").strip()
            _first = _text.splitlines()[0][:80] if _text else "request"
            _msg_key = platform_message.get("message_id") or platform_message.get("ts") or platform_message.get("id") or str(id(envelope))
            ticket = file_cli_ticket(
                db, workspace_id=envelope.workspace_id, agent_id=agent_id,
                title=f"{source}: {_first}", prompt=envelope.content,
                source_type="channel", source_id=source_id_for("channel", f"{self.connection_id}:{_msg_key}"),
            )
            return queued_line(ticket)

        from modules.agents.factory.agent_factory import AgentFactory
        from services.budgets.errors import BudgetExceededError, stopped_by_limit

        # PRD-127: attachment_ids from platform_message reach the factory.
        attachment_ids: List[str] = platform_message.get("attachment_ids", [])
        factory = AgentFactory(db_session=db)
        result = await factory.execute_with_prompt(
            agent=agent_id,
            prompt=envelope.content,
            context={"source": source, "workspace_id": workspace_id, "connection_id": self.connection_id},
            attachment_ids=attachment_ids if attachment_ids else None,  # PRD-127
            conversation=True,  # F182: a person's message recalls as a chat turn does
        )
        if stopped_by_limit(result):  # PRD-307: not an answer; _take_turn replies and records it
            raise BudgetExceededError(str(result.get("error") or ""))
        if (result or {}).get("status") == "error":
            raise RunFailed(str(result.get("error") or "the run gave no reason"))
        return (result or {}).get("result") or (result or {}).get("response") or (result or {}).get("content") or ""

    async def _send_reply(
        self,
        db,
        platform_message: Dict[str, Any],
        text: str,
        *,
        inbound_text: Optional[str] = None,
    ) -> bool:
        """Send ``text`` back to where ``platform_message`` came from; False when the person got nothing: the
        platform refused it, or there was no text or nowhere to send it.

        The adapter path's one outbound point (PRD-264 EUAI-03): the reply
        carries "AI assistant for {principal}." on first contact with the
        person, after the idle gap, and whenever they ask if it is a human.
        Nothing else calls :meth:`send_message` (an architecture test holds it).
        """
        reply_channel = platform_message.get("reply_channel_id") or platform_message.get("channel_id")
        if not reply_channel or not text:
            return False
        from channels.ai_notice import notice_for, record_notice_sent

        notice = await notice_for(
            db,
            workspace_id=self.workspace_id,
            connection_id=self.connection_id,
            person_id=platform_message.get("user_id") or reply_channel,
            inbound_text=inbound_text,
        )
        if await self.send_message(reply_channel, notice.apply(text)) is False:
            return False
        await record_notice_sent(notice)
        return True

    def _emit_channel_heartbeat(self, *, success: bool, detail: str = "") -> None:
        """Emit the ``channels`` primitive finding for this adapter's
        workspace (PRD-142 W3-S13). Lazy import keeps the heartbeat
        wiring opt-in at module load and avoids a circular import."""
        try:
            from channels.primitive_heartbeat import _emit_channels_primitive

            _emit_channels_primitive(
                self.workspace_id,
                success=success,
                detail=detail,
            )
        except Exception:  # noqa: BLE001 — best-effort; never break handle_message
            logger.error(
                "[Channel:%s] heartbeat emit failed", self.connection_id, exc_info=True,
            )

    async def _update_activity_stats(self, db) -> None:
        """Increment message_count and set last_activity_at on this adapter's own connection row."""
        record_channel_activity(db, self.connection_id)

    @abstractmethod
    def _to_envelope(self, platform_message: Dict[str, Any]) -> Optional["RequestEnvelope"]:
        """Convert a platform-specific message dict to a RequestEnvelope.

        Return ``None`` to silently skip messages that should be ignored
        (e.g. bot's own messages).
        """
        ...
