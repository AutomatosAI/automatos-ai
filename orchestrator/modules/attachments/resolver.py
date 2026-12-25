"""
AttachmentResolver — Convert attachment_ids to LLM content parts (PRD-127)

This is THE ONLY code path that constructs image_url parts or calls extract_text.
All other code (chat handler, planner, task executor, channel adapters) passes
attachment_ids into ContextService.build_context(), which delegates here.

CI enforcement: `rg "image_url.*url|ContentPart" orchestrator/ | grep -v resolver.py`
"""

from __future__ import annotations

import asyncio
import base64
import logging
from typing import Any, Optional
from uuid import UUID

from core.image_read import shrunk_for_read
from modules.attachments.store import (
    AttachmentNotFoundError,
    AttachmentStore,
    MediaType,
    get_attachment_store,
)
from modules.attachments.extract import extract_text, is_extraction_failure

logger = logging.getLogger(__name__)

# Default text budget: ~20k tokens * 4 chars/token = 80k chars
DEFAULT_TEXT_BUDGET_CHARS = 80_000

# Max images per request (prevent context overflow)
MAX_IMAGES_PER_REQUEST = 20

# An image under this size, of a type every vision provider reads, goes as it is (500KB).
SEND_AS_IS_BYTES = 500 * 1024

# The image types every vision provider reads as they are.
SENDABLE_IMAGE_TYPES = frozenset({"image/jpeg", "image/png", "image/gif", "image/webp"})

# A larger image, or one of another type (bmp, tiff), is made a JPEG at most this many
# pixels on its longer side: the high-resolution vision limit
# (platform.claude.com/docs/en/build-with-claude/vision), well inside every provider's
# size and pixel limits (Claude 10 MB and 8000 px a side, Bedrock 5 MB).
READ_EDGE_PX = 2576


def sendable_image(content: bytes, mime: str) -> Optional[tuple[bytes, str]]:
    """``(bytes, media type)`` of an image as it goes to a model: a small jpeg, png, gif or
    webp as it is; anything larger or of another type made a JPEG at most
    ``READ_EDGE_PX`` on its longer side; None when it can't be read (an svg)."""
    if len(content) < SEND_AS_IS_BYTES and mime in SENDABLE_IMAGE_TYPES:
        return content, mime
    return shrunk_for_read(content, mime, edge_px=READ_EDGE_PX, small_enough_bytes=SEND_AS_IS_BYTES)


# The model ids, or their prefixes, known to read images, and those known not to (``reads_pictures_by_name``).
VISION_PREFIXES = (
    "gpt-4o", "gpt-4-vision", "gpt-4-turbo", "gpt-5",
    "claude-3", "claude-sonnet-4", "claude-opus-4", "claude-haiku-4",
    "claude-sonnet-5", "claude-opus-5", "claude-haiku-5",  # PRD-310: the Claude 5 family (claude-haiku-5-5)
    "gemini", "llava", "qwen-vl", "qwen2-vl",
)
TEXT_ONLY_PREFIXES = (
    "gpt-3.5", "claude-2", "claude-instant", "deepseek", "mistral", "mixtral", "llama",
    "qwen/qwen",  # base qwen without -vl
)


def _named_by(model_lower: str, prefixes: tuple) -> bool:
    return any(model_lower.startswith(p) or f"/{p}" in model_lower for p in prefixes)


def reads_pictures_by_name(model_id: Optional[str], db_session: Any = None) -> bool:
    """Whether a model reads images, by its name: the known prefixes, then the model registry, then the
    OpenRouter cache (both with ``db_session``); an unknown model is assumed not to (logged)."""
    if not model_id:
        return False
    model_lower = model_id.lower()
    if _named_by(model_lower, VISION_PREFIXES):
        return True
    if _named_by(model_lower, TEXT_ONLY_PREFIXES):
        return False
    known = _known_to_the_catalogue(model_id, db_session) if db_session else None
    if known is not None:
        return known
    logger.warning("Unknown model '%s' — assuming no vision support", model_id)
    return False


def _known_to_the_catalogue(model_id: str, db_session: Any) -> Optional[bool]:
    """What the model registry, then the OpenRouter cache, say of the model; None when neither knows it."""
    try:
        from core.llm.model_registry import get_model_registry

        model_info = get_model_registry(db_session).get_model(model_id)
        if model_info:
            return model_info.supports_vision
    except Exception as e:  # noqa: BLE001 - logged; the cache is read next
        logger.warning("Model registry lookup failed: %s", e)
    try:
        from core.models.openrouter_cache import OpenRouterModelCache

        cached = db_session.query(OpenRouterModelCache).filter(OpenRouterModelCache.model_id == model_id).first()
        if cached:
            return cached.supports_vision or False
    except Exception as e:  # noqa: BLE001 - logged; the model is then unknown
        logger.debug("OpenRouter cache lookup failed: %s", e)
    return None


async def model_reads_pictures(model_id: Optional[str], db_session: Any = None, llm_manager: Any = None) -> bool:
    """Does the model the call goes to read images? A call to your own model server (``llm_manager``'s route):
    the row for that server decides (PRD-285 §5.7). Any other call: by name (``reads_pictures_by_name``). Both
    are read off the event loop."""
    from core.llm.model_size import route_of
    from core.llm.own_server_vision import vision_on_own_server

    on_own_server = await asyncio.to_thread(vision_on_own_server, db_session, route_of(llm_manager))
    if on_own_server is not None:
        return on_own_server
    return await asyncio.to_thread(reads_pictures_by_name, model_id or "", db_session)


def image_part(data: bytes, mime: str) -> dict:
    """An image's bytes as the inline ``image_url`` data-URL part every client reads (the Anthropic client makes it
    a base64 ``image`` block)."""
    b64 = base64.b64encode(data).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}


class VisionNotSupportedError(Exception):
    """Raised when images are attached to a text-only model."""

    def __init__(self, model_id: str):
        self.model_id = model_id
        super().__init__(
            f"Model '{model_id}' does not support vision. "
            "Please switch to a vision-capable model to process images."
        )


class AttachmentResolver:
    """
    The single conversion point from attachment_ids to LLM content parts.

    No other code in the codebase should construct image_url parts or call
    extract_text directly — all paths flow through this resolver.
    """

    def __init__(
        self,
        store: Optional[AttachmentStore] = None,
        db_session: Any = None,
    ):
        self._store = store or get_attachment_store()
        self._db_session = db_session

    async def resolve(
        self,
        attachment_ids: list[UUID],
        workspace_id: UUID,
        model_id: str,
        text_budget_tokens: int = 20_000,
        llm_manager: Any = None,
    ) -> tuple[list[dict], list[dict]]:
        """
        Convert attachment_ids into LLM content parts.

        Args:
            attachment_ids: List of attachment UUIDs to resolve
            workspace_id: Owning workspace (for isolation check)
            model_id: Target LLM model (for vision capability check)
            text_budget_tokens: Token budget for document text extraction
            llm_manager: The manager that makes the call, when known: its route names the server.
                On your own model server the row says whether the model reads images (PRD-285 §5.7).

        Returns:
            (parts, failures):
            - parts: content part dicts ready to append to a user message —
              images as ``image_url`` parts, documents as text parts. When any
              attachment could not be loaded, the LAST part is an explicit
              ``[ATTACHMENT UNAVAILABLE]`` text marker (PRD-223 S0.3) so the
              model knows — and says — what it cannot see, instead of
              inferring content from a filename.
            - failures: ``[{"attachment_id", "filename", "reason"}]`` for the
              caller to surface to the user (SSE badge / log).

        Raises:
            VisionNotSupportedError: If images attached to non-vision model
        """
        if not attachment_ids:
            return [], []

        # Fetch attachment metadata. A missing/expired attachment is a
        # FAILURE the model and user must both learn about — never a silent
        # skip (PRD-223 S0.3: silence here was the fabrication opportunity).
        failures: list[dict] = []
        refs = []
        for aid in attachment_ids:
            try:
                ref = await self._store.get(aid, workspace_id)
                refs.append(ref)
            except AttachmentNotFoundError:
                logger.warning("Attachment %s not found or expired", aid)
                failures.append({
                    "attachment_id": str(aid),
                    "filename": None,
                    "reason": "not found or expired",
                })

        if not refs and not failures:
            return [], []

        # Vision capability check
        has_images = any(r.media_type == MediaType.IMAGE for r in refs)
        if has_images:
            supports_vision = await self._vision_supported(model_id, llm_manager)
            if not supports_vision:
                raise VisionNotSupportedError(model_id)

        # Enforce image count limit
        image_refs = [r for r in refs if r.media_type == MediaType.IMAGE]
        if len(image_refs) > MAX_IMAGES_PER_REQUEST:
            logger.warning(
                "Too many images (%d > %d) — truncating",
                len(image_refs),
                MAX_IMAGES_PER_REQUEST,
            )
            for dropped in image_refs[MAX_IMAGES_PER_REQUEST:]:
                failures.append({
                    "attachment_id": str(dropped.attachment_id),
                    "filename": dropped.filename,
                    "reason": f"over the {MAX_IMAGES_PER_REQUEST}-image limit",
                })
            # Keep first N images, all documents
            refs = image_refs[:MAX_IMAGES_PER_REQUEST] + [
                r for r in refs if r.media_type != MediaType.IMAGE
            ]

        # Build content parts. A part that fails to build is a failure the
        # model must be told about — not a silent drop.
        parts: list[dict] = []
        budget_chars = text_budget_tokens * 4  # ~4 chars/token estimate

        for ref in refs:
            if ref.media_type == MediaType.IMAGE:
                part = await self._resolve_image(ref, workspace_id)
                if part:
                    parts.append(part)
                else:
                    failures.append({
                        "attachment_id": str(ref.attachment_id),
                        "filename": ref.filename,
                        "reason": "image could not be loaded",
                    })
            else:
                part, chars_used = await self._resolve_document(
                    ref, workspace_id, budget_chars
                )
                if part:
                    parts.append(part)
                    budget_chars -= chars_used
                else:
                    failures.append({
                        "attachment_id": str(ref.attachment_id),
                        "filename": ref.filename,
                        "reason": "text could not be extracted",
                    })

        if failures:
            parts.append(build_unavailable_marker(failures))

        return parts, failures

    async def _vision_supported(self, model_id: str, llm_manager: Any = None) -> bool:
        """Does the model the call goes to read images? (``model_reads_pictures``)."""
        return await model_reads_pictures(model_id, self._db_session, llm_manager)

    async def _check_vision_support(self, model_id: str) -> bool:
        """Whether the model reads images, by its name (``reads_pictures_by_name``)."""
        return reads_pictures_by_name(model_id, self._db_session)

    async def _resolve_image(
        self, ref: "AttachmentRef", workspace_id: UUID
    ) -> Optional[dict]:
        """
        Resolve an image attachment to an inline ``image_url`` data-URL part.

        The bytes always go inline (``sendable_image``: a large photo is made a JPEG of
        at most ``READ_EDGE_PX`` first). A signed link failed every way a camera photo
        goes (23 Oct 2026): the local edition's ``http://localhost`` store no provider
        can fetch, a link expiring after 15 minutes of a tool loop, Bedrock and Gemini
        leaving a linked image out, and a 48 MP photo or a bmp the provider refuses. An
        image that can't be read is None, which the caller reports as a failure.
        """
        try:
            content = await self._store.open(ref.attachment_id, workspace_id)
            image = await asyncio.to_thread(sendable_image, content, ref.mime)
        except Exception:
            logger.exception("Failed to resolve image %s", ref.attachment_id)
            return None
        if image is None:
            logger.warning("Image %s (%s) could not be read to send to the model", ref.attachment_id, ref.mime)
            return None
        return image_part(*image)

    async def _resolve_document(
        self, ref: "AttachmentRef", workspace_id: UUID, budget_chars: int
    ) -> tuple[Optional[dict], int]:
        """
        Resolve a document attachment to a text content part.

        Returns (content_part, chars_used) tuple.
        """
        if budget_chars <= 0:
            logger.warning(
                "Text budget exhausted — skipping document %s", ref.filename
            )
            return None, 0

        try:
            content = await self._store.open(ref.attachment_id, workspace_id)
            text = await asyncio.to_thread(
                extract_text, content, ref.mime, ref.filename, max_chars=budget_chars
            )

            if not text or is_extraction_failure(text):
                # Extraction failed or empty — the caller records this as a
                # failure and the model is told via build_unavailable_marker.
                return None, 0

            formatted = f"### {ref.filename}\n\n{text}"
            return {"type": "text", "text": formatted}, len(formatted)
        except Exception as e:
            logger.error(
                "Failed to resolve document %s: %s", ref.attachment_id, e
            )
            return None, 0


# Type hint forward reference
from modules.attachments.store import AttachmentRef  # noqa: E402


def build_unavailable_marker(failures: list[dict]) -> dict:
    """Text part telling the model exactly which attachments it does NOT have.

    PRD-223 S0.3: a message that references a file whose content never
    arrived reads, to the model, like a file it should know — the engineered
    fabrication opportunity from the 2026-07-31 incident. State the gap
    explicitly and instruct honesty.
    """
    lines = []
    for failure in failures:
        name = failure.get("filename") or f"attachment {failure.get('attachment_id', 'unknown')}"
        lines.append(f"- {name}: {failure.get('reason', 'could not be loaded')}")
    return {
        "type": "text",
        "text": (
            "[ATTACHMENT UNAVAILABLE]\n"
            "The following attached file(s) could NOT be loaded into this conversation:\n"
            + "\n".join(lines)
            + "\nYou do NOT have the contents of these files. Do not infer their "
            "contents from filenames, and do not claim to have read them. If the "
            "user asks about them, say you can see the reference but do not have "
            "the contents."
        ),
    }


def build_vision_unavailable_marker() -> dict:
    """Text part telling the model the turn's images were not shown to it, because the model answering can't read
    images (PRD-310: the ATOM path used to drop them unsaid)."""
    return {
        "type": "text",
        "text": (
            "[ATTACHMENT UNAVAILABLE]\n"
            "The image(s) attached to this message were NOT shown to you: the model answering this turn "
            "can't read images. Do not guess what they show. If the user asks about them, say you can see "
            "that an image was attached but not its contents."
        ),
    }


def inject_parts_into_last_user_message(
    messages: list[dict], parts: list[dict]
) -> list[dict]:
    """
    Inject content parts into the last user message.

    Converts `content: str` to `content: [{type: "text", text: ...}, *parts]`.
    A blank string (a photo sent with no caption) adds no text part: the content
    is the parts alone, as Anthropic answers 400 to an empty text block.

    Args:
        messages: List of message dicts (modified in place)
        parts: Content parts to inject

    Returns:
        The modified messages list
    """
    if not parts or not messages:
        return messages

    # Find last user message (search backwards)
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "user":
            msg = messages[i]
            content = msg.get("content")

            if isinstance(content, str):
                # Convert string to parts list; a blank caption adds no text part
                caption = [{"type": "text", "text": content}] if content.strip() else []
                msg["content"] = caption + parts
            elif isinstance(content, list):
                # Append to existing parts list
                msg["content"] = content + parts
            else:
                # No content — set parts directly
                msg["content"] = parts

            return messages

    # No user message found — append as new message
    messages.append({"role": "user", "content": parts})
    return messages
