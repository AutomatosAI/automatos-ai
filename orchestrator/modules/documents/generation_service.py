"""
Document Generation Service (PRD-63).

Generates PDF (WeasyPrint), DOCX (python-docx-template), and XLSX (XlsxWriter)
documents from templates + data, and (PRD-251 S1.2) social_image / social_video
files: a social template is rendered by the media-render service
(:meth:`DocumentGenerationService.generate_social`), never by WeasyPrint.

Files are generated locally then uploaded to S3 for persistent storage.
On Railway (ephemeral containers) the local file vanishes after the request,
so S3 is the source of truth for downloads.
"""

import asyncio
import functools
import logging
import mimetypes
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence
from uuid import UUID, uuid4

import jinja2
from jinja2.sandbox import SandboxedEnvironment
from sqlalchemy.orm import Session

from modules.documents.url_fetcher import _safe_url_fetcher  # PRD-156 S4: the SSRF guard
from api.content_disposition import content_disposition
from config import config
from core.database.read_release import release_if_read_only
from core.media_render_bundle import build_bundle, with_template_inputs
from core.media_render_client import MediaRenderClient
from core.media_render_quota import book_render_seconds, declared_seconds, release_render, reserve_render, sessions_for
from core.music_credit import MusicCredit, credit_for_render
from core.social_templates import (
    SOCIAL_IMAGE,
    SOCIAL_VIDEO,
    InvalidVariableValues,
    is_social_format,
    resolve_variables,
    still_moments,
    validate_social_blocks,
)
from core.storage import ensure_bucket, get_public_s3_client, get_s3_client, is_storage_configured
from core.models.core import DocumentTemplate
from core.models.workspaces import Workspace
from modules.documents.models import GeneratedDocument, UnresolvedDeliverableError
from modules.documents.template_service import DocumentTemplateService
from modules.documents.brand_kit import get_brand_kit
from modules.documents.brand_fonts import brand_kit_for_media_render
from modules.documents.legacy_jinja import legacy_brand, with_document_filters
from modules.documents.blocks import (
    legacy_render_data, collect_variable_paths, render_document_docx, render_document_html, validate_blocks,
)
from modules.documents.variables import VariableResolver
from modules.documents.xlsx_render import write_xlsx
from modules.documents.brand_signing import a_document_is_signed
from modules.documents.currency_notice import unpriced_amounts_are_said
from modules.documents.embedded_charts import embed_charts
from modules.documents.deliverable_extra import deliverable_extra, the_parties_are_remembered
from modules.documents.data_coverage import template_for, unused_data_keys
from modules.documents.legacy_guard import legacy_fields_are_required
from modules.documents.letterhead import fallback_blocks
from modules.documents.template_formats import refuse_unsupported_format
from modules.documents.pdf_writer import on_the_pdf_thread, write_pdf
from modules.documents.template_files import restore_template_file
from modules.documents.workspace_documents import copy_when_registered
from modules.documents.kit_dates import dates_follow_the_kit  # F383: ISO dates print in the kit's style
from modules.documents.marked_documents import ai_documents_are_marked, marked_before_it_is_kept  # PRD-264 EUAI-09

logger = logging.getLogger(__name__)

# Base directory for generated documents
GENERATED_DIR = config.DOCUMENT_STORAGE_DIR

# PRD-242 S4: a share link is a presigned URL on the S3 persistence copy — the
# only link that works for someone who cannot sign in (an emailed report). S3
# caps SigV4 presigns at 7 days.
SHARE_LINK_TTL_SECONDS = 7 * 24 * 3600
DELIVERABLES_APP_PATH = "/deliverables?tab=outputs"


def deliverables_app_url() -> str:
    """Absolute link to the Deliverables feed for messages that leave the app."""
    return f"{(config.FRONTEND_URL or '').rstrip('/')}{DELIVERABLES_APP_PATH}"


# PRD-251 S1.2: a social template renders to one file through media-render.
SOCIAL_LANE = "social"
SOCIAL_FILE_TYPES = {SOCIAL_IMAGE: "png", SOCIAL_VIDEO: "mp4"}
# The render's reference and its media-lane booking: which template rendered it.
SOCIAL_EXECUTION_PREFIX = "document_template:"


def _rendered_seconds(record: dict) -> float:
    """The seconds a finished render delivered, what the quota counts (0 for a still)."""
    durations = [
        output.get("duration")
        for output in (record.get("outputs") or [])
        if isinstance(output, dict)
    ]
    return float(sum(d for d in durations if isinstance(d, (int, float)) and not isinstance(d, bool)))


class DocumentGenerationService:
    """Generates documents from templates + data."""

    def __init__(self, db: Session, workspace_id: UUID = None):
        self.db = db
        self.workspace_id = workspace_id
        self.template_service = DocumentTemplateService(db)
        # PRD-156 S4: SandboxedEnvironment blocks SSTI (e.g. accessing __globals__
        # via cycler/class chains) in user-authored template content. F347: ``| amount``.
        self._jinja_env = with_document_filters(SandboxedEnvironment(autoescape=True))

    # ------------------------------------------------------------------
    # Public dispatch
    # ------------------------------------------------------------------

    @ai_documents_are_marked  # PRD-264 EUAI-09: an agent's document carries the AI mark (none named a person)
    @the_parties_are_remembered  # F354: who the document is for rides to its Deliverable
    @unpriced_amounts_are_said  # F367: amounts that print with no currency sign (the kit has none) are named
    @a_document_is_signed  # brand kit at generation (night 9b): a placeholder signature takes the kit's sign-off
    @dates_follow_the_kit  # F383 (night 11): a data value that is an ISO date prints in the kit's date style
    async def generate(
        self,
        title: str,
        format: str,
        data: dict,
        workspace_id: UUID = None,
        template_name: str = None,
        template_id: UUID = None,
        user_id: int = None,
    ) -> GeneratedDocument:
        """Single entry point — resolve template then dispatch to format engine.

        ``user_id`` (optional) is the requesting user, used to resolve ``{{user.*}}``
        variable chips in block templates (PRD-167 S3).
        """
        ws = workspace_id or self.workspace_id
        if not ws:
            raise ValueError("workspace_id is required")

        # The named template; else, for a PDF, Basic Report only where it prints every key (F331).
        template = template_for(self.template_service, ws, format, data, template_id, template_name)
        refuse_unsupported_format(template, format)  # F348: say which formats the template makes

        # Inject top-level title into data so templates can reference {{ title }} (the tool keeps it apart).
        if "title" not in data:
            data["title"] = title

        # Normalize section keys: LLMs may use heading/body instead of title/content.
        # Templates and _data_to_markdown() expect title/content.
        self._normalize_sections(data)

        logger.info(f"[DocGen] Data keys from LLM: {list(data.keys())}")

        # Generate the format-specific file. PRD-251 S1.2: a social format renders
        # its template through media-render; WeasyPrint plays no part in it.
        if is_social_format(format):
            result = await self.generate_social(template, data, ws, title, format=format)
        elif format == "pdf":
            result = await self.generate_pdf(template, data, ws, title, user_id=user_id)
        elif format == "docx":
            await asyncio.to_thread(restore_template_file, ws, getattr(template, "template_file_path", None))
            result = await self.generate_docx(template, data, ws, title, user_id=user_id)
        elif format == "xlsx":
            result = await self.generate_xlsx(data, ws, title=title, template=template)
        else:
            raise ValueError(f"Unsupported format: {format}. Use pdf, docx, xlsx, social_image or social_video.")

        # P2-09 S3 — the finalisation gate. The render-honesty primitives
        # (RenderedHtml/RenderedDocx.unresolved, ResolvedVariables.unknown) used
        # to be logged and discarded, so a client could still receive a document
        # with visible [[variable]] markers. A Deliverable that did not resolve
        # clean is BLOCKED, loudly — never delivered. (The Studio live preview
        # renders outside generate() and keeps its visible red markers.)
        if result.unresolved or result.unknown:
            logger.warning(
                "[DocGen] BLOCKED finalisation of '%s' (%s): %d unresolved / %d unknown variable(s)",
                title, format, len(result.unresolved), len(result.unknown),
            )
            raise UnresolvedDeliverableError(
                unresolved=result.unresolved, unknown=result.unknown
            )

        result.unused_keys = unused_data_keys(template, data, format)  # F331: the tool says them to the agent
        # Attach markdown content for live widget display
        result.content = self._data_to_markdown(data, title)
        credit = (result.music or {}).get("credit")
        if credit:  # PRD-251 S1.6: a CC BY track's credit goes wherever the video does
            result.content = f"{result.content.rstrip()}\n\n{credit}\n"
        # PRD-242 S4: attribution rides the result so callers (tool result,
        # Deliverable extra, playbook step output) can say WHICH template filled it.
        if template is not None:
            template_pk = getattr(template, "id", None)
            result.template_id = str(template_pk) if template_pk else None
            result.template_name = getattr(template, "name", None)
        return result

    # ------------------------------------------------------------------
    # Block rendering helpers (PRD-167 S2/S3/S4)
    # ------------------------------------------------------------------

    def _stored_brand_kit(self, workspace_id: UUID) -> dict:
        ws = self.db.query(Workspace).filter(Workspace.id == workspace_id).first()
        return get_brand_kit(getattr(ws, "settings", None))

    def _brand_kit_for(self, workspace_id: UUID) -> dict:
        """The workspace brand kit, render-ready: an uploaded logo (PRD-242 S3) and the uploaded
        font files (F347: the PDF's ``@font-face``) inlined as ``data:`` URIs, so no renderer reaches the store."""
        return brand_kit_for_media_render(self._stored_brand_kit(workspace_id))

    async def _brand_kit_off_loop(self, workspace_id: UUID) -> dict:
        """:meth:`_brand_kit_for`, its logo and font files read on a worker thread."""
        return await asyncio.to_thread(brand_kit_for_media_render, self._stored_brand_kit(workspace_id))

    async def _render_block_html(self, block_doc, data, workspace_id, user_id, title, brand_kit=None):
        """Resolve a block document's variables and render it to a full HTML page.

        Returns ``(html, unresolved, unknown)`` — the render-honesty lists are
        captured for the finalisation gate in :meth:`generate` (P2-09 S3), not
        discarded behind a log line. The renderer marks BOTH empty-known and
        unknown paths as visible ``[[markers]]``; the authoring errors (unknown)
        are split out so each list stays honest. ``brand_kit``: the render-ready kit, when
        the caller has read it already. The database is read here; the page is drawn on the
        PDF thread, because a brand board prints its miniatures while it is drawn.
        """
        paths = collect_variable_paths(block_doc)
        resolver = VariableResolver(self.db)
        resolved = resolver.resolve(workspace_id, user_id, paths, extra_data=data)
        brand_kit = await self._brand_kit_off_loop(workspace_id) if brand_kit is None else brand_kit
        release_if_read_only(self.db)  # no connection is held while the page is drawn, here or in the renders below
        rendered = await on_the_pdf_thread(
            render_document_html, block_doc, resolved.values, brand_kit, title=title, data=data)
        unknown = list(resolved.unknown)
        unresolved = [p for p in rendered.unresolved if p not in set(unknown)]
        return rendered.html, unresolved, unknown

    def register_as_deliverable(
        self,
        result: GeneratedDocument,
        *,
        title: str,
        source_type: str = "document",
        source_id: str = None,
        agent_id: int = None,
        agent_name: str = None,
        template_id: UUID = None,
        tags: Sequence[str] = (),
    ) -> Optional[dict]:
        """Register a generated document as a workspace deliverable (PRD-167 S6).

        Source attribution travels in ``extra`` (template_id) + ``source_type``. Called
        only for real generations — previews never register. Best-effort: a registration
        failure never fails the generation itself.

        P2-09 S4: per-generation render quality rides the same ``extra`` JSONB —
        ``render.unresolved_count`` / ``render.unknown_count`` / ``render.template_lane``
        — no new table, no new column. ``DeliverableService.get_stats`` aggregates it
        into the clean-render rate; post-S3 the counts double as a durable audit that
        the finalisation gate held (block-lane documents register only when clean).
        """
        ws = self.workspace_id
        if not ws:
            return None
        try:
            from services.deliverable_service import DeliverableService, _infer_artifact_type
            # PRD-251 S1.2: a rendered social file is a video or an image
            # Deliverable (streamed, with a player), never a document.
            is_social = result.template_lane == SOCIAL_LANE
            artifact_type = _infer_artifact_type(result.filename) if is_social else "document"
            extra = deliverable_extra(result, template_id, tags)  # render, template, music, parties, tags
            copy_when_registered(ws, result.filename, result.format)  # F370: into the workspace's documents/ too
            return DeliverableService(self.db, ws).register(
                file_path=f"generated/{result.filename}",
                title=title or result.filename,
                source_type=source_type,
                source_id=source_id,
                agent_id=agent_id,
                agent_name=agent_name,
                artifact_type=artifact_type,
                storage_type="generated",
                file_type=result.format,
                file_size_bytes=result.size,
                preview_url=result.download_url,
                extra=extra,
            )
        except Exception:
            logger.exception("[DocGen] deliverable registration failed (non-fatal)")
            return None

    def share_link(self, result: GeneratedDocument, expires_in: int = SHARE_LINK_TTL_SECONDS) -> Optional[str]:
        """A time-limited link to the S3 persistence copy that needs no sign-in (PRD-242 S4).

        This is what an agent puts in an email or a Slack message: the stable
        ``download_url`` is an authenticated app route and dead for anyone
        outside the workspace. ``None`` when storage is off or the upload never
        happened (the caller then offers the in-app link only).
        """
        if not result.s3_key or not is_storage_configured():
            return None
        bucket = config.S3_DOCUMENTS_BUCKET or "automatos-ai"
        try:
            return get_public_s3_client().generate_presigned_url(
                "get_object",
                Params={
                    "Bucket": bucket, "Key": result.s3_key,
                    "ResponseContentDisposition": content_disposition("attachment", result.filename),
                },
                ExpiresIn=expires_in,
            )
        except Exception:  # noqa: BLE001 — a share link is optional; never fail the generation
            logger.exception("[DocGen] share link presign failed for %s", result.filename)
            return None

    # ------------------------------------------------------------------
    # PDF Generation (Jinja2 + WeasyPrint)
    # ------------------------------------------------------------------

    @legacy_fields_are_required(page=True)  # F345: a legacy template's required fields block, never backfilled
    async def generate_pdf(
        self,
        template: Optional[DocumentTemplate],
        data: dict,
        workspace_id: UUID,
        title: str = "Document",
        user_id: int = None,
    ) -> GeneratedDocument:
        """Render → PDF via WeasyPrint.

        Three render paths, in order of preference (PRD-167 S2):
          1. Block template (``template.blocks``) → block→HTML renderer (brand-aware,
             variable chips resolved). The canonical path.
          2. Legacy ``template_content`` (user-authored Jinja HTML) → sandboxed Jinja2.
          3. No template → brand-aware block render of the legacy data shape
             (``blocks_from_legacy``). Replaces the old hardcoded fallback template.
        """
        from core.utils.optional_deps import require_optional_module

        HTML = require_optional_module("weasyprint", capability="PDF generation", package="weasyprint").HTML

        block_payload = getattr(template, "blocks", None) if template else None
        unresolved: list = []
        unknown: list = []
        # P2-09 S4: which lane rendered the file — "block" (canonical) vs
        # "legacy" (Jinja HTML). Tracks the PRD-167 migration off Jinja.
        template_lane = "block"

        if block_payload:
            # Path 1: canonical block template.
            block_doc = validate_blocks(block_payload)
            rendered_html, unresolved, unknown = await self._render_block_html(
                block_doc, data, workspace_id, user_id, title
            )
        elif template and template.template_content:
            # Path 2: legacy user-authored Jinja HTML (kept until per-workspace
            # templates are migrated to blocks — see PRD-167 sunset note).
            # PRD-167 S4: expose the brand kit to legacy templates as {{ brand.* }} so
            # they pick up workspace palette instead of hardcoded Automatos colours.
            template_lane = "legacy"
            render_ctx = {**legacy_render_data(data), "brand": legacy_brand(await self._brand_kit_off_loop(workspace_id))}
            try:
                jinja_template = self._jinja_env.from_string(template.template_content)
                rendered_html = jinja_template.render(**render_ctx)
            except jinja2.TemplateError as e:
                raise ValueError(f"Template rendering error: {e}")
            rendered_html = embed_charts(rendered_html, data)
        else:
            # Path 3: no template — brand-aware block render of the legacy data shape.
            logger.info("No template found — rendering data via brand-aware block fallback")
            brand_kit = await self._brand_kit_off_loop(workspace_id)
            block_doc = await fallback_blocks(data, self.db, workspace_id, brand_kit)  # F331: under the kit's letterhead
            rendered_html, unresolved, unknown = await self._render_block_html(
                block_doc, data, workspace_id, user_id, title, brand_kit=brand_kit
            )

        # Generate PDF
        output_path = self._output_path(workspace_id, title, "pdf")
        build_page = functools.partial(HTML, string=rendered_html, url_fetcher=_safe_url_fetcher)
        release_if_read_only(self.db)
        await write_pdf(build_page, output_path, self.db, workspace_id)  # F331: by the brand kit's name

        return await asyncio.to_thread(  # the AI mark and the upload block too
            self._build_result, output_path, "pdf", title, workspace_id,
            unresolved=unresolved, unknown=unknown, template_lane=template_lane,
        )

    # ------------------------------------------------------------------
    # DOCX Generation (python-docx-template)
    # ------------------------------------------------------------------

    @legacy_fields_are_required(page=False)  # F345: an uploaded .docx's required fields block too
    async def generate_docx(
        self,
        template: Optional[DocumentTemplate],
        data: dict,
        workspace_id: UUID,
        title: str = "Document",
        user_id: int = None,
    ) -> GeneratedDocument:
        """Render → DOCX.

        Block templates (PRD-167 S2, Q71) compile directly to a python-docx Document
        from the same block tree — no uploaded ``.docx`` file required. Legacy templates
        with an uploaded ``.docx`` still render via docxtpl; no body renders the data (F348).
        """
        output_path = self._output_path(workspace_id, title, "docx")

        block_payload = getattr(template, "blocks", None) if template else None
        if block_payload or not getattr(template, "template_file_path", None):
            # Path 1: the block template → compiled DOCX (Q71). F348: a template with no body
            # (the Meeting Notes starter), or none, is its data under the letterhead, as a PDF is.
            brand_kit = self._brand_kit_for(workspace_id)
            block_doc = validate_blocks(block_payload) if block_payload else await fallback_blocks(
                data, self.db, workspace_id, brand_kit)
            paths = collect_variable_paths(block_doc)
            resolved = VariableResolver(self.db).resolve(workspace_id, user_id, paths, extra_data=data)
            release_if_read_only(self.db)
            rendered = render_document_docx(block_doc, resolved.values, brand_kit, data=data, workspace_id=workspace_id)
            # P2-09 S3: capture the render-honesty lists for the finalisation
            # gate in generate() — same unknown/unresolved split as the HTML path.
            unknown = list(resolved.unknown)
            unresolved = [p for p in rendered.unresolved if p not in set(unknown)]
            rendered.document.save(output_path)
            return self._build_result(
                output_path, "docx", title, workspace_id,
                unresolved=unresolved, unknown=unknown, template_lane="block",
            )

        # Path 2: legacy uploaded .docx template via docxtpl.
        from core.utils.optional_deps import require_optional_module

        docxtpl_mod = require_optional_module(
            "docxtpl", capability="Legacy DOCX template generation", package="docxtpl"
        )
        DocxTemplate, InlineImage = docxtpl_mod.DocxTemplate, docxtpl_mod.InlineImage
        from docx.shared import Mm

        if not os.path.exists(template.template_file_path):
            raise FileNotFoundError(
                f"Template file not found: {template.template_file_path}"
            )

        doc = DocxTemplate(template.template_file_path)

        # Handle inline images
        for key, value in list(data.items()):
            if isinstance(value, dict) and value.get("_type") == "image":
                data[key] = InlineImage(
                    doc, value["path"], width=Mm(value.get("width", 150))
                )

        doc.render(data)
        doc.save(output_path)

        return self._build_result(
            output_path, "docx", title, workspace_id, template_lane="legacy"
        )

    # ------------------------------------------------------------------
    # XLSX Generation (XlsxWriter)
    # ------------------------------------------------------------------

    async def generate_xlsx(
        self,
        data: dict,
        workspace_id: UUID,
        title: str = "Export",
        template: Optional[DocumentTemplate] = None,
    ) -> GeneratedDocument:
        """Generate an Excel spreadsheet from tabular data, in the brand kit's colours,
        font and logo when the workspace has a kit (``modules.documents.xlsx_render``)."""
        from services.brand_rules import brand_assets

        if not data.get("columns"):
            raise ValueError("XLSX generation requires 'columns' in data.")
        output_path = self._output_path(workspace_id, title, "xlsx")
        brand = brand_assets(self.db, workspace_id)
        release_if_read_only(self.db)
        await asyncio.to_thread(write_xlsx, output_path, title, data, brand, workspace_id=workspace_id)
        return await asyncio.to_thread(self._build_result, output_path, "xlsx", title, workspace_id)

    # ------------------------------------------------------------------
    # Social image / video (PRD-251 S1.2): rendered by media-render
    # ------------------------------------------------------------------

    def _render_client(self) -> MediaRenderClient:
        """The media-render client; tests hand in one on a mock transport."""
        return MediaRenderClient()

    async def generate_social(
        self,
        template: Optional[DocumentTemplate],
        data: dict,
        workspace_id: UUID,
        title: str,
        *,
        format: str,
    ) -> GeneratedDocument:
        """Render a social template through media-render: a PNG (social_image) or an MP4 (social_video).

        The template's composition, its variables from ``data`` (one left out
        takes its default) and the workspace brand kit make one render bundle
        (``core/media_render_bundle.py``): brand tokens as CSS variables, the
        uploaded logo, logo mark and font files inlined as data: URIs
        (``brand_kit_for_media_render``). A variable with neither a value
        nor a default blocks the file before anything renders, like an
        unresolved chip. Like a Socials post's render, it holds its seconds against
        the month's render minutes before media-render is called
        (``RenderQuotaExceeded`` when none are left) and books them after (P251W1-RVW-3).
        An image renders as one still (US-107); a template that renders several
        (a carousel's slides) is refused: a document is one file, and a Socials
        post's render keeps every slide. The library track a video mixed rides
        the result (``music``, S1.6): its Deliverable records it, so a post that
        attaches the video carries a CC BY track's credit line; a report that
        asks for credit and gives no line, or does not name the track the bundle
        asked for, fails the render (``MusicCreditMissing``).
        """
        blocks, values = self._social_values(template, data, format)
        workspace = self.db.query(Workspace).filter(Workspace.id == workspace_id).first()
        if workspace is None:
            raise ValueError(f"workspace {workspace_id} not found")
        reference = f"{SOCIAL_EXECUTION_PREFIX}{template.id}"
        file_type = SOCIAL_FILE_TYPES[format]
        sessions = sessions_for(self.db)
        reservation = await reserve_render(sessions, workspace, declared_seconds(blocks, format), execution_id=reference)
        try:
            bundle = with_template_inputs(build_bundle(  # PRD-264 EUAI-06a: it says which inputs are AI-made
                workspace_id=workspace_id,
                reference=reference,
                blocks=blocks,
                values=values,
                brand_kit=brand_kit_for_media_render(get_brand_kit(getattr(workspace, "settings", None))),
                fallback_name=getattr(workspace, "name", None) or "",
                fmt=format,
            ))
            output_path = Path(self._output_path(workspace_id, title, file_type))
            release_if_read_only(self.db)
            music = await self._render_social_file(bundle, output_path, workspace_id, reference)
        finally:
            await release_render(sessions, reservation)
        result = await asyncio.to_thread(
            self._build_result, str(output_path), file_type, title, workspace_id, template_lane=SOCIAL_LANE)
        result.music = music.extra() if music is not None else None
        return result

    @staticmethod
    def _social_values(template: Optional[DocumentTemplate], data: dict, format: str) -> tuple[dict, dict]:
        """The template's checked ``blocks`` and its variables' values: refused before the quota or a render."""
        if template is None or getattr(template, "format", None) != format:
            raise ValueError(f"{format} renders a {format} template: pass its template_id or template_name")
        blocks = validate_social_blocks(template.blocks, format)
        resolved = resolve_variables(blocks["variables_schema"], data)
        if resolved.missing:
            raise UnresolvedDeliverableError(unresolved=[f"data.{name}" for name in resolved.missing])
        if resolved.invalid:
            raise InvalidVariableValues([{"field": "data", "message": problem} for problem in resolved.invalid])
        # One document is one file: a template that renders several images (a
        # carousel's slides) renders as a Socials post, which keeps every one.
        stills = still_moments(blocks, resolved.values) if format == SOCIAL_IMAGE else []
        if len(stills) > 1:
            raise ValueError(
                f"{template.name} renders {len(stills)} images, one per slide, and a document is one file: "
                "draft it as a Socials post, whose render keeps every slide"
            )
        return blocks, resolved.values

    async def _render_social_file(
        self, bundle: dict, output_path: Path, workspace_id: UUID, reference: str
    ) -> Optional[MusicCredit]:
        """Render ``bundle`` to ``output_path`` and book its seconds, written off the loop before this returns."""
        started = time.monotonic()
        try:
            finished = await self._render_client().render_to_file(
                bundle, output_path, workspace_id=workspace_id,  # PRD-264 EUAI-06b: its provenance row
                max_wait_seconds=config.SOCIALS_RENDER_MAX_WAIT_SECONDS,
                poll_seconds=config.SOCIALS_RENDER_POLL_SECONDS,
            )
            music = credit_for_render(bundle, finished.get("report"))
        except BaseException:
            output_path.unlink(missing_ok=True)  # never leave a half-fetched (or uncredited) file behind
            raise
        await asyncio.to_thread(
            book_render_seconds,
            workspace_id=workspace_id,
            execution_id=reference,
            seconds=_rendered_seconds(finished),
            latency_ms=int((time.monotonic() - started) * 1000),
        )
        return music

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_sections(data: dict) -> None:
        """Normalize section keys so templates always get title/content.

        LLMs sometimes use heading/body, header/text, name/description, etc.
        This maps common variants to the canonical title/content keys.
        """
        sections = data.get("sections")
        if not isinstance(sections, list):
            return

        for section in sections:
            if not isinstance(section, dict):
                continue

            # Normalize title
            if "title" not in section:
                for alt in ("heading", "header", "name", "section_title", "label"):
                    if alt in section:
                        section["title"] = section.pop(alt)
                        break

            # Normalize content
            if "content" not in section:
                for alt in ("body", "text", "description", "section_content", "detail", "details", "paragraph"):
                    if alt in section:
                        section["content"] = section.pop(alt)
                        break

            # Warn on empty content (helps debug LLM output)
            if not section.get("content"):
                logger.warning(
                    "[DocGen] Section '%s' has empty content. Keys present: %s",
                    section.get("title", "?"), list(section.keys()),
                )

    @staticmethod
    def _data_to_markdown(data: dict, title: str) -> str:
        """Convert structured template data to markdown for widget display."""
        lines: list[str] = [f"# {title}", ""]

        # Author / date metadata
        meta_parts = []
        if data.get("author"):
            meta_parts.append(f"**Author:** {data['author']}")
        if data.get("date"):
            meta_parts.append(f"**Date:** {data['date']}")
        if meta_parts:
            lines.append(" | ".join(meta_parts))
            lines.append("")

        # Sections (most common structure)
        for section in data.get("sections", []):
            if isinstance(section, dict):
                lines.append(f"## {section.get('title', 'Section')}")
                lines.append("")
                lines.append(str(section.get("content", "")))
                lines.append("")
            elif isinstance(section, str):
                lines.append(section)
                lines.append("")

        # Metrics block
        metrics = data.get("metrics", {})
        if metrics and isinstance(metrics, dict):
            lines.append("## Key Metrics")
            lines.append("")
            lines.append("| Metric | Value |")
            lines.append("|--------|-------|")
            for k, v in metrics.items():
                lines.append(f"| {k} | {v} |")
            lines.append("")

        # Highlights (executive summary style)
        highlights = data.get("highlights", [])
        if highlights:
            lines.append("## Highlights")
            lines.append("")
            for h in highlights:
                lines.append(f"- {h}")
            lines.append("")

        # Recommendations
        recs = data.get("recommendations", [])
        if recs:
            lines.append("## Recommendations")
            lines.append("")
            for r in recs:
                lines.append(f"- {r}")
            lines.append("")

        # Tabular data (xlsx-style)
        columns = data.get("columns", [])
        rows = data.get("rows", [])
        if columns and rows:
            lines.append("| " + " | ".join(str(c) for c in columns) + " |")
            lines.append("| " + " | ".join("---" for _ in columns) + " |")
            for row in rows[:50]:  # Cap at 50 rows for widget display
                lines.append("| " + " | ".join(str(v) for v in row) + " |")
            if len(rows) > 50:
                lines.append(f"\n*... and {len(rows) - 50} more rows*")
            lines.append("")

        # Fallback: render any remaining fields the LLM included
        shown = {"title", "author", "date", "sections", "metrics",
                 "highlights", "recommendations", "columns", "rows", "_charts"}
        for key, val in data.items():
            if key in shown or key.startswith("_") or not val:
                continue
            heading = key.replace("_", " ").title()
            if isinstance(val, str):
                lines.append(f"## {heading}")
                lines.append("")
                lines.append(val)
                lines.append("")
            elif isinstance(val, list):
                lines.append(f"## {heading}")
                lines.append("")
                for item in val:
                    if isinstance(item, dict):
                        # List of objects — render each with sub-heading if it has a title/name
                        sub_title = item.get("title") or item.get("name") or item.get("heading") or ""
                        if sub_title:
                            lines.append(f"### {sub_title}")
                            lines.append("")
                        for k, v in item.items():
                            if k in ("title", "name", "heading"):
                                continue
                            lines.append(str(v))
                            lines.append("")
                    else:
                        lines.append(f"- {item}")
                lines.append("")
            elif isinstance(val, dict):
                lines.append(f"## {heading}")
                lines.append("")
                # Render dict as key-value pairs or a table
                lines.append("| Key | Value |")
                lines.append("|-----|-------|")
                for k, v in val.items():
                    lines.append(f"| {k} | {v} |")
                lines.append("")

        return "\n".join(lines)

    def _output_path(self, workspace_id: UUID, title: str, ext: str) -> str:
        """A new file's path, creating directories as needed. The random part keeps two documents of
        one title made in the same second apart: the name is also the upload's key and the Deliverable's."""
        safe_title = re.sub(r"[^\w\s-]", "", title).strip().replace(" ", "_")[:80]
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        directory = os.path.normpath(os.path.join(GENERATED_DIR, str(workspace_id), "generated"))
        path = os.path.normpath(os.path.join(directory, f"{timestamp}_{uuid4().hex[:8]}_{safe_title}.{ext}"))
        if not path.startswith(directory + os.sep):
            raise ValueError("a generated document is written in its workspace's own folder")
        os.makedirs(directory, exist_ok=True)
        return path

    @marked_before_it_is_kept  # PRD-264 EUAI-09: marked and recorded after its last write, before upload
    def _build_result(
        self,
        path: str,
        fmt: str,
        title: str,
        workspace_id: UUID = None,
        *,
        unresolved: Optional[list] = None,
        unknown: Optional[list] = None,
        template_lane: Optional[str] = None,
    ) -> GeneratedDocument:
        """Build a GeneratedDocument from a file on disk, uploading to S3 for persistence.

        The persisted ``download_url`` is the STABLE app path
        (``/api/documents/generated/{filename}``), never the raw presigned S3 URL —
        a presign expires after an hour, which rotted every persisted Deliverable
        link (P2-09 S1 / F030). ``serve_generated_file`` re-mints a fresh presign
        on each request, so the app path stays live for the Deliverable's lifetime.

        ``unresolved``/``unknown`` are the render-honesty lists captured off the
        block render (P2-09 S3); non-empty lists make :meth:`generate` block
        finalisation. ``template_lane`` records which renderer produced the file
        ("block"/"legacy", P2-09 S4) for the clean-render/lane-coverage metric.
        """
        filename = os.path.basename(path)
        size = os.path.getsize(path)

        # Upload a persistence copy to S3 (containers are ephemeral); the link we
        # persist stays the app path — the re-mint endpoint owns presigning.
        download_url = f"/api/documents/generated/{filename}"
        uploaded = self._upload_to_s3(path, filename, workspace_id)

        return GeneratedDocument(
            path=path,
            format=fmt,
            filename=filename,
            size=size,
            download_url=download_url,
            preview_url=download_url if fmt == "pdf" else None,
            unresolved=list(unresolved or []),
            unknown=list(unknown or []),
            template_lane=template_lane,
            s3_key=self._s3_key(filename, workspace_id) if uploaded else None,
        )

    def _s3_key(self, filename: str, workspace_id: UUID = None) -> str:
        ws_id = workspace_id or self.workspace_id
        return f"workspaces/{ws_id}/generated-documents/{filename}"

    def _upload_to_s3(
        self, local_path: str, filename: str, workspace_id: UUID = None
    ) -> bool:
        """Upload a generated document to S3 for persistence across ephemeral containers.

        Returns True when the upload happened, False when S3 is not configured or
        the upload failed (local serving still works for the container's lifetime).
        No download link is minted here — ``serve_generated_file`` presigns on
        demand, so persisted URLs never expire (P2-09 S1).
        """
        if not is_storage_configured():
            logger.debug("[DocGen] object storage not configured, skipping S3 upload")
            return False

        bucket = config.S3_DOCUMENTS_BUCKET or "automatos-ai"
        s3_key = self._s3_key(filename, workspace_id)
        content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"

        try:
            ensure_bucket(bucket)
            client = get_s3_client()

            with open(local_path, "rb") as f:
                client.put_object(Bucket=bucket, Key=s3_key, Body=f, ContentType=content_type)

            logger.info("[DocGen] Uploaded to S3: s3://%s/%s (%d bytes)", bucket, s3_key, os.path.getsize(local_path))
            return True

        except Exception:
            logger.exception("[DocGen] S3 upload failed, falling back to local serving")
            return False
