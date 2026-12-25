"""
Cloud Sync Service (PRD-42)
============================

Orchestrates cloud document syncing:
- List folders/files from connected cloud storage via Composio
- Trigger sync: download → ingest → store vectors in S3 Vectors
- Track sync state in cloud_documents and cloud_sync_jobs tables
"""

import asyncio
import hashlib
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple
from uuid import UUID

from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from core.composio.entity_manager import EntityManager
from core.composio.tool_executor import ComposioToolExecutor
from core.models import Document
from core.models.cloud_sync import CloudDocument, CloudSyncConfig, CloudSyncJob
from core.models.composio import ComposioConnection
from modules.rag.ingestion.document_status import release_stuck_ingest
from modules.rag.ingestion.manager import DocumentManager
from modules.rag.pinned_context import move_pins
from modules.rag.services.cloud_file_downloader import CloudContentError, CloudDownloadError
from modules.rag.services.cloud_listing import CloudListing, CloudListingError
from modules.search.vector_store.backends.s3_vectors_backend import S3VectorsBackend
from services.document_removal import remove_document

logger = logging.getLogger(__name__)

# What a workspace member may read about a failed file (sync_error reaches the
# file listing): the downloader's own account of it, or nothing specific. An
# upstream error body — Composio's HTTP text, a parser's traceback message —
# stays in the server log. The same holds for a whole sync that failed.
_SYNC_FAILED = "Sync failed while processing this file — the server log has the details."
_BEING_PROCESSED = "This file's document is being processed already. The next sync reads the file again."
_JOB_FAILED = "The sync failed — the server log has the details."

# File types the knowledge base reads; the rest of a folder is skipped.
_SUPPORTED_EXTENSIONS = frozenset({
    ".pdf", ".docx", ".txt", ".md", ".py", ".js", ".ts", ".java", ".json", ".csv",
})
_MAX_CONCURRENT = 3  # files downloaded and processed at once


class _ProcessingError(RuntimeError):
    """A downloaded file did not become a document agents can read. The message is
    written for the workspace."""


def _sync_error_text(exc: BaseException, otherwise: str = _SYNC_FAILED) -> str:
    """What a workspace member may read about ``exc``."""
    if isinstance(exc, (CloudContentError, CloudDownloadError, CloudListingError, _ProcessingError)):
        return str(exc)
    return otherwise


def _naive_utc(value: Optional[str]) -> Optional[datetime]:
    """A provider's timestamp as ``cloud_modified_at`` keeps it: UTC, without a zone.
    None when there is none to read, and the file is then fetched again."""
    if not value:
        return None
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        logger.warning("Unreadable time of change from a cloud drive: %r", value)
        return None
    return moment.astimezone(timezone.utc).replace(tzinfo=None) if moment.tzinfo else moment


@dataclass(frozen=True)
class _SyncRun:
    """What every file of one sync shares."""

    workspace_id: UUID
    connection_id: int
    app_name: str
    created_by: str  # the maker written on every document this drive's sync stores
    default_teams: Tuple[str, ...]
    documents: DocumentManager
    slots: asyncio.Semaphore


class _FileResult(NamedTuple):
    """How one file of a sync ended."""

    outcome: str  # synced | skipped | error
    chunks: int = 0
    unchanged_document: Optional[int] = None


def _file_result(ended: Any) -> _FileResult:
    """A file's result; one that raised past its own handling is logged and counts as an error."""
    if isinstance(ended, BaseException):
        logger.error("Unexpected sync error", exc_info=ended)
        return _FileResult("error")
    return ended


class CloudSyncService:
    """
    Orchestrates cloud document sync using existing infrastructure.

    Usage::

        service = CloudSyncService(db)
        folders = await service.list_folders(connection_id=1, path="/")
        files = await service.list_files(connection_id=1, path="/Automatos")
        job = await service.sync_folder(connection_id=1, workspace_id=ws_id)
    """

    def __init__(self, db: Session):
        self.db = db
        self.entity_manager = EntityManager(db)
        self.executor = ComposioToolExecutor(db)

    # ------------------------------------------------------------------
    # Folder navigation
    # ------------------------------------------------------------------

    async def list_folders(
        self,
        connection_id: int,
        path: str = "/",
    ) -> List[Dict[str, Any]]:
        """
        List folders at the given path in cloud storage (with caching).

        Returns list of dicts: {name, path, has_children}. Raises CloudListingError
        when the provider could not be read.
        """
        # Try cache first (reduce Composio API calls)
        from core.cache import get_cache_service
        cache = get_cache_service()

        cached_folders = cache.get_cloud_listing(connection_id, path, "folders")
        if cached_folders is not None:
            logger.info(f"✅ Using cached folder listing for {path} (saved Composio API call)")
            return cached_folders

        folders = await self._listing(connection_id).folders(path)

        # Cache the result
        cache.set_cloud_listing(connection_id, path, folders, "folders")

        return folders

    # ------------------------------------------------------------------
    # File listing with sync status
    # ------------------------------------------------------------------

    async def list_files(
        self,
        connection_id: int,
        path: str = "/",
        recursive: bool = False,
        fresh: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        List files at the given path, enriched with sync status from DB (with caching).

        ``recursive`` reads every folder below the path too. ``fresh`` asks the
        provider even when a listing is cached, as a sync must. Raises
        CloudListingError when the listing could not be read to its end.
        """
        # Try cache first (reduce Composio API calls)
        from core.cache import get_cache_service
        cache = get_cache_service()

        cache_key_suffix = f"{path}:recursive={recursive}"
        cached_files = None if fresh else cache.get_cloud_listing(connection_id, cache_key_suffix, "files")
        if cached_files is not None:
            logger.info(f"✅ Using cached file listing for {path} (saved Composio API call)")
            # Note: sync status will still be fetched fresh from DB below
            cloud_files = cached_files
        else:
            cloud_files = await self._listing(connection_id).files(path, recursive=recursive)

            # Cache the result
            cache.set_cloud_listing(connection_id, cache_key_suffix, cloud_files, "files")

        # Enrich with sync status from cloud_documents table
        synced_map = self._tracked_files(connection_id, cloud_files)

        for f in cloud_files:
            doc = synced_map.get(f["external_file_id"])
            if doc:
                # An errored row is not a synced file (F072: the browser showed
                # a green "0 chunks" for every file whose sync had failed).
                f["is_synced"] = doc.sync_status == "synced"
                f["sync_status"] = doc.sync_status
                f["sync_error"] = doc.sync_error
                f["size"] = f.get("size") or doc.file_size or 0
                f["chunk_count"] = doc.chunk_count or 0
                f["last_synced_at"] = doc.last_synced_at.isoformat() if doc.last_synced_at else None
            else:
                f["is_synced"] = False
                f["sync_status"] = "pending"
                f["sync_error"] = None
                f["chunk_count"] = 0
                f["last_synced_at"] = None

        return cloud_files

    def _tracked_files(self, connection_id: int, cloud_files: Sequence[Dict[str, Any]]) -> Dict[str, CloudDocument]:
        """The cloud_documents rows of the listed files, by the provider's file id."""
        rows = (
            self.db.query(CloudDocument)
            .filter(
                CloudDocument.connection_id == connection_id,
                CloudDocument.external_file_id.in_([f["external_file_id"] for f in cloud_files]),
            )
            .all()
        )
        return {row.external_file_id: row for row in rows}

    # ------------------------------------------------------------------
    # Sync orchestration
    # ------------------------------------------------------------------

    async def sync_folder(
        self,
        connection_id: int,
        workspace_id: UUID,
    ) -> CloudSyncJob:
        """
        Sync all files under the configured root folder for a connection.

        Creates a CloudSyncJob, lists files, downloads + ingests new/modified
        files, updates cloud_documents records, and returns the completed job.
        A listing that could not be read to its end fails the job: nothing is
        ingested or removed, and the last successful sync keeps its time.
        """
        connection = self._get_connection(connection_id)

        # Get sync config for root folder
        sync_config = (
            self.db.query(CloudSyncConfig)
            .filter(CloudSyncConfig.connection_id == connection_id)
            .first()
        )
        if not sync_config:
            raise ValueError(
                f"No sync config found for connection {connection_id}. "
                "Select a root folder first."
            )

        job = self._start_job(connection_id, workspace_id)
        results: List[_FileResult] = []
        try:
            cloud_files = await self.list_files(
                connection_id=connection_id, path=sync_config.root_folder_path, recursive=True, fresh=True,
            )
            run = self._new_run(connection, sync_config, connection_id=connection_id, workspace_id=workspace_id)
            tracked = self._tracked_files(connection_id, cloud_files)
            logger.info(f"🚀 Processing {len(cloud_files)} files with concurrency={_MAX_CONCURRENT}")
            ended = await asyncio.gather(
                *(self._sync_file(run, cf, tracked.get(cf["external_file_id"])) for cf in cloud_files),
                return_exceptions=True)
            results = [_file_result(end) for end in ended]
            self._apply_default_teams(run, [r.unchanged_document for r in results if r.unchanged_document])
            self._record_success(connection, sync_config, connection_id)
            self._end_job(job, "completed", results)
        except Exception as e:
            logger.exception(f"Sync job for connection {connection_id} failed")
            # A database error leaves the session unusable until it is rolled back.
            self.db.rollback()
            self._end_job(job, "failed", results, error=_sync_error_text(e, otherwise=_JOB_FAILED))
        return job

    def _start_job(self, connection_id: int, workspace_id: UUID) -> CloudSyncJob:
        job = CloudSyncJob(
            workspace_id=workspace_id,
            connection_id=connection_id,
            status="running",
            started_at=datetime.now(timezone.utc),
        )
        self.db.add(job)
        self.db.commit()
        self.db.refresh(job)
        return job

    def _end_job(
        self, job: CloudSyncJob, status: str, results: Sequence[_FileResult], error: Optional[str] = None,
    ) -> None:
        """Write how a sync ended, with its counts so far."""
        outcomes = [result.outcome for result in results]
        job.status = status
        job.error_message = error
        job.completed_at = datetime.now(timezone.utc)
        job.files_synced = outcomes.count("synced")
        job.files_skipped = outcomes.count("skipped")
        job.files_errored = outcomes.count("error")
        job.total_chunks_created = sum(result.chunks for result in results)
        self.db.commit()
        self.db.refresh(job)

    def _record_success(
        self, connection: ComposioConnection, sync_config: CloudSyncConfig, connection_id: int,
    ) -> None:
        """Bring the connection's own figures up to date after a sync that ran to its end."""
        connection.total_documents_synced = (
            self.db.query(CloudDocument)
            .filter(
                CloudDocument.connection_id == connection_id,
                CloudDocument.sync_status == "synced",
            )
            .count()
        )
        connection.last_successful_sync = datetime.now(timezone.utc)
        sync_config.last_sync_at = datetime.now(timezone.utc)

    def _new_run(
        self, connection: ComposioConnection, sync_config: CloudSyncConfig, *, connection_id: int, workspace_id: UUID,
    ) -> _SyncRun:
        app_name = connection.app_name.upper()
        return _SyncRun(
            workspace_id=workspace_id,
            connection_id=connection_id,
            app_name=app_name,
            created_by=f"cloud_sync_{app_name}",
            default_teams=tuple(sync_config.default_team_access or ()),
            documents=_document_manager(workspace_id),
            slots=asyncio.Semaphore(_MAX_CONCURRENT),
        )

    # ------------------------------------------------------------------
    # One file
    # ------------------------------------------------------------------

    async def _sync_file(
        self, run: _SyncRun, cf: Dict[str, Any], existing: Optional[CloudDocument],
    ) -> _FileResult:
        """Download and process a single cloud file, unless it is unchanged or
        of a type the knowledge base does not read (fonts, images, etc.).
        ``existing`` is its cloud_documents row, when an earlier sync wrote one."""
        file_name = cf.get("name", "unknown")
        file_ext = os.path.splitext(file_name)[1].lower()
        if file_ext not in _SUPPORTED_EXTENSIONS:
            logger.info(f"⏭️  Skipping unsupported file type: {file_name} ({file_ext})")
            return _FileResult("skipped")

        modified_at = _naive_utc(cf.get("modified_at"))
        if existing and existing.sync_status == "synced" and modified_at and existing.cloud_modified_at == modified_at:
            return _FileResult("skipped", unchanged_document=existing.document_id)

        async with run.slots:
            tmp_path = None
            try:
                from modules.rag.services.cloud_file_downloader import CloudFileDownloader

                tmp_path = await CloudFileDownloader(self.db).download_file(
                    app_name=run.app_name,
                    external_file_id=cf["external_file_id"],
                    workspace_id=run.workspace_id,
                    file_name=file_name,
                )
                return await self._ingest(run, cf, existing, tmp_path, modified_at)
            except Exception as e:
                logger.exception(f"Sync failed for {file_name}")
                unused, held = self._record_sync_error(run, cf, existing, _sync_error_text(e), tmp_path)
                await self._remove_unused_copy(run, unused, held)
                return _FileResult("error")
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    os.unlink(tmp_path)

    async def _ingest(
        self, run: _SyncRun, cf: Dict[str, Any], existing: Optional[CloudDocument], tmp_path: str,
        modified_at: Optional[datetime],
    ) -> _FileResult:
        """Store a downloaded file as a document, point its cloud_documents row at it,
        and only then remove the copy an earlier sync made of it, when that was another one."""
        document_id = await self._stored(run, cf, existing, tmp_path)
        doc = self.db.query(Document).get(document_id) if document_id else None
        if doc is None or doc.status != "completed":
            raise _ProcessingError(f"Document processing failed: {doc.status if doc else 'not stored'}")
        # PRD-158 S2/Q5: a cloud-synced doc inherits the connection's default
        # team(s) (already normalized).
        if run.default_teams:
            doc.team_access = list(run.default_teams)
            self.db.commit()
        chunk_count = doc.chunk_count or 0

        replaced = self._point_at(
            run, cf, existing, document_id,
            chunk_count=chunk_count,
            # F072: the size of what was actually downloaded; a listing may give none.
            file_size=os.path.getsize(tmp_path),
            cloud_modified_at=modified_at,
            last_synced_at=datetime.now(timezone.utc),
            sync_status="synced",
            sync_error=None,
        )
        await self._remove_unused_copy(run, replaced, document_id)
        return _FileResult("synced", chunks=chunk_count)

    async def _stored(
        self, run: _SyncRun, cf: Dict[str, Any], existing: Optional[CloudDocument], tmp_path: str,
    ) -> Optional[int]:
        """The document that now holds a downloaded file. A file that changed keeps its document, so a
        citation in an older chat still opens it, and what a person set on it stays. Bytes the workspace
        already has are not processed twice: the answer is then the document that has them."""
        file_name = cf.get("name", "unknown")
        if existing is not None:
            holding = await run.documents.holding(tmp_path)
            if existing.document_id in holding:
                return existing.document_id
            own = None if holding else self._claimed_document(run, existing)
            if own is not None:
                await run.documents.replace_upload(own, file_path=tmp_path, filename=file_name)
                return own
        return await run.documents.upload_document(
            file_path=tmp_path,
            filename=file_name,
            tags=["cloud_sync", run.app_name],
            description=f"Synced from {run.app_name}: {cf.get('path', '')}",
            created_by=run.created_by,
        )

    def _claimed_document(self, run: _SyncRun, existing: CloudDocument) -> Optional[int]:
        """This file's document when it may take the file's new version: this drive's sync stored it,
        and no other synced file uses it. The statement that asks also marks it as being processed, so
        no other file is pointed at the text on its way out. Raises when something else is processing
        it. Commits, so no transaction stays open while the version is processed."""
        document_id = existing.document_id
        if document_id is None:
            return None
        release_stuck_ingest(self.db, run.workspace_id, document_id)
        others = self.db.query(CloudDocument.id).filter(
            CloudDocument.document_id == Document.id, CloudDocument.id != existing.id)
        own = self.db.query(Document).filter(
            Document.id == document_id, Document.workspace_id == run.workspace_id,
            Document.created_by == run.created_by, ~others.exists())
        claimed = own.filter(Document.status.is_distinct_from("processing")).update(
            {Document.status: "processing"}, synchronize_session=False)
        busy = not claimed and own.count() > 0
        self.db.commit()
        if busy:
            raise _ProcessingError(_BEING_PROCESSED)
        return document_id if claimed else None

    def _point_at(
        self, run: _SyncRun, cf: Dict[str, Any], existing: Optional[CloudDocument], document_id: int, **values: Any,
    ) -> Optional[int]:
        """Point a file's row at the document that now holds it, which takes over the teams
        of the one before, and commit. Returns the document the row held before, when that
        was another one. The row is read again under a lock, so of two syncs at once each
        replaces what the other stored."""
        if existing is None:
            row, previous = self._new_row(run, cf), None
            self.db.add(row)
        else:
            self.db.refresh(existing, with_for_update=True)
            row, previous = existing, existing.document_id
        self._keep_teams(run, previous, document_id)
        row.document_id = document_id
        for field, value in values.items():
            setattr(row, field, value)
        self.db.commit()
        return previous if previous != document_id else None

    def _keep_teams(self, run: _SyncRun, previous: Optional[int], document_id: int) -> None:
        """Limit a file's new document to the teams its last one was limited to, so that a
        change in the drive does not open to everybody what a person had restricted. The
        connection's own default teams come first; a document somebody uploaded, or one
        with teams of its own, stays as it is."""
        if run.default_teams or previous is None or previous == document_id:
            return
        # Read again: the teams may have been changed while the file was being processed.
        found = self.db.query(Document).populate_existing().filter(
            Document.workspace_id == run.workspace_id, Document.id.in_((previous, document_id)),
        ).all()
        by_id = {document.id: document for document in found}
        old, new = by_id.get(previous), by_id.get(document_id)
        if old and new and old.team_access and not new.team_access and new.created_by == run.created_by:
            new.team_access = list(old.team_access)

    @staticmethod
    def _new_row(run: _SyncRun, cf: Dict[str, Any]) -> CloudDocument:
        return CloudDocument(
            workspace_id=run.workspace_id,
            connection_id=run.connection_id,
            app_name=run.app_name,
            external_file_id=cf["external_file_id"],
            file_name=cf.get("name") or "unknown",
            file_path=cf.get("path", ""),
            mime_type=cf.get("mime_type"),
            s3_vector_bucket=f"automatos-vectors-{run.workspace_id}",
            chunk_count=0,
        )

    async def _remove_unused_copy(
        self, run: _SyncRun, document_id: Optional[int], replacement: Optional[int],
    ) -> None:
        """Remove a document this drive's sync stored and no synced file uses any more, as
        the Documents page does: its row, chunks and vectors, its stored source and its
        facts in the Knowledge Graph. The chats that pinned it then pin ``replacement``, the
        document its file holds now. A document somebody uploaded is never removed, even
        when a synced file with the same bytes was pointed at it."""
        if document_id is None or replacement is None:
            return
        try:
            unused = self.db.query(Document.id, Document.file_path).filter(
                Document.id == document_id,
                Document.workspace_id == run.workspace_id,
                Document.created_by == run.created_by,
            ).first()
            in_use = self.db.query(CloudDocument.id).filter(CloudDocument.document_id == document_id).first()
            if unused and not in_use:
                move_pins(self.db, document_id=document_id, new_document_id=replacement, workspace_id=run.workspace_id)
            self.db.commit()  # no transaction stays open while the removal runs on its own connection
            if unused and not in_use:
                # A threadpool thread, not asyncio's own: from there the graph's clean-up reaches this loop
                await run_in_threadpool(remove_document, unused, str(run.workspace_id))
        except Exception:  # noqa: BLE001 — the new copy is stored; the sync itself must go on
            logger.exception(f"Could not remove document {document_id}, which a sync replaced")
            self.db.rollback()

    def _apply_default_teams(self, run: _SyncRun, document_ids: Sequence[int]) -> None:
        """PRD-158 S2/Q5: the connection's default team(s) also reach the files a sync
        found unchanged, so choosing them later still applies to every synced file."""
        if not run.default_teams or not document_ids:
            return
        teams = list(run.default_teams)
        documents = self.db.query(Document).filter(
            Document.workspace_id == run.workspace_id, Document.id.in_(document_ids),
        ).all()
        for document in documents:
            if list(document.team_access or []) != teams:
                document.team_access = list(teams)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _record_sync_error(
        self, run: _SyncRun, cf: Dict[str, Any], existing: Optional[CloudDocument], error: str,
        tmp_path: Optional[str],
    ) -> Tuple[Optional[int], Optional[int]]:
        """Record a file's failed sync on its cloud_documents row — creating
        the row for a file never synced before (F072: a new file's failure was
        dropped, so the sync looked clean). Only "synced" rows are skipped, so
        an errored file is retried on the next sync.

        A row that holds a good copy keeps it: the last version that worked goes
        on answering. Otherwise the row takes the attempt that failed. Returns the
        document left over, for the caller to remove, so that a file which fails
        on every sync leaves one failed document and not one for each sync; and
        the document the row holds now."""
        try:
            # A failed commit earlier in this file's run leaves the session
            # unusable until rolled back; every other file commits before it
            # awaits, so nothing of theirs is pending here.
            self.db.rollback()
            attempt = self._failed_attempt(run, cf, tmp_path)
            row = existing
            if row is None:
                row = self._new_row(run, cf)
                self.db.add(row)
            left_over = None
            if attempt is not None:
                left_over = attempt if self._holds_a_good_copy(row) else row.document_id
                if left_over != attempt:
                    self._keep_teams(run, left_over, attempt)
                    row.document_id = attempt
            row.sync_status = "error"
            row.sync_error = error
            held = row.document_id  # read before the commit, which would have it queried again
            self.db.commit()
            return left_over, held
        except Exception:  # noqa: BLE001 — the sync itself must go on
            logger.exception(f"Could not record the sync failure for {cf.get('name')}")
            self.db.rollback()
            return None, None

    def _failed_attempt(self, run: _SyncRun, cf: Dict[str, Any], tmp_path: Optional[str]) -> Optional[int]:
        """The failed document this attempt left behind: the ingestion raises without
        naming it, so it is found by its bytes, its name and its maker."""
        if tmp_path is None or not os.path.exists(tmp_path):
            return None
        with open(tmp_path, "rb") as f:
            content_hash = hashlib.file_digest(f, "sha256").hexdigest()
        found = (
            self.db.query(Document.id)
            .filter(
                Document.workspace_id == run.workspace_id,
                Document.created_by == run.created_by,
                Document.filename == cf.get("name", "unknown"),
                Document.content_hash == content_hash,
                Document.status == "failed",
                ~self.db.query(CloudDocument.id).filter(CloudDocument.document_id == Document.id).exists(),
            )
            .order_by(Document.id.desc())
            .first()
        )
        return found[0] if found else None

    def _holds_a_good_copy(self, row: CloudDocument) -> bool:
        """Whether a file's row points at a document whose text is in the knowledge base."""
        held = self.db.query(Document).get(row.document_id) if row.document_id else None
        return held is not None and held.status != "failed"

    def _listing(self, connection_id: int) -> CloudListing:
        connection = self._get_connection(connection_id)
        return CloudListing(
            self.executor, connection.app_name.upper(), self._workspace_id_for_connection(connection),
        )

    def _get_connection(self, connection_id: int) -> ComposioConnection:
        connection = self.db.query(ComposioConnection).get(connection_id)
        if not connection:
            raise ValueError(f"Connection {connection_id} not found")
        return connection

    def _workspace_id_for_connection(self, connection: ComposioConnection) -> UUID:
        """Resolve workspace_id from a ComposioConnection → ComposioEntity."""
        from core.models.composio import ComposioEntity

        entity = self.db.query(ComposioEntity).get(connection.entity_id)
        if not entity:
            raise ValueError(f"Entity {connection.entity_id} not found")
        return entity.workspace_id


def _document_manager(workspace_id: UUID) -> DocumentManager:
    """The workspace's DocumentManager (full multimodal processing), with vectors in
    S3 when they are enabled."""
    from config import config as app_config

    # DATABASE_URL first (includes port), then the individual settings
    database_url = app_config.DATABASE_URL
    if database_url:
        from urllib.parse import unquote, urlparse
        parsed = urlparse(database_url)
        db_config = {
            'host': parsed.hostname,
            'port': parsed.port or 5432,
            'database': parsed.path.lstrip('/'),
            # percent-encoded in the address, as an @ or a # in a password has to be
            'user': unquote(parsed.username) if parsed.username else None,
            'password': unquote(parsed.password) if parsed.password else None
        }
    else:
        db_config = {
            'host': app_config.POSTGRES_HOST or '127.0.0.1',
            'port': int(app_config.POSTGRES_PORT or 5432),
            'database': app_config.POSTGRES_DB or 'orchestrator_db',
            'user': app_config.POSTGRES_USER or 'postgres',
            'password': app_config.POSTGRES_PASSWORD or 'postgres'
        }

    return DocumentManager(
        db_config=db_config,
        workspace_id=str(workspace_id),
        use_s3_vectors=str(app_config.S3_VECTORS_ENABLED or 'false').lower() == 'true',
        s3_bucket=app_config.S3_DOCUMENTS_BUCKET,
    )
