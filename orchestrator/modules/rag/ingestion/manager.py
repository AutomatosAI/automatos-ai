
"""
Document Management System for Context Engineering
=================================================

This module provides comprehensive document management capabilities including:
- Multi-format document processing (PDF, DOCX, MD, TXT)
- Intelligent chunking strategies
- Embedding generation and storage
- Document metadata management
- Source attribution and tracking
"""

import asyncio
import hashlib
import json
import logging
import mimetypes
import os
import re
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, FrozenSet, List, Optional, Tuple

import magic
# OpenAI embeddings handled by centralized manager
import psycopg2
from botocore.exceptions import ClientError

from core.database.tls import database_tls
from core.llm.clients.base import EmbeddingUnavailableError
from core.storage import FAST_FAIL, ensure_bucket, get_s3_client
from core.workspaces.audit_capture import record_with_cursor
from modules.rag.chunking.text_splitters import PythonCodeTextSplitter, RecursiveCharacterTextSplitter  # PRD-262 US-026
from modules.rag.ingestion.chunk_preparation import prepared_chunks
from modules.rag.ingestion.chunk_store import replace_chunks
from modules.rag.ingestion.connection import own_connection
from modules.rag.ingestion.document_status import mark_failed, start_ingest
from modules.rag.ingestion.extracted_elements import store_elements
from modules.rag.ingestion.extraction import document_text
from modules.rag.ingestion.new_version import NewVersion, put_in_place, uploads_holding
from modules.rag.ingestion.records import (
    DocumentChunk, DocumentMetadata, DocumentStatus, DocumentType, IngestSource,
)
from modules.rag.ingestion.section_chunks import sections_first  # F311 (night 9)
from modules.rag.ingestion.table_text import docx_text, markdown_table

# Use SemanticChunker from RAG module
try:
    from modules.rag.chunking.semantic_chunker import SemanticChunker, ChunkingStrategy
    SEMANTIC_CHUNKER_AVAILABLE = True
except ImportError:
    SEMANTIC_CHUNKER_AVAILABLE = False

logger = logging.getLogger(__name__)

# F063: whether the legacy entity table exists, read once per process. The
# answer only changes with a migration, so there is no reason to ask on every
# upload.
_KB_ENTITIES_EXISTS: Optional[bool] = None


def _kb_entities_table_exists(cursor) -> bool:
    """True only when ``kb_entities`` is a real table.

    Fails SAFE to False: when in doubt, skip the paid extraction rather than
    pay for a result with nowhere to go.
    """
    global _KB_ENTITIES_EXISTS
    if _KB_ENTITIES_EXISTS is not None:
        return _KB_ENTITIES_EXISTS
    try:
        cursor.execute("SELECT to_regclass('public.kb_entities') IS NOT NULL")
        row = cursor.fetchone()
        _KB_ENTITIES_EXISTS = bool(row and row[0])
    except Exception:  # noqa: BLE001
        logger.debug("kb_entities existence check failed — skipping entity extraction", exc_info=True)
        return False
    return _KB_ENTITIES_EXISTS


def _log_cache_split(total: int, misses: int, stale: int, target_dim: int) -> None:
    """The embedding cache's answer for a batch, in the log."""
    if stale:
        logger.warning(f"Embedding cache: {stale} stale entries (dim != {target_dim}), truncating/regenerating")
    if total > misses:
        logger.info(f"Embedding cache: {total - misses}/{total} hits, {misses} misses")


# A Markdown table's separator row: | --- | :---: | ---: |
_TABLE_SEPARATOR_RE = re.compile(r"^\|(\s*:?-{3,}:?\s*\|)+\s*$")
TABLE_CHUNK_CHARS = 1200   # a spreadsheet chunk: its table's header plus rows up to about this size


class DocumentProcessor:
    """Handles processing of different document types"""
    
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
        self.code_splitter = PythonCodeTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
    
    def detect_file_type(self, file_path: str) -> DocumentType:
        """Detect file type using magic numbers and extension"""
        try:
            mime_type = magic.from_file(file_path, mime=True)
            extension = Path(file_path).suffix.lower()
            
            if mime_type == 'application/pdf' or extension == '.pdf':
                return DocumentType.PDF
            elif mime_type in ['application/vnd.openxmlformats-officedocument.wordprocessingml.document'] or extension == '.docx':
                return DocumentType.DOCX
            elif extension in ['.md', '.markdown']:
                return DocumentType.MARKDOWN
            elif extension == '.py':
                return DocumentType.PYTHON
            elif extension == '.json':
                return DocumentType.JSON
            elif mime_type in ['application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'] or extension == '.xlsx':
                return DocumentType.XLSX
            elif mime_type in ['text/csv'] or extension == '.csv':
                return DocumentType.CSV
            else:
                return DocumentType.TEXT
        except Exception as e:
            logger.warning(f"Could not detect file type for {file_path}: {e}")
            return DocumentType.TEXT
    
    def extract_text_from_pdf(self, file_path: str) -> str:
        """A PDF's plain text, read with pdfplumber; raises when it can't be read or holds no text."""
        import pdfplumber

        text = ""
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                # A character drawn twice on one spot (some PDFs' bold) is read once; "committee 1000" stays
                page_text = page.dedupe_chars().extract_text()
                if page_text:
                    # Remove null characters and other problematic characters
                    page_text = page_text.replace('\x00', '').replace('\x01', '').replace('\x02', '')
                    text += page_text + "\n"
        if not text.strip():
            raise ValueError(f"PDF {file_path} contains no extractable text; it may be a scan")
        return text.strip()

    def extract_text_from_docx(self, file_path: str) -> str:
        """Extract text from DOCX file"""
        from docx import Document as DocxDocument

        try:
            doc = DocxDocument(file_path)
            return docx_text(doc)
        except Exception as e:
            logger.error(f"Error extracting text from DOCX {file_path}: {e}")
            raise

    def _extract_spreadsheet_xlsx(self, file_path: str) -> str:
        """Extract XLSX spreadsheet data as Markdown tables for LLM consumption."""
        try:
            import openpyxl
        except ImportError:
            logger.warning("openpyxl not installed, cannot extract spreadsheet")
            return ""

        wb = openpyxl.load_workbook(file_path, data_only=True)
        parts = []

        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = list(ws.iter_rows(values_only=True))
            if not rows:
                continue

            parts.append(f"## Sheet: {sheet_name}\n")

            parts.append(markdown_table(rows))

        return "\n\n".join(parts)

    def _extract_spreadsheet_csv(self, file_path: str) -> str:
        """Extract CSV data as a Markdown table for LLM consumption."""
        import csv

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                reader = csv.reader(f)
                rows = list(reader)
        except UnicodeDecodeError:
            with open(file_path, 'r', encoding='latin-1') as f:
                reader = csv.reader(f)
                rows = list(reader)

        return markdown_table(rows)

    def extract_text_from_file(self, file_path: str) -> str:
        """Extract text from any supported file type"""
        file_type = self.detect_file_type(file_path)

        if file_type == DocumentType.PDF:
            text = self.extract_text_from_pdf(file_path)
        elif file_type == DocumentType.DOCX:
            text = self.extract_text_from_docx(file_path)
        elif file_type == DocumentType.XLSX:
            text = self._extract_spreadsheet_xlsx(file_path)
        elif file_type == DocumentType.CSV:
            text = self._extract_spreadsheet_csv(file_path)
        else:
            # For text-based files (MD, TXT, PY, JSON)
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    text = f.read()
            except UnicodeDecodeError:
                # Try with different encoding
                with open(file_path, 'r', encoding='latin-1') as f:
                    text = f.read()
        
        # Clean any remaining null characters from all text sources
        if text:
            text = text.replace('\x00', '').replace('\x01', '').replace('\x02', '')
        
        return text
    
    def _chunk_table_rows(self, text: str, file_type: DocumentType, metadata: Dict = None) -> List[DocumentChunk]:
        """F086: a spreadsheet (CSV, XLSX — extracted as Markdown tables) is chunked
        by ROWS, and every chunk carries its table's header, so each row can be
        retrieved with its column names. Night 3's 30-row café sheet came back as
        8 of 30 rows, its second half stored without headers. Lines outside a
        table (a sheet title) ride with the next table's header."""
        lines = text.splitlines()
        contents: List[str] = []
        preamble: List[str] = []
        i = 0
        while i < len(lines):
            line = lines[i]
            if (line.startswith("|") and i + 1 < len(lines)
                    and _TABLE_SEPARATOR_RE.match(lines[i + 1].strip())):
                header = "\n".join([*preamble, line, lines[i + 1]])
                preamble = []
                i += 2
                batch: List[str] = []
                while i < len(lines) and lines[i].startswith("|"):
                    row = lines[i]
                    if batch and len(header) + sum(len(r) + 1 for r in batch) + len(row) > TABLE_CHUNK_CHARS:
                        contents.append(header + "\n" + "\n".join(batch))
                        batch = []
                    batch.append(row)
                    i += 1
                contents.append(header + ("\n" + "\n".join(batch) if batch else ""))
                continue
            if line.strip():
                preamble.append(line)
            i += 1
        if preamble:
            contents.append("\n".join(preamble))
        return [
            DocumentChunk(
                document_id=0, chunk_index=n, content=content,
                metadata={'file_type': file_type.value, 'chunk_size': len(content), 'table_rows': True,
                          **(metadata or {})},
                parent_content=None, headers={},
            )
            for n, content in enumerate(contents)
        ]

    @sections_first  # F311 (night 9): a Markdown document with headings is chunked by section
    def chunk_document(self, text: str, file_type: DocumentType, metadata: Dict = None) -> List[DocumentChunk]:
        """
        Split document into chunks using EXISTING SemanticChunker.
        
        Uses context_engineering/chunking/semantic_chunker.py which has:
        - SEMANTIC_SIMILARITY strategy
        - INFORMATION_DENSITY strategy  
        - TOPIC_COHERENCE strategy
        - HIERARCHICAL strategy
        - ADAPTIVE strategy
        
        Plus mathematical foundations (entropy, information theory).
        """
        chunks = []

        if file_type in (DocumentType.CSV, DocumentType.XLSX):
            table_chunks = self._chunk_table_rows(text, file_type, metadata)
            if table_chunks:
                return table_chunks

        # USE EXISTING SEMANTIC CHUNKER (NOT A DUPLICATE!)
        if SEMANTIC_CHUNKER_AVAILABLE:
            try:
                # Use TOPIC_COHERENCE — fast keyword-based chunking (no local model)
                # ADAPTIVE runs 3 strategies with embedding calls = ~18s/batch on CPU
                semantic_chunker = SemanticChunker(
                    strategy=ChunkingStrategy.TOPIC_COHERENCE,
                    target_chunk_size=500,
                    min_chunk_size=100,
                    max_chunk_size=1500,
                    overlap_ratio=0.1,
                    similarity_threshold=0.7
                )
                semantic_chunker._use_embeddings = False  # Skip local model loading
                
                doc_id = metadata.get('document_id') if metadata else None
                semantic_chunks = semantic_chunker.chunk_text(text, document_id=str(doc_id) if doc_id else None)
                
                for i, sc in enumerate(semantic_chunks):
                    chunk_metadata = {
                        'file_type': file_type.value,
                        'chunk_size': len(sc.content),
                        # Preserve mathematical metrics from SemanticChunker
                        'entropy': sc.metadata.entropy,
                        'topic_coherence': sc.metadata.topic_coherence,
                        'semantic_density': sc.metadata.semantic_density,
                        'importance_score': sc.metadata.importance_score,
                        **(metadata or {})
                    }
                    
                    chunks.append(DocumentChunk(
                        document_id=0,
                        chunk_index=i,
                        content=sc.content,
                        metadata=chunk_metadata,
                        parent_content=None,  # SemanticChunker handles this differently
                        headers={}
                    ))
                
                logger.info(f"SemanticChunker (TOPIC_COHERENCE) created {len(chunks)} chunks with entropy/coherence metrics")
                return chunks
                
            except Exception as e:
                logger.warning(f"SemanticChunker failed, falling back to basic chunking: {e}")
                import traceback
                traceback.print_exc()
        
        # FALLBACK: Use basic splitters for non-markdown or if SmartChunker fails
        if file_type == DocumentType.PYTHON:
            docs = self.code_splitter.create_documents([text])
        else:
            docs = self.text_splitter.create_documents([text])
        
        # POST-PROCESS: Filter and merge chunks
        valid_chunks = []
        chunk_index = 0
        
        for doc in docs:
            content = doc.page_content.strip()
            
            # FILTER OUT BAD CHUNKS: separators, empty, too short
            if not content or len(content) < 50:
                continue
            
            # Skip chunks that are just separators or code fences
            if content in ['---', '```', '```python', '```javascript', '```typescript', '```json', '```yaml', '```bash']:
                continue
            
            # Skip chunks that are mostly separators/whitespace
            without_separators = content.replace('-', '').replace('=', '').replace('_', '').replace('#', '').replace('`', '').replace('*', '').strip()
            if len(without_separators) < 30:
                continue
            
            # Skip chunks that are just markdown headers with no content
            if content.count('\n') == 0 and content.startswith('#'):
                continue
            
            # Check if chunk has meaningful content (not just formatting)
            words = without_separators.split()
            if len(words) < 5:
                continue
            
            chunk_metadata = {
                'file_type': file_type.value,
                'chunk_size': len(content),
                **(metadata or {})
            }
            
            valid_chunks.append(DocumentChunk(
                document_id=0,
                chunk_index=chunk_index,
                content=content,
                metadata=chunk_metadata
            ))
            chunk_index += 1
        
        return valid_chunks

class DocumentManager:
    """Main document management class"""

    def __init__(
        self,
        db_config: Dict[str, str],
        workspace_id: Optional[str] = None,
        use_s3_vectors: bool = False,
        s3_bucket: Optional[str] = None
    ):
        self.db_config = database_tls().with_libpq_params(db_config)
        self.processor = DocumentProcessor()
        self.workspace_id = workspace_id
        self.use_s3_vectors = use_s3_vectors
        self._s3_backend = None

        # S3 configuration for document storage. The client comes from the
        # core.storage factory (PRD-233 S4; honours S3_ENDPOINT_URL for MinIO)
        # on FIRST USE — constructing a DocumentManager performs no network I/O.
        # The FAST_FAIL profile keeps the PRD-164 contract: bounded timeouts and
        # a single attempt, so a slow/unreachable/unconfigured object store
        # fails a document op in seconds instead of hanging the process (this
        # was a 90s faulthandler hang in CI when no creds were present).
        from config import config as app_config
        self.s3_bucket = s3_bucket or app_config.S3_DOCUMENTS_BUCKET

        logger.info(f"✅ DocumentManager initialized with S3 document storage: bucket={self.s3_bucket}")

        # Initialize S3 vectors backend if enabled
        if self.use_s3_vectors:
            if not self.workspace_id:
                raise ValueError("workspace_id required when use_s3_vectors=True")
            from modules.search.vector_store import get_vector_store
            self._s3_backend = get_vector_store(
                backend="s3_vectors",
                workspace_id=self.workspace_id
            )
            logger.info(f"✅ DocumentManager using S3 vectors for workspace {workspace_id}")
        
        # Use centralized embedding manager
        from core.llm import create_embedding_manager
        self.embedding_manager = create_embedding_manager()
        logger.info(f"DocumentManager using {self.embedding_manager.get_provider_info()['provider']} embeddings")

    @property
    def s3_client(self):
        """The process-wide fast-fail S3 client (core.storage) — built on first use."""
        return get_s3_client(FAST_FAIL)

    def _ensure_s3_bucket_exists(self):
        """Self-create the documents bucket before the first write.

        Runs lazily (first upload), not at construction. Only creates against a
        configured endpoint (MinIO); on AWS the bucket is infrastructure and
        ``ensure_bucket`` is a no-op. A failed check must NOT crash the write
        path here — the put that follows surfaces the precise error itself.
        """
        try:
            ensure_bucket(self.s3_bucket, self.s3_client)
        except Exception as e:
            logger.warning(f"⚠️ S3 bucket check skipped (S3 unavailable — continuing): {e}")

    def _calculate_file_hash(self, file_path: str) -> str:
        """Calculate SHA-256 hash of file for deduplication"""
        hash_sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_sha256.update(chunk)
        return hash_sha256.hexdigest()

    def _upload_to_s3(self, file_path: str, document_id: int, filename: str) -> str:
        """
        Upload document to S3 with workspace isolation.

        Returns S3 key (path) for the uploaded file.
        Structure: workspaces/{workspace_id}/documents/{document_id}_{filename}
        """
        if not self.workspace_id:
            raise ValueError("workspace_id required for S3 upload")

        # S3 key with workspace isolation
        s3_key = f"workspaces/{self.workspace_id}/documents/{document_id}_{filename}"

        self._ensure_s3_bucket_exists()
        try:
            with open(file_path, 'rb') as f:
                self.s3_client.put_object(
                    Bucket=self.s3_bucket,
                    Key=s3_key,
                    Body=f,
                    ContentType=mimetypes.guess_type(filename)[0] or 'application/octet-stream'
                )
            logger.info(f"✅ Uploaded document to S3: s3://{self.s3_bucket}/{s3_key}")
            return s3_key
        except ClientError as e:
            logger.error(f"Failed to upload document to S3: {e}")
            raise

    def _download_from_s3(self, s3_key: str, local_path: str) -> None:
        """Download document from S3 to local path for processing."""
        try:
            self.s3_client.download_file(self.s3_bucket, s3_key, local_path)
            logger.info(f"✅ Downloaded from S3: {s3_key} → {local_path}")
        except ClientError as e:
            logger.error(f"Failed to download from S3: {e}")
            raise
    
    async def upload_document(self, file_path: str, filename: str = None,
                            tags: List[str] = None, description: str = "",
                            created_by: str = "system",
                            source_type: Optional[str] = None) -> int:
        """Upload and process a document.

        ``source_type`` (PRD-164 S3, Q58): provenance scope. ``None`` for a
        regular upload; ``'agent_output'`` when the knowledge flywheel routes
        an agent output (mission synthesis / generated document / report)
        through this manager.
        """
        try:
            filename = filename or os.path.basename(file_path)
            document_id, s3_key, file_type = await asyncio.to_thread(
                self._receive_upload, file_path, filename, tags, description, created_by, source_type)
            if s3_key is None:
                return document_id
            # Process document (it will read from local temp file)
            await self._process_document(document_id, file_path, file_type, s3_key, filename=filename)
            logger.info("Document uploaded successfully with ID: %s", document_id)
            return document_id
        except Exception:
            logger.exception("Error uploading document %s", filename)
            raise

    async def replace_upload(self, document_id: int, file_path: str, filename: str) -> None:
        """Put a file's new version in the place of what a document holds, under the same id
        (``modules.rag.ingestion.new_version``). Raises when it cannot be processed, with the
        document as it was. The caller has checked that the document is this workspace's."""
        file_type = await asyncio.to_thread(self.processor.detect_file_type, file_path)
        await put_in_place(self, document_id, NewVersion(
            local_path=file_path, filename=filename, file_type=file_type, file_size=os.path.getsize(file_path),
            content_hash=await asyncio.to_thread(self._calculate_file_hash, file_path),
        ))

    async def holding(self, file_path: str) -> FrozenSet[int]:
        """This workspace's processed uploads with exactly this file's bytes. When there is one,
        ``upload_document`` processes nothing and answers with one of them."""
        content_hash = await asyncio.to_thread(self._calculate_file_hash, file_path)
        return await asyncio.to_thread(uploads_holding, self.db_config, self.workspace_id, content_hash)

    def _receive_upload(self, file_path: str, filename: str, tags: Optional[List[str]], description: str,
                        created_by: str, source_type: Optional[str]) -> Tuple[int, Optional[str], DocumentType]:
        """Look the file over and record it: ``_record_upload``'s answer, and the file's type."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        file_type = self.processor.detect_file_type(file_path)
        metadata = DocumentMetadata(
            filename=filename, file_type=file_type.value, file_size=os.path.getsize(file_path),
            upload_date=datetime.now(), tags=tags or [], description=description,
            created_by=created_by,
        )
        content_hash = self._calculate_file_hash(file_path)
        document_id, s3_key = self._record_upload(file_path, metadata, content_hash, source_type)
        return document_id, s3_key, file_type

    def _record_upload(self, file_path: str, metadata: DocumentMetadata, content_hash: str,
                       source_type: Optional[str]) -> Tuple[int, Optional[str]]:
        """Store an upload's ``documents`` row and its source copy in object storage.

        Returns ``(document_id, s3_key)``. When the workspace already holds a
        processed copy of these exact bytes in the same provenance scope, nothing
        is written and its id comes back with ``s3_key`` None.

        F357 (5 Oct): a manager without a workspace refuses before it touches
        the database. Its duplicate lookup could match no tenant's documents and
        its row would belong to none, so there is nothing safe for it to do.
        """
        if not self.workspace_id:
            raise ValueError("workspace_id required to upload a document")
        conn = psycopg2.connect(**self.db_config)
        try:
            cursor = conn.cursor()
            existing_id = self._processed_copy(cursor, content_hash, source_type)
            if existing_id is not None:
                logger.info("Document with hash %s already processed as ID %s", content_hash, existing_id)
                return existing_id, None
            document_id = self._insert_document(cursor, metadata, content_hash, source_type)
            conn.commit()
            try:
                s3_key = self._upload_to_s3(file_path, document_id, metadata.filename)
            except Exception:
                # The row is there already: it says so, rather than stay "processing" for ever.
                cursor.execute("UPDATE documents SET status = %s WHERE id = %s",
                               (DocumentStatus.FAILED.value, document_id))
                conn.commit()
                raise
            cursor.execute("UPDATE documents SET file_path = %s WHERE id = %s",
                           (f"s3://{self.s3_bucket}/{s3_key}", document_id))
            conn.commit()
            return document_id, s3_key
        finally:
            conn.close()

    def _processed_copy(self, cursor, content_hash: str, source_type: Optional[str]) -> Optional[int]:
        """The id of this workspace's processed document with these bytes, or None.

        Matched on ``content_hash``, the column the model and the upload API use
        (#834), within the caller's workspace and provenance scope: an agent
        output never stands in for the owner's upload, nor the reverse (F305).
        A copy that failed or is still processing is left alone — the upload
        gets a row of its own rather than deleting someone else's document.

        F357 (5 Oct): the workspace filter is what keeps tenants apart. Before
        #834 the lookup was ``WHERE file_hash = %s`` across every workspace, so
        identical bytes returned another tenant's document id.
        """
        cursor.execute(
            "SELECT id FROM documents WHERE content_hash = %s AND workspace_id = %s "
            "AND source_type IS NOT DISTINCT FROM %s AND status = %s ORDER BY id DESC LIMIT 1",
            (content_hash, self.workspace_id, source_type, DocumentStatus.COMPLETED.value),
        )
        row = cursor.fetchone()
        return row[0] if row else None

    def _insert_document(self, cursor, metadata: DocumentMetadata, content_hash: str,
                         source_type: Optional[str]) -> int:
        """Insert the upload's ``documents`` row, status processing, and return its id.

        Writes the model's columns (``core.models.core.Document``):
        ``content_hash`` and ``doc_metadata``. The legacy ``file_hash`` and
        ``metadata`` were dropped by migration 208275450a15 and are not on the
        model, so no database has them (#834).
        """
        cursor.execute(
            """
            INSERT INTO documents (filename, file_type, file_size, upload_date, status, doc_metadata,
                                   created_by, tags, description, content_hash, workspace_id,
                                   source_type)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (metadata.filename, metadata.file_type, metadata.file_size, metadata.upload_date,
             DocumentStatus.PROCESSING.value, json.dumps(metadata.to_dict()), metadata.created_by,
             metadata.tags, metadata.description, content_hash, self.workspace_id, source_type),
        )
        document_id = cursor.fetchone()[0]
        record_with_cursor(cursor, "documents", None, {
            "id": document_id, "workspace_id": self.workspace_id, "filename": metadata.filename,
            "file_type": metadata.file_type, "file_size": metadata.file_size, "tags": metadata.tags,
            "source_type": source_type,
        })
        return document_id

    async def _process_document(self, document_id: int, file_path: str, file_type: DocumentType, s3_key: Optional[str] = None, filename: str = None, update_graph: bool = True):
        """
        Process document: extract text, chunk, embed and store, in place of what it held before.

        Everything that parses, or waits on Postgres or object storage, runs in a thread, one
        stage at a time and each on a connection of its own. So the event loop keeps serving,
        and no connection is held while a model is asked.

        Args:
            document_id: Database document ID
            file_path: Local temp file path for processing
            file_type: Document type
            s3_key: S3 key where document is stored (for reference)
            filename: Real document filename (not the temp path basename); the
                document row's own when left out
            update_graph: schedule the knowledge-graph update (a re-ingest of the
                same source leaves the graph as it was — it is built from the
                source, not the chunks)
        """
        logger.info(f"Starting document processing for document {document_id}, type: {file_type} (S3: {s3_key})")
        try:
            chunk_count = await self._ingest(document_id, file_path, file_type, filename)
        except asyncio.CancelledError:
            await asyncio.shield(asyncio.to_thread(mark_failed, self.db_config, document_id, only_if_processing=True))
            raise
        except Exception as e:
            logger.exception("Error processing document %s", document_id)
            await asyncio.to_thread(mark_failed, self.db_config, document_id)
            self._emit_ingest_heartbeat(
                document_id=document_id, status="down",
                detail=f"doc {document_id} ingest failed: {type(e).__name__}",
            )
            raise
        logger.info(f"Document {document_id} processed successfully with {chunk_count} chunks")
        self._emit_ingest_heartbeat(
            document_id=document_id, status="green",
            detail=f"doc {document_id} ingest ok ({chunk_count} chunks)",
        )
        if update_graph:
            self._schedule_graph_update(document_id, file_path)

    async def _ingest(self, document_id: int, file_path: str, file_type: DocumentType,
                      filename: Optional[str]) -> int:
        """The stages of ``_process_document``, in order. Returns how many chunks were stored."""
        source = await asyncio.to_thread(start_ingest, self.db_config, document_id, file_path, file_type, filename)
        text = await asyncio.to_thread(document_text, self.processor, source)
        logger.info(f"Extracted {len(text)} characters from document {document_id}")
        await asyncio.to_thread(store_elements, self.db_config, source, text)
        await self._record_entities(source, text)
        chunks, kept = await asyncio.to_thread(prepared_chunks, self.processor, source, text)

        # PRD-188 S2: situate each chunk within its document BEFORE embedding, so the
        # annotated text is what is embedded and stored. An annotation never fails an ingest.
        from config import config as app_config
        if chunks and app_config.RAG_CONTEXTUAL_ANNOTATIONS_ENABLED:
            from modules.rag.ingestion.contextual_annotator import annotate_chunks
            chunks = await annotate_chunks(chunks, text)

        chunks = await self._embedded(chunks)
        vectors = self._s3_backend if self.use_s3_vectors else None
        await asyncio.to_thread(replace_chunks, self.db_config, vectors, source, chunks, kept)
        return len(chunks)

    async def _embedded(self, chunks: List[DocumentChunk]) -> List[DocumentChunk]:
        """``chunks`` with their embeddings."""
        if not chunks:
            return []
        texts = [chunk.content for chunk in chunks]
        try:
            embeddings = await self._generate_embeddings_batch(texts)
        except Exception as e:  # noqa: BLE001 — the sequential pass raises if it fails too
            logger.warning(f"Batch embedding failed ({e}), falling back to sequential")
            embeddings = [await self._generate_embedding(content) for content in texts]
        return [replace(chunk, embedding=embedding) for chunk, embedding in zip(chunks, embeddings, strict=True)]

    def _schedule_graph_update(self, document_id: int, file_path: str) -> None:
        """PRD-126: the knowledge graph learns the document in the background. Best effort."""
        if not self.workspace_id:
            return
        try:
            from modules.knowledge.graph_service import get_graph_service
            get_graph_service().schedule_incremental_update(
                str(self.workspace_id),
                [{"type": "document", "path": file_path, "id": document_id}],
            )
        except Exception:  # noqa: BLE001 — the document is stored; only its graph facts are late
            logger.warning("Graph update skipped for document %s", document_id, exc_info=True)

    def _entities_are_kept(self) -> bool:
        """Whether this database has the legacy entity table (asked once per process)."""
        if _KB_ENTITIES_EXISTS is not None:
            return _KB_ENTITIES_EXISTS
        with own_connection(self.db_config) as conn:
            return _kb_entities_table_exists(conn.cursor())

    async def _record_entities(self, source: IngestSource, text: str) -> None:
        """F063: the legacy entity pass. It pays for two model calls (entities, then their
        relationships) and writes to ``kb_entities``, a table no migration creates, so it runs only
        where that table exists. The knowledge graph (PRD-165) is where entities live. Never raises."""
        try:
            if not await asyncio.to_thread(self._entities_are_kept):
                return
            from modules.search.services.entity_extractor import EntityExtractor

            extractor = EntityExtractor()
            entities = await extractor.extract_entities(text, use_llm=True, max_entities=30)
            await asyncio.to_thread(self._store_entities, source, entities)
            if len(entities) >= 2:
                relationships = await extractor.extract_relationships(text, entities, max_relationships=20)
                await asyncio.to_thread(self._store_relationships, source, relationships)
        except Exception:  # noqa: BLE001 — an extra: the document is ingested without it
            logger.warning("Entity extraction failed for document %s", source.document_id, exc_info=True)

    def _store_entities(self, source: IngestSource, entities: List[Any]) -> None:
        from modules.search.services.entity_extractor import create_entity_mention, create_or_get_entity

        async def write(cursor) -> None:
            for entity in entities:
                entity_id = await create_or_get_entity(
                    cursor, entity.entity_name, entity.entity_type, entity.canonical_name,
                    entity.description, workspace_id=source.workspace_id,
                )
                await create_entity_mention(
                    cursor, source.document_id, entity_id, entity.mention_context,
                    entity.confidence, entity.position, "llm",
                )

        self._write_in_one_transaction(write)

    def _store_relationships(self, source: IngestSource, relationships: List[Any]) -> None:
        from modules.search.services.entity_extractor import create_entity_relationship

        async def write(cursor) -> None:
            for rel in relationships:
                await create_entity_relationship(
                    cursor, rel.from_entity, rel.to_entity, rel.relationship_type, rel.strength,
                    source.document_id, rel.evidence, workspace_id=source.workspace_id,
                )

        self._write_in_one_transaction(write)

    def _write_in_one_transaction(self, write: Callable[[Any], Awaitable[None]]) -> None:
        """Run ``write(cursor)`` to its end in this worker thread, and commit. The entity helpers are
        coroutines that only use the cursor."""
        with own_connection(self.db_config) as conn:
            asyncio.run(write(conn.cursor()))
            conn.commit()

    def _emit_ingest_heartbeat(
        self, document_id: int, status: str, detail: str = ""
    ) -> None:
        """W3-S1 wiring: best-effort RAG primitive_check emit.

        Never raises — a heartbeat write failure must not surface as an
        ingest failure (the §H 'observable' line is best-effort by design;
        mirrors the same swallow guarantee in ``emit_primitive_finding``).
        Silently skips when no ``workspace_id`` is in play — no per-workspace
        tile to update, and A4 forbids fabricating a default.
        """
        try:
            if not self.workspace_id:
                return
            from services.heartbeat_service import emit_primitive_finding

            emit_primitive_finding(
                str(self.workspace_id), "rag", status, detail
            )
        except Exception:
            logger.error(
                f"RAG heartbeat emit failed for doc {document_id}",
                exc_info=True,
            )
    
    def _get_target_dimension(self) -> int:
        """Get the configured embedding dimension for validation."""
        try:
            return self.embedding_manager.get_dimension()
        except Exception:
            from config import config as app_config
            return int(app_config.S3_VECTORS_DIMENSION or 2048)

    def _ensure_embedding_dimension(self, embedding: List[float]) -> List[float]:
        """Truncate embedding to target dimension if needed (Matryoshka support)."""
        target = self._get_target_dimension()
        if len(embedding) > target:
            return embedding[:target]
        return embedding

    async def _generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for text with caching.

        The cache is keyed by the embedding manager's space (provider, model and size:
        ``EmbeddingManager.space_key``), so a vector another model made is never served for this
        one (PRD-278 Wave 5); within one space a longer cached vector is cut to size, as before.
        """
        try:
            from core.cache import get_cache_service
            cache = get_cache_service()
            await self.embedding_manager.ready()  # a due load of the provider runs in a thread, not on the loop
            space = self.embedding_manager.space_key()
            target_dim = self._get_target_dimension()

            cached_embedding = cache.get_embedding(text, model=space)
            if cached_embedding is not None:
                if len(cached_embedding) == target_dim:
                    logger.debug("Using cached embedding (saved API call)")
                    return cached_embedding
                if len(cached_embedding) > target_dim:
                    truncated = cached_embedding[:target_dim]
                    cache.set_embedding(text, truncated, model=space)
                    logger.debug(f"Truncated cached embedding {len(cached_embedding)}→{target_dim}")
                    return truncated
                logger.warning(f"Cached embedding dim {len(cached_embedding)} < {target_dim}, regenerating")

            embedding = await self.embedding_manager.generate_embedding(text)
            cache.set_embedding(text, embedding, model=space)
            logger.debug("Cached new embedding")
            return embedding
        except Exception as e:
            logger.error(f"Error generating embedding: {e}")
            raise

    @staticmethod
    def _split_cached(texts: List[str], cached: Dict[str, Optional[List[float]]],
                      target_dim: int) -> Tuple[List[Optional[List[float]]], List[int], Dict[str, List[float]], int]:
        """Each text's cached vector at the target size (a longer one cut to it), and what is left
        to embed: (results, the positions to embed, the cut vectors to cache again, stale count)."""
        results: List[Optional[List[float]]] = [None] * len(texts)
        misses: List[int] = []
        recache: Dict[str, List[float]] = {}
        stale = 0
        for i, text in enumerate(texts):
            emb = cached.get(text)
            if emb is not None and len(emb) == target_dim:
                results[i] = emb
            elif emb is not None and len(emb) > target_dim:
                results[i] = recache[text] = emb[:target_dim]
                stale += 1
            else:
                misses.append(i)
                stale += 0 if emb is None else 1  # too short: embedded again
        return results, misses, recache, stale

    async def _generate_embeddings_batch(self, texts: List[str], max_concurrent: int = 5) -> List[List[float]]:
        """
        Generate embeddings for multiple texts with caching and parallel processing.

        Checks the cache (keyed by the embedding space, as ``_generate_embedding``), then
        batch-embeds only the misses. Any failure but one falls back to embedding the texts one
        at a time; ``EmbeddingUnavailableError`` (no provider, or one that will not work until it
        is changed: PRD-278 Wave 5) raises at once, since one at a time would meet it again.
        """
        try:
            from core.cache import get_cache_service
            cache = get_cache_service()
            await self.embedding_manager.ready()  # a due load of the provider runs in a thread, not on the loop
            space = self.embedding_manager.space_key()
            target_dim = self._get_target_dimension()
            cached = await asyncio.to_thread(cache.get_embeddings_batch, texts, model=space)
            results, misses, recache, stale = self._split_cached(texts, cached, target_dim)
            _log_cache_split(len(texts), len(misses), stale, target_dim)
            if recache:
                await asyncio.to_thread(cache.set_embeddings_batch, recache, model=space)
                logger.info(f"Re-cached {len(recache)} truncated embeddings")
            if not misses:
                return results

            new_embeddings = await self.embedding_manager.generate_embeddings_batch(
                [texts[i] for i in misses], max_concurrent=max_concurrent)
            fresh = {}
            for idx, emb in zip(misses, new_embeddings):
                results[idx] = fresh[texts[idx]] = emb
            if fresh:
                await asyncio.to_thread(cache.set_embeddings_batch, fresh, model=space)
                logger.info(f"Cached {len(fresh)} new embeddings")
            return results
        except EmbeddingUnavailableError:
            raise
        except Exception as e:  # noqa: BLE001 — as before: the sequential pass raises if it fails too
            logger.warning(f"Batch embedding with cache failed ({e}), falling back to sequential")
            return [await self._generate_embedding(t) for t in texts]
    
    def clear_chunks(self, document_id: int) -> int:
        """F086 re-ingest: drop a document's chunks and S3 vectors and keep the
        document row, so ``_process_document`` can run again under the same id
        (it replaces the document's table and formula rows itself). Returns the
        number of chunks removed."""
        conn = psycopg2.connect(**self.db_config)
        try:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM document_chunks WHERE document_id = %s", (document_id,))
            removed = cursor.rowcount
            conn.commit()
            cursor.close()
        finally:
            conn.close()
        if self.use_s3_vectors and self._s3_backend:
            self._s3_backend.delete_documents(str(document_id))
        return removed

    # What the DELETE below returns, for the deleted document's audit row (PRD-313).
    _RECORDED = ("id", "workspace_id", "filename", "file_type", "file_size", "source_type")

    def delete_document(self, document_id: int) -> bool:
        """Delete document, all its chunks, and any S3-stored vectors.

        §H 'delete removes the vector': in S3 Vectors mode the manager must
        also drop the chunk-vectors for the doc — Postgres-only delete left
        orphan vectors in the per-workspace index, breaking the contract.
        S3 cleanup is best-effort after the Postgres commit: a flaky S3
        outage MUST NOT block a delete the foreground row was already gone
        for. Logged loudly so the orphan is reconcilable; the next vector
        search filters by workspace + the doc_id is gone from Postgres so
        the orphan never surfaces.
        """
        try:
            conn = psycopg2.connect(**self.db_config)
            cursor = conn.cursor()

            # The row first, as an ingestion holds it (chunk_store), so the two take turns
            cursor.execute("SELECT id FROM documents WHERE id = %s FOR UPDATE", (document_id,))
            # Then the chunks, before the row they belong to (foreign key)
            cursor.execute("DELETE FROM document_chunks WHERE document_id = %s", (document_id,))

            # Delete document
            cursor.execute(
                "DELETE FROM documents WHERE id = %s RETURNING id, workspace_id, filename, file_type, file_size, source_type",
                (document_id,))

            deleted = cursor.rowcount > 0
            gone = cursor.fetchone()
            if gone is not None:
                record_with_cursor(cursor, "documents", dict(zip(self._RECORDED, gone)), None)
            conn.commit()
            cursor.close()
            conn.close()

            # S3 vector cleanup — only meaningful in S3 Vectors mode (legacy
            # pgvector path stores the vectors next to the chunks, already gone).
            if self.use_s3_vectors and self._s3_backend:
                try:
                    vectors_deleted = self._s3_backend.delete_documents(
                        str(document_id)
                    )
                    logger.info(
                        f"Deleted {vectors_deleted} S3 vectors for document "
                        f"{document_id}"
                    )
                except Exception:
                    logger.error(
                        f"S3 vector delete failed for doc {document_id} "
                        f"(postgres delete already committed)",
                        exc_info=True,
                    )

            logger.info(f"Document {document_id} deleted: {deleted}")
            return deleted

        except Exception as e:
            logger.error(f"Error deleting document {document_id}: {e}")
            raise
