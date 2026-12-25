"""What ingestion passes between its stages: a document's type and status, its chunks, and its source."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class DocumentStatus(Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class DocumentType(Enum):
    PDF = "pdf"
    DOCX = "docx"
    MARKDOWN = "md"
    TEXT = "txt"
    PYTHON = "py"
    JSON = "json"
    XLSX = "xlsx"
    CSV = "csv"


@dataclass
class DocumentMetadata:
    filename: str
    file_type: str
    file_size: int
    upload_date: datetime
    processed_date: Optional[datetime] = None
    status: DocumentStatus = DocumentStatus.PENDING
    chunk_count: int = 0
    tags: Optional[List[str]] = None
    description: str = ""
    created_by: str = "system"

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data['upload_date'] = self.upload_date.isoformat()
        if self.processed_date:
            data['processed_date'] = self.processed_date.isoformat()
        data['status'] = self.status.value
        return data


@dataclass
class DocumentChunk:
    document_id: int
    chunk_index: int
    content: str
    embedding: Optional[List[float]] = None
    metadata: Optional[Dict[str, Any]] = None
    parent_content: Optional[str] = None  # Parent section for context expansion
    headers: Optional[Dict[str, str]] = None  # Header hierarchy (h1, h2, h3)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'document_id': self.document_id,
            'chunk_index': self.chunk_index,
            'content': self.content,
            'metadata': self.metadata or {},
            'parent_content': self.parent_content,
            'headers': self.headers or {}
        }


@dataclass(frozen=True)
class IngestSource:
    """One document being ingested: its row's own values, and the local file its text is read from.

    ``filename`` is the document's name, never the local file's: that one is often a random or a
    temporary name, and search results and answers cite this field."""
    document_id: int
    workspace_id: Optional[str]
    filename: str
    file_path: str
    file_type: DocumentType
    team_access: Tuple[str, ...] = ()


__all__ = ["DocumentChunk", "DocumentMetadata", "DocumentStatus", "DocumentType", "IngestSource"]
