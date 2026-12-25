"""
Ingestion Submodule
===================

Complete document ingestion pipeline:
- Document upload and management (DocumentManager)
- File parsing (PDF, DOCX, MD, TXT)
- Multimodal extraction (tables, formulas, images)
- Chunking and embedding

Usage:
    from modules.rag.ingestion import DocumentManager, DocumentStatus
    from modules.rag.ingestion.multimodal import TableProcessor, FormulaProcessor
"""

# Document Manager (full upload/storage system)
from .manager import (
    DocumentManager,
    DocumentProcessor,
    DocumentMetadata,
    DocumentChunk,
    DocumentStatus,
    DocumentType,
)

# Multimodal processors
from .multimodal import (
    TableProcessor,
    ImageProcessor,
    FormulaProcessor,
    MultimodalDocumentProcessor,
    ContentModality,
    TableExtraction,
    ImageExtraction,
    FormulaExtraction,
    create_multimodal_processor,
)

__all__ = [
    # Document Manager (main entry point for uploads)
    "DocumentManager",
    "DocumentMetadata",
    "DocumentChunk",
    "DocumentStatus",
    "DocumentType",
    
    # File reading and chunking
    "DocumentProcessor",
    
    # Multimodal
    "TableProcessor",
    "ImageProcessor",
    "FormulaProcessor",
    "MultimodalDocumentProcessor",
    "ContentModality",
    "TableExtraction",
    "ImageExtraction",
    "FormulaExtraction",
    "create_multimodal_processor",
]
