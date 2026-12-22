"""
Multimodal Content Processors
==============================

Implements specialized processors for different content modalities:
- Tables: Extract and structure tabular data
- Images: Extract, describe, and analyze visual content
- Formulas: Parse and understand mathematical expressions
- Diagrams: Analyze flowcharts and diagrams

Research-Informed Development:
Multimodal processing concepts informed by RAG-Anything (MIT License, HKUDS 2024).
Implementation is original Automatos code built on our Context Engineering framework

Integrates with Automatos Context Engineering framework.
"""

from __future__ import annotations

import logging
import re
import hashlib
from typing import Dict, List, Optional, Any, Tuple
from typing import TYPE_CHECKING
from dataclasses import dataclass
from enum import Enum
from datetime import datetime
import base64
from io import BytesIO

from config import config

# PDF and image processing (pdfplumber, Pillow, pytesseract) load in the methods that
# use them, not when the app imports this module (PRD-262 US-032): it is on the boot
# path, main → api.knowledge_multimodal → modules.rag → ingestion → multimodal.
if TYPE_CHECKING:
    from PIL import Image

logger = logging.getLogger(__name__)

# pdfplumber's text strategy finds a table without ruling lines: columns where words
# line up (left, right or centre) and rows from each line of words. It replaced a
# stream-mode extractor that pulled in opencv only to import (PRD-262 US-023), and
# tests/test_prd262_pdf_tables.py holds it to that extractor's grids.
TEXT_TABLE_SETTINGS = {"vertical_strategy": "text", "horizontal_strategy": "text"}
# pdfplumber scores no table; the value the old path used when it had no score.
TEXT_TABLE_CONFIDENCE = 0.8


def clean_table_rows(rows: List[List[Optional[str]]]) -> List[List[str]]:
    """A table's rows as text, without the rows and columns that hold none.

    pdfplumber gives None for a cell outside the grid and "" for an empty one. The text
    strategy also puts an empty row in every gap between two lines of text wider than
    its 3 pt snap tolerance, where stream extraction put none, so all-empty rows (and
    all-empty columns) are dropped. A cell's lines are joined with a space, so a cell
    stays one Markdown cell.
    """
    cells = [[" ".join((cell or "").split()) for cell in row] for row in rows]
    kept_rows = [row for row in cells if any(row)]
    width = max((len(row) for row in kept_rows), default=0)
    padded = [row + [""] * (width - len(row)) for row in kept_rows]
    kept_columns = [index for index in range(width) if any(row[index] for row in padded)]
    return [[row[index] for index in kept_columns] for row in padded]


class ContentModality(Enum):
    """Types of content modalities"""
    TEXT = "text"
    TABLE = "table"
    IMAGE = "image"
    FORMULA = "formula"
    DIAGRAM = "diagram"
    CHART = "chart"
    CODE = "code"
    MIXED = "mixed"


@dataclass
class ProcessedContent:
    """Processed content with modality-specific information"""
    modality: ContentModality
    original_content: Any  # Original data
    processed_text: str  # Text representation for embedding
    searchable_text: str  # Optimized for search
    metadata: Dict[str, Any]
    quality_score: float  # 0.0-1.0
    confidence_score: float  # 0.0-1.0
    embeddings_ready: bool = True


@dataclass
class TableExtraction:
    """Extracted table with multiple representations"""
    headers: List[str]
    rows: List[List[str]]
    data_types: Dict[str, str]
    markdown: str
    csv: str
    json: List[Dict[str, Any]]
    row_count: int
    column_count: int
    has_header: bool
    caption: Optional[str] = None
    page_number: Optional[int] = None
    position: Optional[Dict[str, float]] = None  # {x, y, width, height}
    confidence: float = 0.0


@dataclass
class ImageExtraction:
    """Extracted image with analysis"""
    format: str
    width: int
    height: int
    file_size_bytes: int
    description: str  # AI-generated description
    alt_text: Optional[str] = None
    caption: Optional[str] = None
    detected_text: Optional[str] = None  # OCR result
    detected_objects: List[str] = None
    image_data: bytes = None
    thumbnail_data: bytes = None
    page_number: Optional[int] = None
    position: Optional[Dict[str, float]] = None
    confidence: float = 0.0


@dataclass
class FormulaExtraction:
    """Extracted mathematical formula"""
    latex: str
    ascii_math: str
    variables: List[str]
    operators: List[str]
    formula_type: str  # 'equation', 'expression', 'inequality'
    domain: str  # 'algebra', 'calculus', 'statistics', etc.
    complexity: str  # 'basic', 'intermediate', 'advanced'
    page_number: Optional[int] = None
    confidence: float = 0.0


class TableProcessor:
    """
    Extract and process tables from PDF documents with pdfplumber's text strategy.
    """

    def extract_tables_from_pdf(self, pdf_path: str) -> List[TableExtraction]:
        """
        Extract the tables on every page of a PDF, page by page and top to bottom.

        A file pdfplumber cannot read yields no tables, with a warning: the ingest also
        passes DOCX files here, which the extractor before PRD-262 US-023 refused too.

        Args:
            pdf_path: Path to PDF file

        Returns:
            List of extracted tables
        """
        import pdfplumber
        from pdfplumber.utils.exceptions import PdfminerException

        try:
            with pdfplumber.open(pdf_path) as pdf:
                return [table for page in pdf.pages for table in self._page_tables(page)]
        except PdfminerException as e:
            logger.warning(f"Table extraction skipped, pdfplumber cannot read {pdf_path}: {e}")
            return []

    def _page_tables(self, page: Any) -> List[TableExtraction]:
        """The tables on one pdfplumber page that hold any text."""
        tables = []
        for table in page.find_tables(dict(TEXT_TABLE_SETTINGS)):
            rows = clean_table_rows(table.extract())
            if rows:
                extraction = self._build_extraction(rows, page.page_number, table.bbox)
                logger.info(f"Extracted table on page {page.page_number}: {extraction.row_count}x{extraction.column_count}")
                tables.append(extraction)
        return tables

    def _build_extraction(
        self,
        rows: List[List[str]],
        page_number: int,
        bbox: Tuple[float, float, float, float]
    ) -> TableExtraction:
        """One table's rows in our format; the first row is the header when it reads like one."""
        has_header = self._detect_header_row(rows)
        if has_header:
            headers, data_rows = rows[0], rows[1:]
        else:
            headers, data_rows = [f"Column_{i+1}" for i in range(len(rows[0]))], rows

        # pdfplumber's page coordinates: y is measured down from the top of the page.
        x0, top, x1, bottom = bbox
        return TableExtraction(
            headers=headers,
            rows=data_rows,
            data_types=self._infer_column_types(headers, data_rows),
            markdown=self._to_markdown(headers, data_rows),
            csv=self._to_csv(headers, data_rows),
            json=self._to_json(headers, data_rows),
            row_count=len(data_rows),
            column_count=len(headers),
            has_header=has_header,
            page_number=page_number,
            position={'x': x0, 'y': top, 'width': x1 - x0, 'height': bottom - top},
            confidence=TEXT_TABLE_CONFIDENCE
        )

    def _detect_header_row(self, rows: List[List[str]]) -> bool:
        """Detect if first row is likely a header: it has more non-numeric cells than the second."""
        if len(rows) < 2:
            return False

        first_non_numeric = sum(not str(v).replace('.', '').isdigit() for v in rows[0])
        second_non_numeric = sum(not str(v).replace('.', '').isdigit() for v in rows[1])

        return first_non_numeric > second_non_numeric
    
    def _infer_column_types(
        self, 
        headers: List[str], 
        rows: List[List[str]]
    ) -> Dict[str, str]:
        """Infer data type for each column"""
        types = {}
        
        for i, header in enumerate(headers):
            column_values = [row[i] for row in rows if i < len(row)]
            types[header] = self._infer_type_from_values(column_values)
        
        return types
    
    def _infer_type_from_values(self, values: List[str]) -> str:
        """Infer type from column values"""
        if not values:
            return 'text'
        
        # Check if all values are numeric
        numeric_count = sum(1 for v in values if str(v).replace('.','').replace('-','').isdigit())
        
        if numeric_count / len(values) > 0.8:
            # Check if float or int
            float_count = sum(1 for v in values if '.' in str(v))
            return 'float' if float_count > 0 else 'integer'
        
        # Check for dates
        date_count = sum(1 for v in values if self._is_date(str(v)))
        if date_count / len(values) > 0.8:
            return 'date'
        
        return 'text'
    
    def _is_date(self, value: str) -> bool:
        """Simple date detection"""
        date_patterns = [
            r'\d{1,2}/\d{1,2}/\d{2,4}',
            r'\d{4}-\d{2}-\d{2}',
            r'\d{1,2}-\d{1,2}-\d{2,4}'
        ]
        return any(re.match(pattern, value) for pattern in date_patterns)
    
    def _to_markdown(self, headers: List[str], rows: List[List[str]]) -> str:
        """Convert table to Markdown format"""
        md = '| ' + ' | '.join(headers) + ' |\n'
        md += '| ' + ' | '.join(['---'] * len(headers)) + ' |\n'
        
        for row in rows:
            md += '| ' + ' | '.join(str(v) for v in row) + ' |\n'
        
        return md
    
    def _to_csv(self, headers: List[str], rows: List[List[str]]) -> str:
        """Convert table to CSV format"""
        lines = [','.join(f'"{h}"' for h in headers)]
        for row in rows:
            lines.append(','.join(f'"{str(v)}"' for v in row))
        return '\n'.join(lines)
    
    def _to_json(self, headers: List[str], rows: List[List[str]]) -> List[Dict[str, Any]]:
        """Convert table to JSON array of objects"""
        return [
            {headers[i]: row[i] for i in range(min(len(headers), len(row)))}
            for row in rows
        ]


class ImageProcessor:
    """
    Extract and process images from documents.
    Generates AI descriptions and performs OCR text extraction.
    """
    
    def __init__(self, openai_client=None):
        """
        Initialize image processor.
        
        Args:
            openai_client: OpenAI client for image description (GPT-4V)
        """
        self.openai_client = openai_client
        self.thumbnail_size = (200, 200)
    
    def extract_images_from_pdf(
        self, 
        pdf_path: str, 
        pages: Optional[List[int]] = None
    ) -> List[ImageExtraction]:
        """
        Extract images from PDF.
        
        Args:
            pdf_path: Path to PDF file
            pages: Specific pages to extract from (None = all pages)
        
        Returns:
            List of extracted images
        """
        import pdfplumber

        extracted_images = []
        
        with pdfplumber.open(pdf_path) as pdf:
            pages_to_process = pages or range(len(pdf.pages))
            
            for page_num in pages_to_process:
                if page_num >= len(pdf.pages):
                    continue
                extracted_images.extend(self._page_images(pdf.pages[page_num], page_num))
        
        return extracted_images

    def _page_images(self, page: Any, page_num: int) -> List[ImageExtraction]:
        """The images on one pdfplumber page. One that fails to extract is logged and skipped."""
        from core.utils.optional_deps import OptionalCapabilityUnavailable

        extracted = []
        for i, img_info in enumerate(getattr(page, 'images', [])):
            try:
                extracted.append(self._process_pdf_image(page, img_info, page_num, i))
                logger.info(f"Extracted image from page {page_num+1}, index {i}")
            except OptionalCapabilityUnavailable:
                raise
            except Exception:
                logger.exception(f"Failed to extract image {i} from page {page_num+1}")
        return extracted
    
    def _process_pdf_image(
        self, 
        page: Any, 
        img_info: Dict, 
        page_num: int, 
        index: int
    ) -> ImageExtraction:
        """Process a single PDF image"""
        from core.utils.optional_deps import OptionalCapabilityUnavailable

        try:
            from PIL import Image
        except ImportError as exc:
            raise OptionalCapabilityUnavailable("PDF image extraction", package="pillow") from exc

        # Get image object from page
        # Note: This is simplified - actual implementation depends on PDF structure
        x0, y0, x1, y1 = img_info['x0'], img_info['top'], img_info['x1'], img_info['bottom']
        
        # Crop image from page (simplified)
        img = page.within_bbox((x0, y0, x1, y1)).to_image()
        pil_image = img.original
        
        # Get image properties
        width, height = pil_image.size
        format_name = pil_image.format or 'PNG'
        
        # Convert to bytes
        img_buffer = BytesIO()
        pil_image.save(img_buffer, format=format_name)
        image_data = img_buffer.getvalue()
        file_size = len(image_data)
        
        # Create thumbnail
        thumbnail = pil_image.copy()
        thumbnail.thumbnail(self.thumbnail_size, Image.Resampling.LANCZOS)
        thumb_buffer = BytesIO()
        thumbnail.save(thumb_buffer, format='PNG')
        thumbnail_data = thumb_buffer.getvalue()
        
        # OCR text extraction
        detected_text = self._extract_text_with_ocr(pil_image)
        
        # Generate description (if OpenAI client available)
        description = self._generate_image_description(pil_image)
        
        # Position
        position = {
            'x': x0,
            'y': y0,
            'width': x1 - x0,
            'height': y1 - y0
        }
        
        return ImageExtraction(
            format=format_name,
            width=width,
            height=height,
            file_size_bytes=file_size,
            description=description,
            detected_text=detected_text,
            image_data=image_data,
            thumbnail_data=thumbnail_data,
            page_number=page_num + 1,
            position=position,
            confidence=0.9 if description else 0.7
        )
    
    def _extract_text_with_ocr(self, image: Image.Image) -> Optional[str]:
        """Extract text from image using OCR"""
        from core.utils.optional_deps import OptionalCapabilityUnavailable

        try:
            import pytesseract
        except ImportError as exc:
            raise OptionalCapabilityUnavailable("Image OCR", package="pytesseract") from exc

        try:
            text = pytesseract.image_to_string(image)
            return text.strip() if text.strip() else None
        except Exception as e:
            logger.warning(f"OCR extraction failed: {e}")
            return None
    
    def _generate_image_description(self, image: Image.Image) -> str:
        """
        Generate AI description of image using GPT-4V.
        Falls back to basic description if OpenAI not available.
        """
        if not self.openai_client:
            return f"Image {image.size[0]}x{image.size[1]} pixels"

        from core.llm.model_policy_install import DisallowedModelError, check_install_provider

        allowed, reason = check_install_provider("openai")
        if not allowed:
            raise DisallowedModelError(reason)

        try:
            # Convert image to base64
            buffer = BytesIO()
            image.save(buffer, format='PNG')
            img_base64 = base64.b64encode(buffer.getvalue()).decode()
            
            from core.observability.genai import traced_direct_llm_call

            # Call vision-capable model
            with traced_direct_llm_call(
                "openai", config.LLM_MODEL, request_type="image_description",
            ) as outcome:
                response = self.openai_client.chat.completions.create(
                    model=config.LLM_MODEL,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": "Describe this image in 2-3 sentences. Focus on what's important for understanding the document context."
                                },
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/png;base64,{img_base64}"
                                    }
                                }
                            ]
                        }
                    ],
                    max_tokens=200
                )
                outcome["response"] = response
            
            return response.choices[0].message.content
            
        except Exception as e:
            logger.warning(f"Image description generation failed: {e}")
            return f"Image {image.size[0]}x{image.size[1]} pixels"


class FormulaProcessor:
    """
    Extract and process mathematical formulas.
    Parses LaTeX and extracts mathematical structure.
    """
    
    def __init__(self):
        self.formula_patterns = {
            'inline': r'\$[^\$]+\$',
            'display': r'\$\$[^\$]+\$\$',
            'equation': r'\\begin\{equation\}.*?\\end\{equation\}',
        }
    
    def extract_formulas_from_text(self, text: str) -> List[FormulaExtraction]:
        """
        Extract LaTeX formulas from text.
        
        Args:
            text: Text containing LaTeX formulas
        
        Returns:
            List of extracted formulas
        """
        # Clean text first - fix double characters from PDF extraction
        import re
        cleaned_text = re.sub(r'(.)\1+', r'\1', text)  # Remove duplicate characters
        
        formulas = []
        
        for formula_type, pattern in self.formula_patterns.items():
            matches = re.finditer(pattern, cleaned_text, re.DOTALL)
            for match in matches:
                latex = match.group(0)
                formula = self._process_formula(latex, formula_type)
                formulas.append(formula)
        
        return formulas
    
    def _process_formula(self, latex: str, formula_type: str) -> FormulaExtraction:
        """Process a single formula"""
        
        # Clean LaTeX
        cleaned = latex.strip('$').strip()
        
        # Extract variables
        variables = self._extract_variables(cleaned)
        
        # Extract operators
        operators = self._extract_operators(cleaned)
        
        # Convert to ASCII math (simplified)
        ascii_math = self._latex_to_ascii(cleaned)
        
        # Determine domain
        domain = self._determine_domain(cleaned)
        
        # Determine complexity
        complexity = self._assess_complexity(cleaned)
        
        return FormulaExtraction(
            latex=cleaned,
            ascii_math=ascii_math,
            variables=variables,
            operators=operators,
            formula_type=formula_type,
            domain=domain,
            complexity=complexity,
            confidence=0.85
        )
    
    def _extract_variables(self, latex: str) -> List[str]:
        """Extract variables from LaTeX"""
        # Simple pattern for single-letter variables
        variables = re.findall(r'\b[a-zA-Z]\b', latex)
        return list(set(variables))
    
    def _extract_operators(self, latex: str) -> List[str]:
        """Extract mathematical operators"""
        operators = []
        operator_map = {
            '+': 'plus',
            '-': 'minus',
            '*': 'multiply',
            '/': 'divide',
            '=': 'equals',
            '\\frac': 'fraction',
            '\\int': 'integral',
            '\\sum': 'summation',
            '\\prod': 'product',
            '^': 'exponent',
            '_': 'subscript'
        }
        
        for symbol, name in operator_map.items():
            if symbol in latex:
                operators.append(name)
        
        return operators
    
    def _latex_to_ascii(self, latex: str) -> str:
        """Convert LaTeX to ASCII representation (simplified)"""
        # This is a very basic conversion
        ascii_str = latex.replace('\\frac', '/')
        ascii_str = ascii_str.replace('^', '**')
        ascii_str = ascii_str.replace('\\times', '*')
        ascii_str = ascii_str.replace('\\cdot', '*')
        return ascii_str
    
    def _determine_domain(self, latex: str) -> str:
        """Determine mathematical domain"""
        if any(op in latex for op in ['\\int', '\\diff', '\\partial']):
            return 'calculus'
        elif any(op in latex for op in ['\\sum', '\\prod']):
            return 'algebra'
        elif any(op in latex for op in ['\\mu', '\\sigma', 'P(']):
            return 'statistics'
        else:
            return 'general'
    
    def _assess_complexity(self, latex: str) -> str:
        """Assess formula complexity"""
        # Count nesting levels
        nesting = max(latex.count('{'), latex.count('['))
        
        if nesting <= 2:
            return 'basic'
        elif nesting <= 5:
            return 'intermediate'
        else:
            return 'advanced'


class MultimodalDocumentProcessor:
    """
    Unified processor that orchestrates all modality processors.
    Main interface for multimodal document processing.
    """
    
    def __init__(self, openai_client=None):
        """
        Initialize multimodal processor.
        
        Args:
            openai_client: OpenAI client for AI-powered features
        """
        self.table_processor = TableProcessor()
        self.image_processor = ImageProcessor(openai_client)
        self.formula_processor = FormulaProcessor()
    
    def process_pdf_multimodal(
        self, 
        pdf_path: str, 
        extract_tables: bool = True,
        extract_images: bool = True,
        extract_formulas: bool = True
    ) -> Dict[str, List[Any]]:
        """
        Extract all multimodal content from PDF.
        
        Args:
            pdf_path: Path to PDF file
            extract_tables: Whether to extract tables
            extract_images: Whether to extract images
            extract_formulas: Whether to extract formulas
        
        Returns:
            Dictionary with extracted content by modality
        """
        import pdfplumber

        results = {
            'tables': [],
            'images': [],
            'formulas': [],
            'text': ''
        }
        
        # Extract text (for formula detection)
        with pdfplumber.open(pdf_path) as pdf:
            full_text = '\n'.join([page.extract_text() or '' for page in pdf.pages])
            results['text'] = full_text
        
        # Extract tables
        if extract_tables:
            try:
                tables = self.table_processor.extract_tables_from_pdf(pdf_path)
                results['tables'] = tables
                logger.info(f"Extracted {len(tables)} tables from PDF")
            except Exception as e:
                logger.error(f"Table extraction failed: {e}")
        
        # Extract images
        if extract_images:
            try:
                images = self.image_processor.extract_images_from_pdf(pdf_path)
                results['images'] = images
                logger.info(f"Extracted {len(images)} images from PDF")
            except Exception as e:
                logger.error(f"Image extraction failed: {e}")
        
        # Extract formulas
        if extract_formulas:
            try:
                formulas = self.formula_processor.extract_formulas_from_text(full_text)
                results['formulas'] = formulas
                logger.info(f"Extracted {len(formulas)} formulas from PDF")
            except Exception as e:
                logger.error(f"Formula extraction failed: {e}")
        
        return results
    
    def detect_modality(self, content: Any, context: Dict[str, Any] = None) -> ContentModality:
        """
        Detect content modality from content and context.
        
        Args:
            content: Content to analyze
            context: Additional context (file_type, metadata, etc.)
        
        Returns:
            Detected modality
        """
        if context and 'modality' in context:
            return ContentModality(context['modality'])
        
        # Simple heuristics
        if isinstance(content, dict):
            if 'headers' in content and 'rows' in content:
                return ContentModality.TABLE
            elif 'image_data' in content or 'format' in content:
                return ContentModality.IMAGE
            elif 'latex' in content:
                return ContentModality.FORMULA
        
        if isinstance(content, str):
            if '$' in content or '\\begin{equation}' in content:
                return ContentModality.FORMULA
            elif '|' in content and '---' in content:
                return ContentModality.TABLE
        
        return ContentModality.TEXT


# Convenience function for easy importing
def create_multimodal_processor(openai_key=None):
    """
    Factory function to create multimodal processor

    Args:
        openai_key: Optional OpenAI API key for image description features

    Returns:
        Multimodal processor instance
    """
    openai_client = None
    if openai_key:
        from core.llm.model_policy_install import DisallowedModelError, check_install_provider

        allowed, reason = check_install_provider("openai")
        if not allowed:
            raise DisallowedModelError(reason)
        from openai import OpenAI
        openai_client = OpenAI(api_key=openai_key)
    return MultimodalDocumentProcessor(openai_client=openai_client)
