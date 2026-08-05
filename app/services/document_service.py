"""
Document Service - Handles file ingestion, text extraction, and chunking.
Supports: PDF (with OCR fallback), Word, Excel, Markdown, HTML/web pages.
"""
import os
import re
import uuid
import json
import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple

from app.config import settings
from app.services.ocr_service import OCRService

logger = logging.getLogger(__name__)


class TextChunk:
    """Represents a chunk of text with metadata for citations."""
    def __init__(self, text: str, page: Optional[int], chunk_index: int,
                 section: Optional[str] = None, char_start: int = 0,
                 char_end: int = 0):
        self.text = text
        self.page = page
        self.chunk_index = chunk_index
        self.section = section
        self.char_start = char_start
        self.char_end = char_end

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "page": self.page,
            "chunk_index": self.chunk_index,
            "section": self.section,
            "char_start": self.char_start,
            "char_end": self.char_end,
        }


class DocumentService:
    """Main document processing service."""

    # Supported file types
    SUPPORTED_TYPES = {
        ".pdf": "pdf",
        ".docx": "word",
        ".doc": "word",
        ".xlsx": "excel",
        ".xls": "excel",
        ".csv": "csv",
        ".md": "markdown",
        ".markdown": "markdown",
        ".txt": "text",
        ".html": "html",
        ".htm": "html",
    }

    def __init__(self):
        self.ocr = OCRService(
            enabled=settings.OCR_ENABLED,
            language=settings.OCR_LANGUAGE,
            tesseract_cmd=settings.TESSERACT_CMD,
        )

    # === Public API ===

    def process_document(self, file_path: str, filename: str) -> Dict:
        """
        Process an uploaded document end-to-end.
        Returns dict with: id, filename, file_type, chunks, page_count, status
        """
        doc_id = str(uuid.uuid4())[:12]
        ext = Path(filename).suffix.lower()
        file_type = self.SUPPORTED_TYPES.get(ext, "unknown")

        if file_type == "unknown":
            return {
                "id": doc_id,
                "filename": filename,
                "file_type": ext,
                "status": "failed",
                "error": f"Unsupported file type: {ext}",
                "chunks": [],
                "page_count": 0,
            }

        file_size = os.path.getsize(file_path)

        try:
            # Extract text with page-level granularity
            pages = self._extract_text(file_path, file_type, filename)

            # Chunk the extracted text
            chunks = self._chunk_pages(pages, filename)

            page_count = len(pages) if pages else 0

            result = {
                "id": doc_id,
                "filename": filename,
                "file_type": ext,
                "file_size": file_size,
                "page_count": page_count,
                "chunk_count": len(chunks),
                "status": "ready",
                "chunks": [c.to_dict() for c in chunks],
            }

            logger.info(f"Processed '{filename}': {page_count} pages, {len(chunks)} chunks")
            return result

        except Exception as e:
            logger.error(f"Failed to process '{filename}': {e}", exc_info=True)
            return {
                "id": doc_id,
                "filename": filename,
                "file_type": ext,
                "file_size": file_size,
                "status": "failed",
                "error": str(e),
                "chunks": [],
                "page_count": 0,
            }

    # === Text Extraction ===

    def _extract_text(self, file_path: str, file_type: str,
                      filename: str) -> List[Tuple[str, Optional[int]]]:
        """
        Extract text from a file, returning list of (text, page_number) tuples.
        For multi-page formats, each element is a page.
        For single-page formats, returns a single element with page=None.
        """
        if file_type == "pdf":
            return self._extract_pdf(file_path)
        elif file_type == "word":
            return self._extract_word(file_path)
        elif file_type == "excel":
            return self._extract_excel(file_path)
        elif file_type == "csv":
            return self._extract_csv(file_path)
        elif file_type == "markdown":
            return self._extract_markdown(file_path)
        elif file_type == "text":
            return self._extract_text_file(file_path)
        elif file_type == "html":
            return self._extract_html_file(file_path)
        else:
            raise ValueError(f"Unknown file type: {file_type}")

    def _extract_pdf(self, file_path: str) -> List[Tuple[str, Optional[int]]]:
        """Extract text from PDF using PyMuPDF, with OCR fallback for scanned pages.

        Uses get_text("text") by default; falls back to block-level extraction
        when little text is recovered, to better preserve reading order and
        recover text that the simple text extractor misses.
        """
        import fitz  # PyMuPDF

        pages = []
        doc = fitz.open(file_path)

        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text").strip()

            # Recover more text via block extraction if the simple pass is thin
            if len(text) < 30:
                try:
                    blocks = page.get_text("blocks")
                    block_texts = []
                    for b in blocks:
                        # b = (x0, y0, x1, y1, text, block_no, block_type)
                        if len(b) >= 5 and b[4]:
                            block_texts.append(b[4].strip())
                    recovered = "\n".join(t for t in block_texts if t)
                    if len(recovered) > len(text):
                        text = recovered
                except Exception as e:
                    logger.warning(f"Block extraction failed on page {page_num + 1}: {e}")

            # If page still has very little text, try OCR (scanned page detection)
            if len(text) < 50 and self.ocr.is_available():
                try:
                    # Render page to image at 300 DPI for better OCR
                    pix = page.get_pixmap(matrix=fitz.Matrix(3, 3))
                    ocr_text = self.ocr.extract_text_from_pdf_page(pix)
                    if ocr_text:
                        text = ocr_text
                        logger.info(f"OCR extracted text from page {page_num + 1}")
                except Exception as e:
                    logger.warning(f"OCR failed on page {page_num + 1}: {e}")

            if text:
                pages.append((text, page_num + 1))

        doc.close()
        return pages

    def _extract_word(self, file_path: str) -> List[Tuple[str, Optional[int]]]:
        """Extract text from Word documents."""
        from docx import Document

        doc = Document(file_path)
        full_text = []
        for para in doc.paragraphs:
            if para.text.strip():
                full_text.append(para.text)

        # Also extract tables
        for table in doc.tables:
            for row in table.rows:
                row_text = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if row_text:
                    full_text.append(" | ".join(row_text))

        text = "\n".join(full_text)
        return [(text, None)] if text else []

    def _extract_excel(self, file_path: str) -> List[Tuple[str, Optional[int]]]:
        """Extract text from Excel files."""
        from openpyxl import load_workbook

        wb = load_workbook(file_path, data_only=True)
        pages = []

        for sheet_idx, sheet_name in enumerate(wb.sheetnames):
            ws = wb[sheet_name]
            rows_text = []
            for row in ws.iter_rows(values_only=True):
                row_cells = [str(c) for c in row if c is not None and str(c).strip()]
                if row_cells:
                    rows_text.append(" | ".join(row_cells))

            if rows_text:
                text = f"[Sheet: {sheet_name}]\n" + "\n".join(rows_text)
                pages.append((text, sheet_idx + 1))

        wb.close()
        return pages

    def _extract_csv(self, file_path: str) -> List[Tuple[str, Optional[int]]]:
        """Extract text from CSV files."""
        import csv

        rows_text = []
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f)
            for row in reader:
                cells = [c.strip() for c in row if c.strip()]
                if cells:
                    rows_text.append(" | ".join(cells))

        text = "\n".join(rows_text)
        return [(text, None)] if text else []

    def _extract_markdown(self, file_path: str) -> List[Tuple[str, Optional[int]]]:
        """Extract text from Markdown files (strip formatting)."""
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()

        # Light markdown cleanup - keep headings as section markers
        text = re.sub(r"```[^\n]*\n?", "", text)  # Remove code blocks
        text = re.sub(r"`([^`]+)`", r"\1", text)  # Inline code
        text = re.sub(r"!\[.*?\]\(.*?\)", "", text)  # Images
        text = re.sub(r"\[(.*?)\]\(.*?\)", r"\1", text)  # Links - keep text

        return [(text.strip(), None)] if text.strip() else []

    def _extract_text_file(self, file_path: str) -> List[Tuple[str, Optional[int]]]:
        """Extract text from plain text files."""
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
        return [(text.strip(), None)] if text.strip() else []

    def _extract_html_file(self, file_path: str) -> List[Tuple[str, Optional[int]]]:
        """Extract text from HTML files."""
        from bs4 import BeautifulSoup

        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            html = f.read()

        soup = BeautifulSoup(html, "html.parser")
        # Remove script and style elements
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()

        text = soup.get_text(separator="\n", strip=True)
        return [(text, None)] if text else []

    # === Web URL Extraction ===

    def extract_from_url(self, url: str) -> Dict:
        """Fetch and extract text from a web URL."""
        import requests
        from bs4 import BeautifulSoup

        try:
            headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
            resp = requests.get(url, headers=headers, timeout=30)
            resp.raise_for_status()

            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "header"]):
                tag.decompose()

            # Try to get title
            title = soup.find("title")
            filename = title.text.strip() if title else url.split("/")[-1] or "webpage"

            text = soup.get_text(separator="\n", strip=True)

            if not text:
                return {"status": "failed", "error": "No text content found at URL"}

            doc_id = str(uuid.uuid4())[:12]
            pages = [(text, None)]
            chunks = self._chunk_pages(pages, filename)

            return {
                "id": doc_id,
                "filename": filename,
                "file_type": ".html",
                "file_size": len(resp.content),
                "page_count": 1,
                "chunk_count": len(chunks),
                "status": "ready",
                "chunks": [c.to_dict() for c in chunks],
            }

        except Exception as e:
            logger.error(f"Failed to extract from URL {url}: {e}")
            return {
                "id": str(uuid.uuid4())[:12],
                "filename": url,
                "file_type": ".html",
                "status": "failed",
                "error": str(e),
                "chunks": [],
                "page_count": 0,
            }

    # === Chunking ===

    def _chunk_pages(self, pages: List[Tuple[str, Optional[int]]],
                     filename: str) -> List[TextChunk]:
        """
        Split page texts into overlapping chunks.
        Each chunk retains its page number for citation.
        """
        chunks = []
        chunk_size = settings.CHUNK_SIZE
        overlap = settings.CHUNK_OVERLAP
        global_chunk_idx = 0

        for page_text, page_num in pages:
            # Split into paragraphs first for better semantic boundaries
            paragraphs = re.split(r"\n\s*\n", page_text)

            current_chunk = ""
            current_section = self._detect_section(paragraphs[0]) if paragraphs else None
            char_offset = 0

            for para in paragraphs:
                para = para.strip()
                if not para:
                    continue

                # Detect section headers
                section = self._detect_section(para)
                if section:
                    current_section = section

                # If paragraph is short, add to current chunk
                if len(current_chunk) + len(para) + 2 <= chunk_size:
                    current_chunk = (current_chunk + "\n\n" + para).strip()
                else:
                    # Save current chunk if it has content
                    if current_chunk:
                        chunks.append(TextChunk(
                            text=current_chunk,
                            page=page_num,
                            chunk_index=global_chunk_idx,
                            section=current_section,
                            char_start=char_offset,
                            char_end=char_offset + len(current_chunk),
                        ))
                        global_chunk_idx += 1
                        char_offset += len(current_chunk) + 2

                    # Start new chunk with overlap
                    if overlap > 0 and current_chunk:
                        overlap_text = current_chunk[-overlap:]
                        current_chunk = (overlap_text + "\n\n" + para).strip()
                    else:
                        current_chunk = para

                    # If a single paragraph exceeds chunk size, hard-split it
                    while len(current_chunk) > chunk_size:
                        hard_chunk = current_chunk[:chunk_size]
                        chunks.append(TextChunk(
                            text=hard_chunk,
                            page=page_num,
                            chunk_index=global_chunk_idx,
                            section=current_section,
                            char_start=char_offset,
                            char_end=char_offset + chunk_size,
                        ))
                        global_chunk_idx += 1
                        char_offset += chunk_size
                        current_chunk = current_chunk[chunk_size - overlap:]

            # Don't forget the last chunk
            if current_chunk:
                chunks.append(TextChunk(
                    text=current_chunk,
                    page=page_num,
                    chunk_index=global_chunk_idx,
                    section=current_section,
                    char_start=char_offset,
                    char_end=char_offset + len(current_chunk),
                ))
                global_chunk_idx += 1

        return chunks

    def _detect_section(self, text: str) -> Optional[str]:
        """Detect section headers from text."""
        text = text.strip()
        if not text:
            return None

        # Match patterns like "1. Introduction", "Section 8", "CHAPTER 3", "Article II"
        patterns = [
            r"^(?:Section|SECTION)\s+(\d+[.\d]*)",
            r"^(?:Article|ARTICLE)\s+([IVXLC\d]+)",
            r"^(?:Chapter|CHAPTER)\s+(\d+)",
            r"^(\d+\.\d+)\s+[A-Z]",  # "8.2 Termination"
            r"^(\d+\.)\s+[A-Z]",     # "1. Introduction"
            r"^([A-Z][A-Z\s]{5,})$",  # ALL CAPS heading
        ]

        for pattern in patterns:
            match = re.match(pattern, text)
            if match:
                return match.group(1) if match.groups() else text[:50]

        return None

    # === File Management ===

    def save_upload(self, file_content: bytes, filename: str) -> str:
        """Save uploaded file to disk and return the path."""
        safe_name = re.sub(r"[^\w\.-]", "_", filename)
        file_path = settings.UPLOAD_DIR / f"{uuid.uuid4().hex[:8]}_{safe_name}"
        with open(file_path, "wb") as f:
            f.write(file_content)
        return str(file_path)
