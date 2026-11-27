"""PDF text and metadata extraction using PyMuPDF."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf


@dataclass(frozen=True)
class ExtractedPage:
    """Text content extracted from a single PDF page."""

    page_number: int
    text: str


@dataclass(frozen=True)
class PDFExtractionResult:
    """Complete extraction output for a PDF document."""

    page_count: int
    metadata: dict[str, Any]
    pages: list[ExtractedPage]


class PDFExtractor:
    """Extracts page-level text and embedded metadata from PDF files."""

    def extract(self, file_path: Path) -> PDFExtractionResult:
        """Open a PDF file and extract text from every page."""
        if not file_path.exists():
            raise FileNotFoundError(f"PDF file not found: {file_path}")

        pages: list[ExtractedPage] = []
        with pymupdf.open(file_path) as document:
            metadata = dict(document.metadata or {})
            page_count = document.page_count
            for index in range(page_count):
                page = document.load_page(index)
                text = page.get_text("text") or ""
                pages.append(ExtractedPage(page_number=index + 1, text=text))

        return PDFExtractionResult(
            page_count=page_count,
            metadata=metadata,
            pages=pages,
        )
