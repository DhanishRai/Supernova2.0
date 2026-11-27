"""PDF text and metadata extraction using PyMuPDF."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf


class PDFExtractionError(RuntimeError):
    """Base exception for PDF extraction failures."""


class CorruptedPDFError(PDFExtractionError):
    """Raised when a PDF file is corrupted or unreadable."""


class PasswordProtectedPDFError(PDFExtractionError):
    """Raised when a PDF file requires a password to open."""


@dataclass(frozen=True)
class ExtractedPage:
    """Text content and extraction metadata for a single PDF page."""

    page_number: int
    text: str
    is_empty: bool = False
    used_ocr: bool = False


@dataclass(frozen=True)
class PDFExtractionResult:
    """Complete page-level extraction output for a PDF document."""

    document_id: str | None
    page_count: int
    metadata: dict[str, Any]
    pages: list[ExtractedPage]
    empty_pages: list[int] = field(default_factory=list)


class PDFExtractor:
    """Extracts page-level text and embedded metadata from PDF files."""

    def extract(
        self,
        file_path: Path,
        document_id: str | None = None,
    ) -> PDFExtractionResult:
        """Open a PDF file safely and extract text page by page (1-based)."""
        if not file_path.exists():
            raise FileNotFoundError(f"PDF file not found: {file_path}")

        pages: list[ExtractedPage] = []
        empty_pages: list[int] = []

        try:
            with pymupdf.open(file_path) as document:
                if document.needs_pass:
                    raise PasswordProtectedPDFError(
                        f"PDF '{file_path.name}' is password-protected."
                    )

                metadata = dict(document.metadata or {})
                page_count = document.page_count
                for index in range(page_count):
                    page_number = index + 1
                    page = document.load_page(index)
                    text = page.get_text("text") or ""
                    is_empty = not text.strip()
                    if is_empty:
                        empty_pages.append(page_number)
                    pages.append(
                        ExtractedPage(
                            page_number=page_number,
                            text=text,
                            is_empty=is_empty,
                            used_ocr=False,
                        )
                    )
        except PasswordProtectedPDFError:
            raise
        except Exception as exc:
            raise CorruptedPDFError(
                f"Failed to extract PDF '{file_path.name}': {exc}"
            ) from exc

        return PDFExtractionResult(
            document_id=document_id,
            page_count=page_count,
            metadata=metadata,
            pages=pages,
            empty_pages=empty_pages,
        )
