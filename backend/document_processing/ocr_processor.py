"""OCR fallback processor for scanned or image-heavy PDF pages."""

from __future__ import annotations

import io
import logging
from pathlib import Path

import pymupdf
import pytesseract
from PIL import Image

from backend.document_processing.pdf_extractor import ExtractedPage

logger = logging.getLogger(__name__)


class OCRProcessor:
    """Runs Tesseract OCR on PDF pages with little or no embedded text."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        tesseract_cmd: str | None = None,
        min_text_length: int = 40,
        dpi: int = 200,
    ) -> None:
        self.enabled = enabled
        self.min_text_length = min_text_length
        self.dpi = dpi
        if tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    def process_sparse_pages(
        self,
        file_path: Path,
        pages: list[ExtractedPage],
    ) -> list[ExtractedPage]:
        """Run OCR on pages whose extracted text falls below min_text_length."""
        if not self.enabled:
            return pages

        sparse_indices = {
            page.page_number
            for page in pages
            if len(page.text.strip()) < self.min_text_length
        }
        if not sparse_indices:
            return pages

        updated_pages: list[ExtractedPage] = []
        with pymupdf.open(file_path) as document:
            for page in pages:
                if page.page_number not in sparse_indices:
                    updated_pages.append(page)
                    continue

                pdf_page = document.load_page(page.page_number - 1)
                pixmap = pdf_page.get_pixmap(dpi=self.dpi)
                image = Image.open(io.BytesIO(pixmap.tobytes("png")))
                ocr_text = pytesseract.image_to_string(image) or ""
                logger.debug(
                    "OCR extracted %d characters from page %d",
                    len(ocr_text.strip()),
                    page.page_number,
                )
                combined = ocr_text if len(ocr_text.strip()) > len(page.text.strip()) else page.text
                updated_pages.append(
                    ExtractedPage(page_number=page.page_number, text=combined)
                )

        return updated_pages
