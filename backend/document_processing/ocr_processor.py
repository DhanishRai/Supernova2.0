"""OCR fallback processor for scanned or image-heavy PDF pages."""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf
import pytesseract
from PIL import Image

from backend.document_processing.pdf_extractor import ExtractedPage

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OCRResult:
    """Result of running selective OCR across extracted PDF pages."""

    pages: list[ExtractedPage]
    ocr_pages: list[int] = field(default_factory=list)
    tesseract_available: bool = True


class OCRProcessor:
    """Runs Tesseract OCR selectively on PDF pages with insufficient text."""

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

    def process_pages(
        self,
        file_path: Path,
        pages: list[ExtractedPage],
    ) -> OCRResult:
        """Run OCR only on pages below min_text_length and track OCR usage."""
        if not self.enabled or not pages:
            return OCRResult(pages=list(pages), ocr_pages=[], tesseract_available=True)

        sparse_indices = {
            page.page_number
            for page in pages
            if len(page.text.strip()) < self.min_text_length
        }
        if not sparse_indices:
            return OCRResult(pages=list(pages), ocr_pages=[], tesseract_available=True)

        updated_pages: list[ExtractedPage] = []
        ocr_pages: list[int] = []
        tesseract_available = True

        try:
            with pymupdf.open(file_path) as document:
                for page in pages:
                    if page.page_number not in sparse_indices or not tesseract_available:
                        updated_pages.append(page)
                        continue

                    try:
                        pdf_page = document.load_page(page.page_number - 1)
                        pixmap = pdf_page.get_pixmap(dpi=self.dpi)
                        image = Image.open(io.BytesIO(pixmap.tobytes("png")))
                        ocr_text = pytesseract.image_to_string(image) or ""
                    except pytesseract.TesseractNotFoundError:
                        logger.warning(
                            "Tesseract binary not found; skipping OCR for remaining pages."
                        )
                        tesseract_available = False
                        updated_pages.append(page)
                        continue
                    except Exception as exc:
                        logger.warning(
                            "OCR failed on page %d of '%s': %s",
                            page.page_number,
                            file_path.name,
                            exc,
                        )
                        updated_pages.append(page)
                        continue

                    ocr_stripped = ocr_text.strip()
                    use_ocr_text = len(ocr_stripped) > len(page.text.strip())
                    final_text = ocr_text if use_ocr_text else page.text
                    ocr_pages.append(page.page_number)
                    updated_pages.append(
                        ExtractedPage(
                            page_number=page.page_number,
                            text=final_text,
                            is_empty=not final_text.strip(),
                            used_ocr=True,
                        )
                    )
        except Exception as exc:
            logger.warning(
                "Unable to open '%s' for OCR fallback: %s",
                file_path.name,
                exc,
            )
            return OCRResult(pages=list(pages), ocr_pages=[], tesseract_available=tesseract_available)

        return OCRResult(
            pages=updated_pages,
            ocr_pages=ocr_pages,
            tesseract_available=tesseract_available,
        )

    def process_sparse_pages(
        self,
        file_path: Path,
        pages: list[ExtractedPage],
    ) -> list[ExtractedPage]:
        """Backward-compatible wrapper returning updated ExtractedPage list."""
        return self.process_pages(file_path, pages).pages
