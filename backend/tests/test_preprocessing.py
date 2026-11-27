"""Unit tests for Stage 3: PDF extraction, OCR, cleaning, sectioning, and metadata."""

from __future__ import annotations

import io
from pathlib import Path

import pymupdf
import pytesseract
import pytest
from PIL import Image, ImageDraw

from backend.config import Settings
from backend.document_processing.metadata_extractor import MetadataExtractor
from backend.document_processing.ocr_processor import OCRProcessor
from backend.document_processing.pdf_extractor import (
    CorruptedPDFError,
    ExtractedPage,
    PDFExtractor,
    PasswordProtectedPDFError,
)
from backend.document_processing.section_detector import SectionDetector
from backend.document_processing.text_cleaner import TextCleaner
from backend.services.processing_service import ProcessingService


def _create_text_pdf(
    path: Path,
    pages_text: list[str],
    metadata: dict[str, str] | None = None,
) -> Path:
    """Create a multi-page text PDF fixture on disk."""
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    if metadata:
        doc.set_metadata(metadata)
    doc.save(path)
    doc.close()
    return path


def _create_scanned_page_image_bytes(label: str = "Scanned Content") -> bytes:
    """Create a PNG image fixture to embed in a scanned PDF page."""
    img = Image.new("RGB", (400, 120), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((20, 40), label, fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _create_mixed_pdf(path: Path) -> Path:
    """Create a PDF with page 1 text, page 2 scanned image, page 3 empty."""
    doc = pymupdf.open()

    p1 = doc.new_page()
    p1.insert_text(
        (72, 72),
        "Introduction\nThis page has plenty of embedded text for direct extraction without OCR.",
    )

    p2 = doc.new_page()
    p2.insert_image(pymupdf.Rect(50, 50, 350, 150), stream=_create_scanned_page_image_bytes())

    doc.new_page()  # Page 3 intentionally empty
    doc.save(path)
    doc.close()
    return path


def test_normal_research_pdf_extraction_and_sections(tmp_path: Path) -> None:
    """Normal multi-page research PDF preserves page numbers, document_id, and sections."""
    pdf_path = _create_text_pdf(
        tmp_path / "research.pdf",
        [
            "Quantum Knowledge Graphs\nAuthors: Alice Smith, Bob Jones\n\nAbstract\nWe study rapid internalization.\n\nIntroduction\nKnowledge graphs improve retrieval.",
            "Related Work\nPrior systems used static indexes.\n\nMethodology\nWe combine PyMuPDF and chunking.\n\nLimitations\nRequires clean PDFs.",
            "Results\nAccuracy improved by 15%.\n\nDiscussion\nResults generalize well.\n\nConclusion\nEffective pipeline.\n\nReferences\n[1] Smith 2024.",
        ],
        metadata={
            "title": "Quantum Knowledge Graphs",
            "author": "Alice Smith; Bob Jones",
            "creationDate": "D:20250115120000Z",
        },
    )

    extractor = PDFExtractor()
    result = extractor.extract(pdf_path, document_id="doc_test01")

    assert result.document_id == "doc_test01"
    assert result.page_count == 3
    assert result.empty_pages == []
    assert [p.page_number for p in result.pages] == [1, 2, 3]

    detector = SectionDetector()
    cleaned = [(p.page_number, TextCleaner().clean(p.text)) for p in result.pages]
    sections = detector.detect_sections(cleaned)
    titles = [s.title for s in sections]

    for expected in [
        "Abstract",
        "Introduction",
        "Related Work",
        "Methodology",
        "Limitations",
        "Results",
        "Discussion",
        "Conclusion",
        "References",
    ]:
        assert expected in titles

    meta = MetadataExtractor().extract(pdf_metadata=result.metadata, pages=cleaned)
    assert meta.title == "Quantum Knowledge Graphs"
    assert meta.authors == ["Alice Smith", "Bob Jones"]
    assert meta.publication_year == 2025


def test_scanned_pdf_triggers_ocr_fallback(tmp_path: Path, monkeypatch) -> None:
    """Scanned PDF page with no text triggers OCR and records used_ocr."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_image(pymupdf.Rect(50, 50, 350, 150), stream=_create_scanned_page_image_bytes())
    pdf_path = tmp_path / "scanned.pdf"
    doc.save(pdf_path)
    doc.close()

    monkeypatch.setattr(
        pytesseract,
        "image_to_string",
        lambda _img: "Abstract\nRecovered scanned research text via Tesseract OCR.",
    )

    extraction = PDFExtractor().extract(pdf_path, document_id="doc_scan01")
    ocr_result = OCRProcessor(enabled=True).process_pages(pdf_path, extraction.pages)

    assert ocr_result.ocr_pages == [1]
    assert ocr_result.pages[0].used_ocr is True
    assert "Tesseract OCR" in ocr_result.pages[0].text


def test_mixed_text_and_scanned_pages_selective_ocr(tmp_path: Path, monkeypatch) -> None:
    """OCR runs only on sparse/scanned pages, not on pages with sufficient text."""
    pdf_path = _create_mixed_pdf(tmp_path / "mixed.pdf")
    ocr_calls: list[int] = []

    def fake_ocr(_img) -> str:
        ocr_calls.append(1)
        return "Recovered scanned page two text with enough characters."

    monkeypatch.setattr(pytesseract, "image_to_string", fake_ocr)

    extraction = PDFExtractor().extract(pdf_path, document_id="doc_mix01")
    assert extraction.empty_pages == [2, 3]

    ocr_result = OCRProcessor(enabled=True).process_pages(pdf_path, extraction.pages)
    assert ocr_result.ocr_pages == [2, 3]
    assert ocr_result.pages[0].used_ocr is False
    assert ocr_result.pages[1].used_ocr is True
    assert len(ocr_calls) == 2


def test_ocr_disabled_by_configuration(tmp_path: Path) -> None:
    """When OCR is disabled, sparse pages are returned untouched."""
    pdf_path = _create_text_pdf(tmp_path / "empty_text.pdf", [""])
    extraction = PDFExtractor().extract(pdf_path)
    ocr_result = OCRProcessor(enabled=False).process_pages(pdf_path, extraction.pages)

    assert ocr_result.ocr_pages == []
    assert ocr_result.pages[0].used_ocr is False


def test_missing_tesseract_handled_gracefully(tmp_path: Path, monkeypatch) -> None:
    """Missing Tesseract binary does not crash the pipeline."""
    pdf_path = _create_text_pdf(tmp_path / "sparse.pdf", [""])

    def raise_not_found(_img) -> str:
        raise pytesseract.TesseractNotFoundError()

    monkeypatch.setattr(pytesseract, "image_to_string", raise_not_found)

    extraction = PDFExtractor().extract(pdf_path)
    ocr_result = OCRProcessor(enabled=True).process_pages(pdf_path, extraction.pages)

    assert ocr_result.tesseract_available is False
    assert ocr_result.ocr_pages == []
    assert len(ocr_result.pages) == 1


def test_text_cleaner_preserves_scientific_notation_and_cleans_noise() -> None:
    """TextCleaner removes page numbers and artifacts while keeping math/science symbols."""
    raw = (
        "Page 1 of 10\n"
        "The coef\ufb01cient α = 0.05 ± 0.01 satisfies ∑ x² ≤ ΔE × 10⁻³.\n"
        "Multi-\nline hyphenation and\x00 control\u200b chars.\n\n\n\n"
        "- 1 -\n"
        "Methodology\n"
        "Values ≥ 95% at 37°C with 10 µg/mL."
    )
    cleaned = TextCleaner().clean(raw)

    assert "Page 1 of 10" not in cleaned
    assert "- 1 -" not in cleaned
    assert "coefficient" in cleaned
    assert "α = 0.05 ± 0.01 satisfies ∑ x² ≤ ΔE × 10⁻³." in cleaned
    assert "Multiline hyphenation and control chars." in cleaned
    assert "Methodology" in cleaned
    assert "≥ 95% at 37°C with 10 µg/mL." in cleaned


def test_corrupted_and_password_protected_pdfs(tmp_path: Path) -> None:
    """Corrupted and password-protected PDFs raise specific extraction errors."""
    corrupted = tmp_path / "corrupted.pdf"
    corrupted.write_bytes(b"%PDF-1.4\nnot-a-valid-pdf")
    with pytest.raises(CorruptedPDFError):
        PDFExtractor().extract(corrupted)

    locked = tmp_path / "locked.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Secret content")
    doc.save(
        locked,
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw="secret",
        owner_pw="owner",
    )
    doc.close()

    with pytest.raises(PasswordProtectedPDFError):
        PDFExtractor().extract(locked)


def test_missing_metadata_is_not_fabricated() -> None:
    """Missing title, authors, and year return None / [] rather than fabricated values."""
    meta = MetadataExtractor().extract(
        pdf_metadata={},
        pages=[(1, "")],
    )
    assert meta.title is None
    assert meta.authors == []
    assert meta.publication_year is None


def test_full_preprocessing_pipeline_integration(tmp_path: Path, monkeypatch) -> None:
    """ProcessingService.preprocess_file connects extraction, OCR, cleaning, sectioning, metadata."""
    pdf_path = _create_mixed_pdf(tmp_path / "pipeline.pdf")

    def fake_ocr(img: Image.Image) -> str:
        # Blank white page (page 3) has uniform pixel value 255 -> no text.
        if img.convert("L").getextrema() == (255, 255):
            return ""
        return "Methodology\nScanned methodology details recovered cleanly."

    monkeypatch.setattr(pytesseract, "image_to_string", fake_ocr)

    service = ProcessingService(
        settings=Settings(
            upload_dir=tmp_path / "uploads",
            processed_dir=tmp_path / "processed",
            ocr_enabled=True,
        )
    )
    preprocessed = service.preprocess_file("doc_pipe01", pdf_path)

    assert preprocessed.document_id == "doc_pipe01"
    assert preprocessed.page_count == 3
    assert preprocessed.ocr_pages == [2, 3]
    assert preprocessed.empty_pages == [3]
    assert preprocessed.pages[0].section == "Introduction"
    assert preprocessed.pages[1].section == "Methodology"
    assert preprocessed.pages[2].is_empty is True
