"""Unit and integration tests for Stage 4 section-aware chunking and output contract."""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf

from backend.config import Settings
from backend.document_processing.chunker import DocumentChunker
from backend.document_processing.section_detector import DetectedSection, SectionDetector
from backend.models.schemas import ProcessedChunk
from backend.services.processing_service import process_document_to_chunks


def _make_pdf(path: Path, pages_text: list[str], title: str | None = None) -> Path:
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    if title:
        doc.set_metadata({"title": title})
    doc.save(path)
    doc.close()
    return path


def test_short_document_single_chunk() -> None:
    """Short section produces a single chunk with exact metadata and content."""
    sections = SectionDetector().detect_sections(
        [(1, "Abstract\nThis is a concise summary of the research paper.")]
    )
    chunks = DocumentChunker(chunk_size=500, chunk_overlap=50).chunk_sections(
        document_id="doc_001",
        file_name="short.pdf",
        document_title="Short Paper",
        sections=sections,
    )

    assert len(chunks) == 1
    assert chunks[0].chunk_id == "doc_001_chunk_001"
    assert chunks[0].section == "Abstract"
    assert chunks[0].page_start == 1
    assert chunks[0].page_end == 1
    assert "concise summary" in chunks[0].text


def test_long_document_multiple_chunks_with_overlap_and_preservation() -> None:
    """Long section splits cleanly across sentence/paragraph boundaries with overlap."""
    sentences = [
        f"Sentence {i:02d} discusses experimental parameter alpha and its measured effect."
        for i in range(1, 25)
    ]
    long_body = "\n\n".join(
        [" ".join(sentences[0:8]), " ".join(sentences[8:16]), " ".join(sentences[16:24])]
    )
    sections = [
        DetectedSection(
            title="Methodology",
            text=long_body,
            page_start=2,
            page_end=3,
        )
    ]

    chunker = DocumentChunker(chunk_size=400, chunk_overlap=80)
    chunks = chunker.chunk_sections(
        document_id="doc_long",
        file_name="long.pdf",
        document_title="Long Paper",
        sections=sections,
    )

    assert len(chunks) > 2
    # Check deterministic unique chunk IDs
    expected_ids = [f"doc_long_chunk_{i:03d}" for i in range(1, len(chunks) + 1)]
    assert [c.chunk_id for c in chunks] == expected_ids

    # Check overlap between consecutive chunks
    for prev_chunk, next_chunk in zip(chunks, chunks[1:]):
        tail_words = prev_chunk.text.split()[-4:]
        assert any(word in next_chunk.text for word in tail_words)

    # Check every sentence is preserved without loss
    combined = " ".join(c.text for c in chunks)
    for sentence in sentences:
        assert sentence in combined


def test_multiple_sections_do_not_merge() -> None:
    """Chunks respect section boundaries and never mix adjacent sections."""
    sections = SectionDetector().detect_sections(
        [
            (1, "Abstract\nAbstract content only.\n\nIntroduction\nIntroduction content only."),
            (2, "Results\nResults content only."),
        ]
    )
    chunks = DocumentChunker(chunk_size=1000, chunk_overlap=100).chunk_sections(
        document_id="doc_sec",
        file_name="sections.pdf",
        document_title="Sections Paper",
        sections=sections,
    )

    assert [c.section for c in chunks] == ["Abstract", "Introduction", "Results"]
    assert "Introduction" not in chunks[0].text
    assert "Results" not in chunks[1].text


def test_missing_headings_uses_general_section() -> None:
    """Documents without headings are chunked under 'General' without losing text."""
    sections = SectionDetector().detect_sections(
        [(1, "First unheaded paragraph with research observations.\n\nSecond paragraph.")]
    )
    chunks = DocumentChunker(chunk_size=500, chunk_overlap=50).chunk_sections(
        document_id="doc_nohead",
        file_name="plain.pdf",
        document_title="Plain Document",
        sections=sections,
    )

    assert len(chunks) == 1
    assert chunks[0].section == "General"
    assert "First unheaded paragraph" in chunks[0].text
    assert "Second paragraph." in chunks[0].text


def test_multipage_section_preserves_exact_page_references() -> None:
    """Chunks inside a multi-page section record accurate page_start and page_end."""
    page2_text = "Methodology\n" + ("Page two details. " * 25)
    page3_text = "Page three details. " * 25
    page4_text = "Page four conclusion of methods. " * 15

    sections = SectionDetector().detect_sections(
        [(2, page2_text), (3, page3_text), (4, page4_text)]
    )
    chunks = DocumentChunker(chunk_size=350, chunk_overlap=50).chunk_sections(
        document_id="doc_pages",
        file_name="multipage.pdf",
        document_title="Multi-Page Paper",
        sections=sections,
    )

    assert len(chunks) >= 3
    assert chunks[0].page_start == 2
    assert chunks[-1].page_end == 4
    assert all(1 <= c.page_start <= c.page_end <= 4 for c in chunks)
    # First chunk should not claim to end on page 4
    assert chunks[0].page_end < 4


def test_empty_document_returns_no_chunks() -> None:
    """Empty document text produces an empty chunk list."""
    sections = SectionDetector().detect_sections([(1, ""), (2, "   \n  ")])
    chunks = DocumentChunker().chunk_sections(
        document_id="doc_empty",
        file_name="empty.pdf",
        document_title="Empty",
        sections=sections,
    )
    assert chunks == []


def test_exact_json_schema_and_sample_file() -> None:
    """Sample processed chunks JSON validates strictly against ProcessedChunk."""
    sample_path = Path(__file__).resolve().parents[1] / "samples" / "sample_processed_chunks.json"
    assert sample_path.exists()

    raw_items = json.loads(sample_path.read_text(encoding="utf-8"))
    assert len(raw_items) >= 3

    expected_keys = {
        "document_id",
        "chunk_id",
        "document_title",
        "text",
        "page_start",
        "page_end",
        "section",
        "source",
    }
    for raw in raw_items:
        assert set(raw.keys()) == expected_keys
        assert set(raw["source"].keys()) == {"file_name", "document_id"}
        validated = ProcessedChunk.model_validate(raw)
        assert validated.model_dump() == raw


def test_process_document_to_chunks_end_to_end(tmp_path: Path) -> None:
    """Reusable process_document_to_chunks works directly on a PDF without MongoDB."""
    pdf_path = _make_pdf(
        tmp_path / "end_to_end.pdf",
        [
            "Abstract\nEnd-to-end chunking test abstract.",
            "Methodology\nDetailed experimental steps on page two.",
        ],
        title="End-to-End Paper",
    )

    settings = Settings(
        upload_dir=tmp_path / "uploads",
        processed_dir=tmp_path / "processed",
        chunk_size=500,
        chunk_overlap=50,
        ocr_enabled=False,
    )
    chunks = process_document_to_chunks(
        document_id="doc_e2e_001",
        file_path=pdf_path,
        file_name="end_to_end.pdf",
        settings=settings,
    )

    assert len(chunks) == 2
    assert chunks[0].chunk_id == "doc_e2e_001_chunk_001"
    assert chunks[0].document_title == "End-to-End Paper"
    assert chunks[0].page_start == 1
    assert chunks[1].chunk_id == "doc_e2e_001_chunk_002"
    assert chunks[1].section == "Methodology"
    assert chunks[1].page_start == 2
    assert chunks[1].source.file_name == "end_to_end.pdf"
    assert chunks[1].source.document_id == "doc_e2e_001"
