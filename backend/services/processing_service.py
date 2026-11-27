"""Orchestration service for the document processing pipeline."""

from __future__ import annotations

import logging
from pathlib import Path

from backend.config import Settings, get_settings
from backend.document_processing.chunker import DocumentChunker
from backend.document_processing.duplicate_detector import DuplicateDetector
from backend.document_processing.metadata_extractor import MetadataExtractor
from backend.document_processing.ocr_processor import OCRProcessor
from backend.document_processing.pdf_extractor import PDFExtractor
from backend.document_processing.section_detector import SectionDetector
from backend.document_processing.text_cleaner import TextCleaner
from backend.models.schemas import ProcessedChunk, ProcessingStatus
from backend.services.document_service import DocumentService

logger = logging.getLogger(__name__)


class ProcessingService:
    """Coordinates PDF extraction, OCR, cleaning, chunking, and metadata extraction."""

    def __init__(
        self,
        settings: Settings | None = None,
        document_service: DocumentService | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._document_service = document_service or DocumentService()
        self._pdf_extractor = PDFExtractor()
        self._ocr_processor = OCRProcessor(
            enabled=self._settings.ocr_enabled,
            tesseract_cmd=self._settings.tesseract_cmd or None,
        )
        self._text_cleaner = TextCleaner()
        self._section_detector = SectionDetector()
        self._chunker = DocumentChunker(
            chunk_size=self._settings.chunk_size,
            chunk_overlap=self._settings.chunk_overlap,
        )
        self._metadata_extractor = MetadataExtractor()
        self._duplicate_detector = DuplicateDetector()

    def process_file(
        self,
        document_id: str,
        file_path: Path,
        file_name: str,
    ) -> list[ProcessedChunk]:
        """Run the full document processing pipeline for a stored PDF file."""
        self._document_service.update_status(
            document_id, ProcessingStatus.PROCESSING
        )
        try:
            extraction = self._pdf_extractor.extract(file_path)
            pages = extraction.pages

            if self._ocr_processor.enabled:
                pages = self._ocr_processor.process_sparse_pages(file_path, pages)

            cleaned_pages = [
                (page.page_number, self._text_cleaner.clean(page.text))
                for page in pages
            ]
            metadata = self._metadata_extractor.extract(
                pdf_metadata=extraction.metadata,
                pages=cleaned_pages,
                fallback_title=Path(file_name).stem,
            )
            sections = self._section_detector.detect_sections(cleaned_pages)
            chunks = self._chunker.chunk_sections(
                document_id=document_id,
                file_name=file_name,
                document_title=metadata.title,
                sections=sections,
            )

            self._document_service.save_chunks(document_id, chunks)
            self._document_service.update_status(
                document_id,
                ProcessingStatus.COMPLETED,
                updates={
                    "document_title": metadata.title,
                    "authors": metadata.authors,
                    "publication_year": metadata.publication_year,
                    "page_count": extraction.page_count,
                },
            )
            logger.info(
                "Processed document '%s' into %d chunks", document_id, len(chunks)
            )
            return chunks
        except Exception as exc:
            logger.exception("Failed to process document '%s': %s", document_id, exc)
            self._document_service.update_status(
                document_id,
                ProcessingStatus.FAILED,
                error_message=str(exc),
            )
            raise
