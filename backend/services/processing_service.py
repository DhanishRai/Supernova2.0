"""Orchestration service for the document processing pipeline."""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path

from backend.config import Settings, get_settings
from backend.document_processing.chunker import DocumentChunker
from backend.document_processing.duplicate_detector import DuplicateDetector
from backend.document_processing.metadata_extractor import (
    ExtractedMetadata,
    MetadataExtractor,
)
from backend.document_processing.ocr_processor import OCRProcessor
from backend.document_processing.pdf_extractor import PDFExtractor
from backend.document_processing.section_detector import DetectedSection, SectionDetector
from backend.document_processing.text_cleaner import TextCleaner
from backend.models.schemas import ProcessedChunk, ProcessingStatus
from backend.services.document_service import DocumentService

logger = logging.getLogger(__name__)

_ACTIVE_LOCK = threading.Lock()
_ACTIVE_DOCUMENT_IDS: set[str] = set()


class AlreadyProcessingError(RuntimeError):
    """Raised when a document is already actively being processed."""


@dataclass(frozen=True)
class PreprocessedPage:
    """Page-level structured output produced by the Stage 3 preprocessing pipeline."""

    page_number: int
    raw_text: str
    cleaned_text: str
    is_empty: bool
    used_ocr: bool
    section: str


@dataclass(frozen=True)
class PreprocessedDocument:
    """Complete page-level structured output ready for chunking."""

    document_id: str
    page_count: int
    pages: list[PreprocessedPage]
    sections: list[DetectedSection]
    metadata: ExtractedMetadata
    ocr_pages: list[int] = field(default_factory=list)
    empty_pages: list[int] = field(default_factory=list)


class ProcessingService:
    """Coordinates PDF extraction, OCR, cleaning, sectioning, metadata, and chunking."""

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

    @staticmethod
    def claim_processing(document_id: str) -> bool:
        """Atomically claim an in-process lock for document_id."""
        with _ACTIVE_LOCK:
            if document_id in _ACTIVE_DOCUMENT_IDS:
                return False
            _ACTIVE_DOCUMENT_IDS.add(document_id)
            return True

    @staticmethod
    def release_processing(document_id: str) -> None:
        """Release the in-process lock for document_id."""
        with _ACTIVE_LOCK:
            _ACTIVE_DOCUMENT_IDS.discard(document_id)

    def preprocess_file(
        self,
        document_id: str,
        file_path: Path,
    ) -> PreprocessedDocument:
        """Run extraction, selective OCR, cleaning, sectioning, and metadata extraction."""
        extraction = self._pdf_extractor.extract(file_path, document_id=document_id)
        ocr_result = self._ocr_processor.process_pages(file_path, extraction.pages)

        cleaned_pairs: list[tuple[int, str]] = []
        cleaned_by_page: dict[int, str] = {}
        for page in ocr_result.pages:
            cleaned = self._text_cleaner.clean(page.text)
            cleaned_pairs.append((page.page_number, cleaned))
            cleaned_by_page[page.page_number] = cleaned

        metadata = self._metadata_extractor.extract(
            pdf_metadata=extraction.metadata,
            pages=cleaned_pairs,
        )
        sections = self._section_detector.detect_sections(cleaned_pairs)

        page_section_map: dict[int, str] = {}
        for section in sections:
            for page_num in range(section.page_start, section.page_end + 1):
                page_section_map.setdefault(page_num, section.title)

        preprocessed_pages: list[PreprocessedPage] = []
        empty_pages: list[int] = []
        for page in ocr_result.pages:
            cleaned = cleaned_by_page[page.page_number]
            is_empty = not cleaned.strip()
            if is_empty:
                empty_pages.append(page.page_number)
            preprocessed_pages.append(
                PreprocessedPage(
                    page_number=page.page_number,
                    raw_text=page.text,
                    cleaned_text=cleaned,
                    is_empty=is_empty,
                    used_ocr=page.used_ocr,
                    section=page_section_map.get(page.page_number, "General"),
                )
            )

        return PreprocessedDocument(
            document_id=document_id,
            page_count=extraction.page_count,
            pages=preprocessed_pages,
            sections=sections,
            metadata=metadata,
            ocr_pages=ocr_result.ocr_pages,
            empty_pages=empty_pages,
        )

    def process_document_to_chunks(
        self,
        document_id: str,
        file_path: Path | str,
        file_name: str | None = None,
    ) -> list[ProcessedChunk]:
        """Extract, clean, section, and chunk a PDF into ProcessedChunk objects.

        This method does not depend on MongoDB, Qdrant, or NetworkX, making it
        safe for direct reuse by downstream team modules.
        """
        resolved_path = Path(file_path)
        resolved_name = file_name or resolved_path.name
        preprocessed = self.preprocess_file(document_id, resolved_path)
        chunk_title = preprocessed.metadata.title or Path(resolved_name).stem
        return self._chunker.chunk_sections(
            document_id=document_id,
            file_name=resolved_name,
            document_title=chunk_title,
            sections=preprocessed.sections,
        )

    def _export_chunks_json(
        self, document_id: str, chunks: list[ProcessedChunk]
    ) -> Path:
        """Persist processed chunks as a JSON file in storage/processed."""
        self._settings.processed_dir.mkdir(parents=True, exist_ok=True)
        output_path = self._settings.processed_dir / f"{document_id}_chunks.json"
        payload = [chunk.model_dump(mode="json") for chunk in chunks]
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return output_path

    def process_file(
        self,
        document_id: str,
        file_path: Path,
        file_name: str,
        *,
        preclaimed: bool = False,
    ) -> list[ProcessedChunk]:
        """Run the full idempotent document processing pipeline and persist results."""
        if not preclaimed and not self.claim_processing(document_id):
            raise AlreadyProcessingError(
                f"Document '{document_id}' is already being processed."
            )

        try:
            self._document_service.update_status(
                document_id,
                ProcessingStatus.PROCESSING,
                updates={"progress": 10},
            )

            if not file_path.exists():
                raise FileNotFoundError(
                    f"Uploaded PDF file is missing on disk: {file_path}"
                )

            preprocessed = self.preprocess_file(document_id, file_path)
            self._document_service.update_status(
                document_id,
                ProcessingStatus.PROCESSING,
                updates={"progress": 60},
            )

            chunk_title = preprocessed.metadata.title or Path(file_name).stem
            chunks = self._chunker.chunk_sections(
                document_id=document_id,
                file_name=file_name,
                document_title=chunk_title,
                sections=preprocessed.sections,
            )
            self._document_service.update_status(
                document_id,
                ProcessingStatus.PROCESSING,
                updates={"progress": 85},
            )

            self._document_service.save_chunks(document_id, chunks)
            processed_file_path = self._export_chunks_json(document_id, chunks)
            self._document_service.update_status(
                document_id,
                ProcessingStatus.COMPLETED,
                updates={
                    "document_title": preprocessed.metadata.title,
                    "authors": preprocessed.metadata.authors,
                    "publication_year": preprocessed.metadata.publication_year,
                    "page_count": preprocessed.page_count,
                    "chunk_count": len(chunks),
                    "progress": 100,
                    "processed_file_path": str(processed_file_path),
                },
            )
            logger.info(
                "Processed document '%s' into %d chunks (OCR pages: %s)",
                document_id,
                len(chunks),
                preprocessed.ocr_pages,
            )
            return chunks
        except Exception as exc:
            logger.exception("Failed to process document '%s': %s", document_id, exc)
            try:
                self._document_service.update_status(
                    document_id,
                    ProcessingStatus.FAILED,
                    error_message=str(exc),
                    updates={"progress": 0},
                )
            except Exception as db_exc:
                logger.error(
                    "Failed to persist FAILED status for '%s': %s",
                    document_id,
                    db_exc,
                )
            raise
        finally:
            self.release_processing(document_id)

    def run_background_processing(
        self,
        document_id: str,
        file_path: Path,
        file_name: str,
    ) -> None:
        """BackgroundTasks entrypoint that executes process_file safely."""
        try:
            self.process_file(
                document_id=document_id,
                file_path=file_path,
                file_name=file_name,
                preclaimed=True,
            )
        except Exception:
            # Error status and traceback are already recorded inside process_file.
            return


def process_document_to_chunks(
    document_id: str,
    file_path: Path | str,
    file_name: str | None = None,
    settings: Settings | None = None,
) -> list[ProcessedChunk]:
    """Convenience function to process a PDF file directly into ProcessedChunk objects."""
    service = ProcessingService(settings=settings)
    return service.process_document_to_chunks(
        document_id=document_id,
        file_path=file_path,
        file_name=file_name,
    )
