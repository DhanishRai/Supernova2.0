"""Document processing pipeline modules."""

from backend.document_processing.chunker import DocumentChunker
from backend.document_processing.duplicate_detector import (
    DuplicateCheckResult,
    DuplicateDetector,
)
from backend.document_processing.metadata_extractor import (
    ExtractedMetadata,
    MetadataExtractor,
)
from backend.document_processing.ocr_processor import OCRProcessor, OCRResult
from backend.document_processing.pdf_extractor import (
    CorruptedPDFError,
    ExtractedPage,
    PDFExtractionError,
    PDFExtractionResult,
    PDFExtractor,
    PasswordProtectedPDFError,
)
from backend.document_processing.section_detector import DetectedSection, SectionDetector
from backend.document_processing.text_cleaner import TextCleaner

__all__ = [
    "CorruptedPDFError",
    "DetectedSection",
    "DocumentChunker",
    "DuplicateCheckResult",
    "DuplicateDetector",
    "ExtractedMetadata",
    "ExtractedPage",
    "MetadataExtractor",
    "OCRProcessor",
    "OCRResult",
    "PDFExtractionError",
    "PDFExtractionResult",
    "PDFExtractor",
    "PasswordProtectedPDFError",
    "SectionDetector",
    "TextCleaner",
]
