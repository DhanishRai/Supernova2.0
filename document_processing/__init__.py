"""Document processing package: PDF extraction, OCR, cleaning, sectioning, metadata, and chunking."""

from document_processing.chunking import DocumentChunker
from document_processing.duplicate_detector import DuplicateDetector
from document_processing.metadata import ExtractedMetadata, MetadataExtractor
from document_processing.ocr import OCRProcessor, OCRResult
from document_processing.pdf_extractor import ExtractedPage, PDFExtractionResult, PDFExtractor
from document_processing.section_detector import DetectedSection, SectionDetector
from document_processing.text_cleaner import TextCleaner

__all__ = [
    "DetectedSection",
    "DocumentChunker",
    "DuplicateDetector",
    "ExtractedMetadata",
    "ExtractedPage",
    "MetadataExtractor",
    "OCRProcessor",
    "OCRResult",
    "PDFExtractionResult",
    "PDFExtractor",
    "SectionDetector",
    "TextCleaner",
]
