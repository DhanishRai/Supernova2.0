"""Section-aware overlapping text chunker producing ProcessedChunk models."""

from __future__ import annotations

from backend.document_processing.section_detector import DetectedSection
from backend.models.schemas import ChunkSource, ProcessedChunk


class DocumentChunker:
    """Splits detected sections into overlapping chunks matching ProcessedChunk."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_text(self, text: str) -> list[str]:
        """Split a block of text into overlapping segments respecting word boundaries."""
        cleaned = text.strip()
        if not cleaned:
            return []
        if len(cleaned) <= self.chunk_size:
            return [cleaned]

        segments: list[str] = []
        start = 0
        text_len = len(cleaned)

        while start < text_len:
            end = min(start + self.chunk_size, text_len)
            if end < text_len:
                boundary = cleaned.rfind(" ", start + self.chunk_size // 2, end)
                if boundary > start:
                    end = boundary

            segment = cleaned[start:end].strip()
            if segment:
                segments.append(segment)

            if end >= text_len:
                break
            start = max(end - self.chunk_overlap, start + 1)

        return segments

    def chunk_sections(
        self,
        *,
        document_id: str,
        file_name: str,
        document_title: str,
        sections: list[DetectedSection],
    ) -> list[ProcessedChunk]:
        """Convert detected sections into a sequence of ProcessedChunk instances."""
        chunks: list[ProcessedChunk] = []
        counter = 1

        for section in sections:
            for segment in self.split_text(section.text):
                chunk_id = f"{document_id}_chunk_{counter:03d}"
                chunks.append(
                    ProcessedChunk(
                        document_id=document_id,
                        chunk_id=chunk_id,
                        document_title=document_title,
                        text=segment,
                        page_start=section.page_start,
                        page_end=section.page_end,
                        section=section.title,
                        source=ChunkSource(
                            file_name=file_name,
                            document_id=document_id,
                        ),
                    )
                )
                counter += 1

        return chunks
