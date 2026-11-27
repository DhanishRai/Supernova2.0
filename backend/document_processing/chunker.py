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

    def _find_split_end(self, text: str, start: int, max_end: int) -> int:
        """Choose the cleanest split point preferring paragraph, sentence, then word."""
        min_search = start + max(1, self.chunk_size // 2)

        para_idx = text.rfind("\n\n", min_search, max_end)
        if para_idx > start:
            return para_idx

        best_sentence_end = -1
        for marker in (". ", "! ", "? ", ".\n", "!\n", "?\n"):
            idx = text.rfind(marker, min_search, max_end)
            if idx > best_sentence_end:
                best_sentence_end = idx + 1
        if best_sentence_end > start:
            return best_sentence_end

        line_idx = text.rfind("\n", min_search, max_end)
        if line_idx > start:
            return line_idx

        space_idx = text.rfind(" ", min_search, max_end)
        if space_idx > start:
            return space_idx

        return max_end

    def split_text_with_offsets(self, text: str) -> list[tuple[int, int, str]]:
        """Split text into overlapping (start, end, segment) tuples."""
        cleaned = text.strip()
        if not cleaned:
            return []
        if len(cleaned) <= self.chunk_size:
            return [(0, len(cleaned), cleaned)]

        results: list[tuple[int, int, str]] = []
        start = 0
        text_len = len(cleaned)

        while start < text_len:
            max_end = min(start + self.chunk_size, text_len)
            end = max_end if max_end >= text_len else self._find_split_end(cleaned, start, max_end)

            segment = cleaned[start:end].strip()
            if segment and (not results or results[-1][2] != segment):
                results.append((start, end, segment))

            if end >= text_len:
                break

            next_start = max(end - self.chunk_overlap, start + 1)
            if (
                next_start < end
                and not cleaned[next_start - 1].isspace()
                and not cleaned[next_start].isspace()
            ):
                space_pos = cleaned.find(" ", next_start, end)
                if space_pos != -1:
                    next_start = space_pos + 1
            while next_start < text_len and cleaned[next_start].isspace():
                next_start += 1
            start = next_start

        return results

    def split_text(self, text: str) -> list[str]:
        """Split a block of text into overlapping segments."""
        return [segment for _, _, segment in self.split_text_with_offsets(text)]

    @staticmethod
    def _resolve_page_range(
        section: DetectedSection,
        chunk_start: int,
        chunk_end: int,
    ) -> tuple[int, int]:
        """Determine exact page_start and page_end for a chunk within a section."""
        if not section.page_spans:
            return section.page_start, section.page_end

        overlapping_pages = [
            page_num
            for span_start, span_end, page_num in section.page_spans
            if span_end > chunk_start and span_start < chunk_end
        ]
        if not overlapping_pages:
            return section.page_start, section.page_end
        return min(overlapping_pages), max(overlapping_pages)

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
            for chunk_start, chunk_end, segment in self.split_text_with_offsets(section.text):
                page_start, page_end = self._resolve_page_range(
                    section, chunk_start, chunk_end
                )
                chunk_id = f"{document_id}_chunk_{counter:03d}"
                chunks.append(
                    ProcessedChunk(
                        document_id=document_id,
                        chunk_id=chunk_id,
                        document_title=document_title,
                        text=segment,
                        page_start=page_start,
                        page_end=page_end,
                        section=section.title,
                        source=ChunkSource(
                            file_name=file_name,
                            document_id=document_id,
                        ),
                    )
                )
                counter += 1

        return chunks
