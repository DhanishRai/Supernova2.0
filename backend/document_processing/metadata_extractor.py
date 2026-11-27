"""Document metadata extraction from PDF properties and opening page text."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ExtractedMetadata:
    """Normalized bibliographic metadata extracted from a document."""

    title: str
    authors: list[str] = field(default_factory=list)
    publication_year: int | None = None


class MetadataExtractor:
    """Extracts title, authors, and publication year from PDF metadata and text."""

    _YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")

    def extract(
        self,
        *,
        pdf_metadata: dict[str, Any],
        pages: list[tuple[int, str]],
        fallback_title: str,
    ) -> ExtractedMetadata:
        """Extract document title, authors, and publication year."""
        raw_title = str(pdf_metadata.get("title") or "").strip()
        title = raw_title if raw_title else self._infer_title(pages, fallback_title)

        raw_author = str(pdf_metadata.get("author") or "").strip()
        authors = [
            author.strip()
            for author in re.split(r"[;,]", raw_author)
            if author.strip()
        ]

        year = self._extract_year(pdf_metadata, pages)
        return ExtractedMetadata(title=title, authors=authors, publication_year=year)

    def _infer_title(
        self, pages: list[tuple[int, str]], fallback_title: str
    ) -> str:
        """Infer a title from the first non-empty line on the first page."""
        if not pages:
            return fallback_title
        first_page_text = pages[0][1]
        for line in first_page_text.splitlines():
            candidate = line.strip()
            if 5 <= len(candidate) <= 160:
                return candidate
        return fallback_title

    def _extract_year(
        self, pdf_metadata: dict[str, Any], pages: list[tuple[int, str]]
    ) -> int | None:
        """Extract a plausible 4-digit publication year from metadata or first page."""
        for key in ("creationDate", "modDate"):
            value = str(pdf_metadata.get(key) or "")
            match = self._YEAR_RE.search(value)
            if match:
                return int(match.group(1))

        if pages:
            match = self._YEAR_RE.search(pages[0][1][:1500])
            if match:
                return int(match.group(1))

        return None
