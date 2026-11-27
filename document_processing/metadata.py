"""Document metadata extraction from PDF properties and opening page text."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ExtractedMetadata:
    """Normalized bibliographic metadata extracted from a document."""

    title: str | None = None
    authors: list[str] = field(default_factory=list)
    publication_year: int | None = None


class MetadataExtractor:
    """Extracts title, authors, and publication year without fabricating missing data."""

    _YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
    _PDF_DATE_YEAR_RE = re.compile(r"(?:D:)?(19\d{2}|20\d{2})")
    _AUTHOR_PREFIX_RE = re.compile(r"^(?:authors?|by)\s*:\s*(.+)$", re.IGNORECASE)
    _NON_TITLE_HEADINGS = {
        "abstract",
        "introduction",
        "table of contents",
        "contents",
    }

    def extract(
        self,
        *,
        pdf_metadata: dict[str, Any],
        pages: list[tuple[int, str]],
    ) -> ExtractedMetadata:
        """Extract document title, authors, and publication year when reliably present."""
        raw_title = str(pdf_metadata.get("title") or "").strip()
        title = raw_title if raw_title else self._infer_title(pages)

        raw_author = str(pdf_metadata.get("author") or "").strip()
        if raw_author:
            authors = [
                author.strip()
                for author in re.split(r"[;,]", raw_author)
                if author.strip()
            ]
        else:
            authors = self._infer_authors(pages)

        year = self._extract_year(pdf_metadata, pages)
        return ExtractedMetadata(title=title, authors=authors, publication_year=year)

    def _infer_title(self, pages: list[tuple[int, str]]) -> str | None:
        """Infer a title from the opening lines of the first page if plausible."""
        if not pages:
            return None
        first_page_text = pages[0][1]
        for line in first_page_text.splitlines()[:8]:
            candidate = line.strip()
            if not candidate:
                continue
            if candidate.lower().rstrip(":") in self._NON_TITLE_HEADINGS:
                continue
            if 5 <= len(candidate) <= 180 and any(ch.isalpha() for ch in candidate):
                return candidate
        return None

    def _infer_authors(self, pages: list[tuple[int, str]]) -> list[str]:
        """Extract explicitly labeled authors from the first page if present."""
        if not pages:
            return []
        for line in pages[0][1].splitlines()[:15]:
            match = self._AUTHOR_PREFIX_RE.match(line.strip())
            if match:
                return [
                    author.strip()
                    for author in re.split(r"[;,]", match.group(1))
                    if author.strip()
                ]
        return []

    def _extract_year(
        self, pdf_metadata: dict[str, Any], pages: list[tuple[int, str]]
    ) -> int | None:
        """Extract a plausible 4-digit publication year from metadata or first page."""
        for key in ("creationDate", "modDate"):
            value = str(pdf_metadata.get(key) or "")
            match = self._PDF_DATE_YEAR_RE.search(value)
            if match:
                return int(match.group(1))

        if pages:
            match = self._YEAR_RE.search(pages[0][1][:1500])
            if match:
                return int(match.group(1))

        return None
