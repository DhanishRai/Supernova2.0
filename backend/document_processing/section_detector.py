"""Deterministic section heading detection across cleaned document pages."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class DetectedSection:
    """Logical document section spanning one or more pages."""

    title: str
    text: str
    page_start: int
    page_end: int
    page_spans: tuple[tuple[int, int, int], ...] = ()


class SectionDetector:
    """Identifies common academic and technical section boundaries."""

    _NUMBERED_HEADING_RE = re.compile(
        r"^(?:\d+(?:\.\d+)*|[IVX]+)\.?\s+[A-Z][A-Za-z0-9 ,:\-]{2,80}$"
    )
    _KNOWN_HEADINGS = {
        "abstract",
        "introduction",
        "background",
        "related work",
        "literature review",
        "methodology",
        "methods",
        "materials and methods",
        "experiments",
        "experimental setup",
        "results",
        "discussion",
        "conclusion",
        "conclusions",
        "limitations",
        "limitations and future work",
        "future work",
        "acknowledgments",
        "acknowledgements",
        "references",
        "appendix",
    }

    def is_heading(self, line: str) -> bool:
        """Return True if a line looks like a section heading."""
        stripped = line.strip()
        if not stripped or len(stripped) > 90:
            return False

        normalized = re.sub(r"^(?:\d+(?:\.\d+)*|[IVX]+)\.?\s+", "", stripped)
        if normalized.lower().rstrip(":") in self._KNOWN_HEADINGS:
            return True
        if stripped.lower().rstrip(":") in self._KNOWN_HEADINGS:
            return True
        if self._NUMBERED_HEADING_RE.match(stripped):
            return True
        if stripped.isupper() and 2 <= len(stripped.split()) <= 8:
            return True
        return False

    def detect_sections(
        self,
        pages: list[tuple[int, str]],
        default_section: str = "General",
    ) -> list[DetectedSection]:
        """Group page text into DetectedSection blocks with exact page spans."""
        sections: list[DetectedSection] = []
        current_title = default_section
        current_entries: list[tuple[int, str]] = []
        current_start: int | None = None
        current_end: int | None = None

        def _flush_section() -> None:
            if not current_entries or current_start is None or current_end is None:
                return
            parts: list[str] = []
            spans: list[tuple[int, int, int]] = []
            cursor = 0
            for page_num, line in current_entries:
                if parts:
                    parts.append("\n")
                    cursor += 1
                start_offset = cursor
                parts.append(line)
                cursor += len(line)
                if line:
                    spans.append((start_offset, cursor, page_num))

            body = "".join(parts).strip()
            if body:
                sections.append(
                    DetectedSection(
                        title=current_title,
                        text=body,
                        page_start=current_start,
                        page_end=current_end,
                        page_spans=tuple(spans),
                    )
                )

        for page_number, text in pages:
            for line in text.splitlines():
                stripped = line.strip()
                if not stripped:
                    if current_entries and current_entries[-1][1] != "":
                        current_entries.append((page_number, ""))
                    continue

                if self.is_heading(stripped):
                    _flush_section()
                    current_title = stripped.rstrip(":")
                    current_entries = []
                    current_start = page_number
                    current_end = page_number
                    continue

                if current_start is None:
                    current_start = page_number
                current_end = page_number
                current_entries.append((page_number, stripped))

        _flush_section()
        return sections
