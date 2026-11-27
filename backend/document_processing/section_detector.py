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
        """Group page text into DetectedSection blocks with page spans."""
        sections: list[DetectedSection] = []
        current_title = default_section
        current_lines: list[str] = []
        current_start: int | None = None
        current_end: int | None = None

        for page_number, text in pages:
            for line in text.splitlines():
                stripped = line.strip()
                if not stripped:
                    if current_lines and current_lines[-1] != "":
                        current_lines.append("")
                    continue

                if self.is_heading(stripped):
                    if current_lines and current_start is not None and current_end is not None:
                        body = "\n".join(current_lines).strip()
                        if body:
                            sections.append(
                                DetectedSection(
                                    title=current_title,
                                    text=body,
                                    page_start=current_start,
                                    page_end=current_end,
                                )
                            )
                    current_title = stripped.rstrip(":")
                    current_lines = []
                    current_start = page_number
                    current_end = page_number
                    continue

                if current_start is None:
                    current_start = page_number
                current_end = page_number
                current_lines.append(stripped)

        if current_lines and current_start is not None and current_end is not None:
            body = "\n".join(current_lines).strip()
            if body:
                sections.append(
                    DetectedSection(
                        title=current_title,
                        text=body,
                        page_start=current_start,
                        page_end=current_end,
                    )
                )

        return sections
