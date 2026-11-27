"""Text normalization and cleanup utilities for extracted PDF content."""

from __future__ import annotations

import re
import unicodedata


class TextCleaner:
    """Normalizes whitespace and removes extraction noise while preserving scientific notation."""

    _CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200d\ufeff]")
    _SOFT_HYPHEN = "\u00ad"
    _HYPHENATED_BREAK_RE = re.compile(r"([A-Za-z])-\s*\n\s*([A-Za-z])")
    _MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
    _INLINE_SPACES_RE = re.compile(r"[ \t]{2,}")
    _PAGE_NUMBER_LINE_RE = re.compile(
        r"^(?:page\s*\d{1,4}(?:\s*(?:/|of)\s*\d{1,4})?|[-–—]\s*\d{1,4}\s*[-–—]|\d{1,4})$",
        re.IGNORECASE,
    )
    _LIGATURES = str.maketrans(
        {
            "\ufb00": "ff",
            "\ufb01": "fi",
            "\ufb02": "fl",
            "\ufb03": "ffi",
            "\ufb04": "ffl",
        }
    )

    def clean(self, text: str) -> str:
        """Clean extraction artifacts while preserving paragraphs, headings, and math."""
        if not text:
            return ""

        normalized = unicodedata.normalize("NFC", text).translate(self._LIGATURES)
        normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
        normalized = normalized.replace(self._SOFT_HYPHEN, "")
        normalized = self._CONTROL_CHARS_RE.sub("", normalized)
        normalized = self._HYPHENATED_BREAK_RE.sub(r"\1\2", normalized)

        cleaned_lines: list[str] = []
        for raw_line in normalized.split("\n"):
            line = self._INLINE_SPACES_RE.sub(" ", raw_line).strip()
            if line and self._PAGE_NUMBER_LINE_RE.match(line):
                continue
            cleaned_lines.append(line)

        joined = "\n".join(cleaned_lines)
        return self._MULTI_NEWLINE_RE.sub("\n\n", joined).strip()
