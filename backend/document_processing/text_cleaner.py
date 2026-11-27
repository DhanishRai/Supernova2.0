"""Text normalization and cleanup utilities for extracted PDF content."""

from __future__ import annotations

import re
import unicodedata


class TextCleaner:
    """Normalizes whitespace, line breaks, and hyphenation in extracted text."""

    _CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
    _HYPHENATED_BREAK_RE = re.compile(r"(\w)-\s*\n\s*(\w)")
    _MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
    _INLINE_SPACES_RE = re.compile(r"[ \t]{2,}")

    def clean(self, text: str) -> str:
        """Normalize Unicode, de-hyphenate line wraps, and collapse noisy whitespace."""
        if not text:
            return ""

        normalized = unicodedata.normalize("NFKC", text)
        normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
        normalized = self._CONTROL_CHARS_RE.sub("", normalized)
        normalized = self._HYPHENATED_BREAK_RE.sub(r"\1\2", normalized)

        cleaned_lines = [
            self._INLINE_SPACES_RE.sub(" ", line).strip()
            for line in normalized.split("\n")
        ]
        joined = "\n".join(cleaned_lines)
        return self._MULTI_NEWLINE_RE.sub("\n\n", joined).strip()
