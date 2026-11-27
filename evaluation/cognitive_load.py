"""Evaluation metrics for measuring cognitive overload reduction."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CognitiveLoadReductionMetrics:
    """Quantifies how much dense research information was condensed into structured knowledge."""

    raw_character_count: int
    structured_character_count: int
    compression_ratio: float
    estimated_reading_minutes_saved: float


class CognitiveLoadEvaluator:
    """Computes reading time saved and structural compression metrics."""

    WORDS_PER_MINUTE = 200.0
    CHARS_PER_WORD = 5.0

    def evaluate(
        self,
        raw_text: str,
        structured_text: str,
    ) -> CognitiveLoadReductionMetrics:
        raw_chars = len(raw_text)
        struct_chars = len(structured_text)

        ratio = round(struct_chars / max(1, raw_chars), 3)

        raw_words = raw_chars / self.CHARS_PER_WORD
        struct_words = struct_chars / self.CHARS_PER_WORD

        raw_minutes = raw_words / self.WORDS_PER_MINUTE
        struct_minutes = struct_words / self.WORDS_PER_MINUTE

        saved_minutes = max(0.0, round(raw_minutes - struct_minutes, 1))

        return CognitiveLoadReductionMetrics(
            raw_character_count=raw_chars,
            structured_character_count=struct_chars,
            compression_ratio=ratio,
            estimated_reading_minutes_saved=saved_minutes,
        )
