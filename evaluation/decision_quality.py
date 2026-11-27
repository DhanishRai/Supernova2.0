"""Evaluation metrics for evidence-backed decision quality and grounding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DecisionQualityReport:
    """Scorecard evaluating the empirical validity of a decision report."""

    grounding_score: float
    has_tradeoffs: bool
    citation_density: float
    validity_rating: str


class DecisionQualityEvaluator:
    """Assesses evidence density, citation integrity, and tradeoff coverage in decision reports."""

    def evaluate(self, report: dict[str, Any]) -> DecisionQualityReport:
        approaches = report.get("candidate_approaches") or []
        tradeoffs = report.get("tradeoffs") or []
        citations = report.get("citations") or []

        has_tradeoffs = len(tradeoffs) > 0 or any(
            bool(a.get("risks") or a.get("weaknesses")) for a in approaches if isinstance(a, dict)
        )

        citation_density = len(citations) / max(1, len(approaches))
        grounding = min(1.0, round(len(citations) / max(1, len(approaches) * 2), 2))

        if grounding >= 0.75 and has_tradeoffs:
            rating = "HIGH"
        elif grounding >= 0.4:
            rating = "MODERATE"
        else:
            rating = "LOW"

        return DecisionQualityReport(
            grounding_score=grounding,
            has_tradeoffs=has_tradeoffs,
            citation_density=round(citation_density, 2),
            validity_rating=rating,
        )
