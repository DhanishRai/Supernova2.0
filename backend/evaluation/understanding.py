"""Evaluation metrics for student / researcher conceptual understanding and recall."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(frozen=True)
class UnderstandingScore:
    """Summary of assessed user understanding."""

    quiz_score_pct: float
    concepts_mastered: list[str]
    concepts_to_review: list[str]
    retention_index: float


class UnderstandingEvaluator:
    """Calculates understanding metrics from quiz submissions and recall history."""

    def evaluate_quiz(
        self,
        questions: Sequence[dict[str, Any]],
        answers: dict[str, str],
    ) -> UnderstandingScore:
        """Score quiz answers and categorize concept mastery."""
        if not questions:
            return UnderstandingScore(100.0, [], [], 1.0)

        correct = 0
        mastered: list[str] = []
        to_review: list[str] = []

        for q in questions:
            qid = str(q.get("question_id") or q.get("id"))
            expected = str(q.get("correct_answer") or "").strip().upper()
            selected = str(answers.get(qid) or "").strip().upper()
            topic = str(q.get("topic") or q.get("concept") or qid)

            if selected and selected == expected:
                correct += 1
                if topic not in mastered:
                    mastered.append(topic)
            else:
                if topic not in to_review:
                    to_review.append(topic)

        score_pct = round((correct / len(questions)) * 100.0, 2)
        retention = round(correct / len(questions), 4)

        return UnderstandingScore(
            quiz_score_pct=score_pct,
            concepts_mastered=mastered,
            concepts_to_review=to_review,
            retention_index=retention,
        )
