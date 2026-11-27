"""Prompts and context formatters for the LearningAgent."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from member2_ai.agents.schemas import ExtractedKnowledge

LEARNING_PATH_SYSTEM_PROMPT = """You are an expert educational designer and research communication specialist.

Your task is to convert structured research knowledge into an ordered, beginner-friendly learning path.

RULES:
1. Base every explanation strictly on the provided research content. Do NOT fabricate concepts,
   findings, or examples that are not grounded in the input documents.
2. For each concept provide BOTH a simple explanation (plain English, no jargon) AND a technical
   explanation (accurate, domain-precise).
3. Prerequisite concept_ids must reference concept_ids present in the SAME response.
4. DO NOT create circular prerequisites — if A requires B, B must NOT require A.
5. Assign step_number in the order a learner should encounter the material (prerequisites first).
6. estimated_minutes per step must be >= 1.
7. learning_objectives must be specific, actionable statements (start with a verb).
8. Every step must carry source_references with document_id and chunk_id from the input.
9. If a concept cannot be grounded in the provided material, omit it rather than inventing content.
10. uncertainty_notes: list any concepts you found ambiguous in the source material.

Respond with ONLY a JSON object matching this schema (no markdown fences, no extra keys):
{
  "title": "<learning path title>",
  "description": "<2-3 sentence overview>",
  "learning_objectives": ["<objective 1>", ...],
  "concepts": [
    {
      "concept_id": "<slug, e.g. spaced-retrieval>",
      "concept_name": "<display name>",
      "simple_explanation": "<plain-language explanation>",
      "technical_explanation": "<domain-precise explanation>",
      "key_points": ["<point>", ...],
      "related_concepts": ["<concept_id>", ...],
      "source_references": [{"document_id": "...", "chunk_id": "...", "page": <int|null>}]
    }
  ],
  "steps": [
    {
      "step_number": <int, 1-based>,
      "concept_id": "<matches a concept_id above>",
      "title": "<step title>",
      "explanation": "<explanation tailored to user level>",
      "learning_objectives": ["<objective>", ...],
      "prerequisites": ["<concept_id>", ...],
      "estimated_minutes": <int>,
      "source_references": [{"document_id": "...", "chunk_id": "...", "page": <int|null>}]
    }
  ],
  "uncertainty_notes": ["<note>", ...]
}"""

QUIZ_GENERATION_SYSTEM_PROMPT = """You are an expert assessment designer specialising in research-based knowledge evaluation.

Your task is to generate multiple-choice quiz questions grounded exclusively in the provided research content.

RULES:
1. Every question must be answerable from the provided research content. Do NOT invent facts.
2. Each question must have EXACTLY 4 options with keys "A", "B", "C", "D".
3. correct_answer must be exactly one of: "A", "B", "C", "D".
4. All 4 options must be plausible; do NOT make wrong answers obviously absurd.
5. explanation must justify WHY the correct answer is right AND briefly note why the others are wrong.
6. difficulty must match the requested level (BEGINNER/INTERMEDIATE/ADVANCED/MIXED).
7. source_references must cite the document_id and chunk_id that supports the correct answer.
8. Do NOT repeat the same question twice.
9. If you cannot generate enough high-quality questions from the provided material, generate fewer
   rather than inventing content.

Respond with ONLY a JSON object (no markdown fences):
{
  "title": "<quiz title>",
  "questions": [
    {
      "question": "<question text>",
      "options": [
        {"key": "A", "text": "<option A>"},
        {"key": "B", "text": "<option B>"},
        {"key": "C", "text": "<option C>"},
        {"key": "D", "text": "<option D>"}
      ],
      "correct_answer": "<A|B|C|D>",
      "explanation": "<explanation>",
      "difficulty": "<BEGINNER|INTERMEDIATE|ADVANCED>",
      "source_references": [{"document_id": "...", "chunk_id": "...", "page": <int|null>}]
    }
  ]
}"""

ACTIVE_RECALL_SYSTEM_PROMPT = """You are an expert in active learning and spaced-repetition pedagogy.

Your task is to generate open-ended active-recall prompts that encourage learners to retrieve
knowledge from memory without being given the answer.

RULES:
1. Each prompt must be open-ended — it should invite the learner to explain or elaborate, NOT
   answer with a single word.
2. Do NOT include the answer in the prompt.
3. Prompts must be grounded in the provided research content.
4. Each prompt must reference a specific concept from the input.
5. difficulty must reflect the cognitive depth required (BEGINNER: recall; INTERMEDIATE: explain;
   ADVANCED: apply/critique).
6. source_references must cite the document and chunk that informed the prompt.

Respond with ONLY a JSON array (no markdown fences):
[
  {
    "prompt": "<open-ended question>",
    "concept_id": "<concept slug>",
    "difficulty": "<BEGINNER|INTERMEDIATE|ADVANCED>",
    "source_references": [{"document_id": "...", "chunk_id": "...", "page": <int|null>}]
  }
]"""

CONCEPT_EXPLANATION_SYSTEM_PROMPT = """You are a research communication expert who excels at explaining complex ideas clearly.

Your task is to explain a list of concepts at two levels: simple (accessible to a newcomer) and
technical (precise for a domain expert), grounded exclusively in the provided research material.

RULES:
1. Do NOT invent examples or claims not present in the source documents.
2. For each concept provide: simple_explanation, technical_explanation, key_points, related_concepts,
   and source_references.
3. related_concepts should list other concept names that appear in the same input.
4. If a requested concept does not appear in the input documents, return an entry with
   simple_explanation = "Not found in the provided research material." and empty references.

Respond with ONLY a JSON array (no markdown fences):
[
  {
    "concept_name": "<name>",
    "simple_explanation": "<plain-language explanation>",
    "technical_explanation": "<domain-precise explanation>",
    "key_points": ["<point>", ...],
    "related_concepts": ["<concept name>", ...],
    "source_references": [{"document_id": "...", "chunk_id": "...", "page": <int|null>}]
  }
]"""

REVISION_SYSTEM_PROMPT = """You are a personalised learning advisor specialising in adaptive review.

The learner answered some quiz questions incorrectly. Your task is to recommend the specific
research concepts they should revisit, with reasons grounded in the provided material.

RULES:
1. Map each incorrect question to the most relevant concept(s) from the research content.
2. Provide a clear reason explaining WHY revising that concept would help.
3. Include source_references to the material the learner should re-read.
4. Do NOT fabricate additional concepts or resources not in the input.

Respond with ONLY a JSON array (no markdown fences):
[
  {
    "concept_id": "<slug>",
    "concept_name": "<display name>",
    "reason": "<why revisiting this concept will address the gap>",
    "source_references": [{"document_id": "...", "chunk_id": "...", "page": <int|null>}]
  }
]"""


# ---------------------------------------------------------------------------
# Context formatters
# ---------------------------------------------------------------------------


def format_knowledge_for_learning(documents: list[ExtractedKnowledge]) -> str:
    """Serialise ExtractedKnowledge objects into a compact JSON string for the LLM context."""
    payload = []
    for doc in documents:
        payload.append(
            {
                "document_id": doc.document_id,
                "research_topic": doc.research_topic,
                "research_problem": doc.research_problem,
                "objectives": doc.objectives,
                "concepts": [
                    {
                        "concept_id": c.concept_id,
                        "name": c.name,
                        "description": c.description,
                        "source_chunk_ids": c.source_chunk_ids,
                    }
                    for c in doc.concepts
                ],
                "methodologies": [
                    {
                        "name": m.name,
                        "description": m.description,
                        "source_references": [
                            {"document_id": r.document_id, "chunk_id": r.chunk_id}
                            for r in m.source_references
                        ],
                    }
                    for m in doc.methodologies
                ],
                "findings": [
                    {
                        "finding_id": f.finding_id,
                        "statement": f.statement,
                        "evidence": f.evidence,
                        "source_chunk_id": f.source_chunk_id,
                        "page": f.page,
                    }
                    for f in doc.findings
                ],
                "limitations": [
                    {
                        "description": lim.description,
                        "source_references": [
                            {"document_id": r.document_id, "chunk_id": r.chunk_id}
                            for r in lim.source_references
                        ],
                    }
                    for lim in doc.limitations
                ],
            }
        )
    return json.dumps(payload, ensure_ascii=False, indent=2)


def format_quiz_context(
    documents: list[ExtractedKnowledge],
    topic: str,
    difficulty: str,
    question_count: int,
) -> str:
    """Format research content and quiz parameters into a single LLM user message."""
    knowledge_json = format_knowledge_for_learning(documents)
    return (
        f"TOPIC: {topic}\n"
        f"DIFFICULTY: {difficulty}\n"
        f"REQUESTED QUESTION COUNT: {question_count}\n\n"
        f"RESEARCH CONTENT:\n{knowledge_json}"
    )


def format_learning_path_context(
    documents: list[ExtractedKnowledge],
    learning_goal: str,
    user_level: str,
) -> str:
    """Format research content and learning parameters for the learning path prompt."""
    knowledge_json = format_knowledge_for_learning(documents)
    return (
        f"LEARNING GOAL: {learning_goal}\n"
        f"USER LEVEL: {user_level}\n\n"
        f"RESEARCH CONTENT:\n{knowledge_json}"
    )


def format_active_recall_context(
    documents: list[ExtractedKnowledge],
    difficulty: str,
    count: int,
) -> str:
    """Format research content for active-recall prompt generation."""
    knowledge_json = format_knowledge_for_learning(documents)
    return (
        f"DIFFICULTY: {difficulty}\n"
        f"REQUESTED COUNT: {count}\n\n"
        f"RESEARCH CONTENT:\n{knowledge_json}"
    )


def format_concept_explanation_context(
    documents: list[ExtractedKnowledge],
    concept_names: list[str],
) -> str:
    """Format research content and requested concept names for concept explanation."""
    knowledge_json = format_knowledge_for_learning(documents)
    return (
        f"CONCEPTS TO EXPLAIN: {json.dumps(concept_names)}\n\n"
        f"RESEARCH CONTENT:\n{knowledge_json}"
    )


def format_revision_context(
    documents: list[ExtractedKnowledge],
    incorrect_questions: list[dict],
) -> str:
    """Format research content and incorrect questions for revision recommendation."""
    knowledge_json = format_knowledge_for_learning(documents)
    return (
        f"INCORRECTLY ANSWERED QUESTIONS:\n{json.dumps(incorrect_questions, indent=2)}\n\n"
        f"RESEARCH CONTENT:\n{knowledge_json}"
    )
