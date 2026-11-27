import { Type, type Schema } from "@google/genai";
import type {
  AssessmentResult,
  ExtractedConcept,
  KnowledgeBundle,
  QuestionEvaluation,
  QuestionType,
  QuizQuestion,
  QuizSession,
  QuizSubmissionAnswer,
  UnifiedKnowledgeModel,
} from "./types.ts";
import { geminiService } from "./services/gemini.ts";
import { storage } from "./services/storage.ts";
import { AgentExecutionTracker, newId, utcNow } from "./base.ts";

interface RawQuestion {
  question_type: QuestionType;
  concept_name: string;
  prompt: string;
  options: string[];
  correct_option_index?: number | null;
  expected_answer_rubric: string;
  source_doc_name: string;
  source_page: number;
}

interface QuizLLMOutput {
  questions: RawQuestion[];
}

interface RawEval {
  question_id: string;
  score_0_to_100: number;
  is_correct: boolean;
  feedback: string;
  misconception_detected?: string | null;
}

interface GradingLLMOutput {
  evaluations: RawEval[];
  revision_recommendations: string[];
  suggested_followup_questions: string[];
}

const QUIZ_SCHEMA: Schema = {
  type: Type.OBJECT,
  properties: {
    questions: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          question_type: { type: Type.STRING, enum: ["mcq", "short_answer", "conceptual"] },
          concept_name: { type: Type.STRING },
          prompt: { type: Type.STRING },
          options: { type: Type.ARRAY, items: { type: Type.STRING } },
          correct_option_index: { type: Type.INTEGER },
          expected_answer_rubric: { type: Type.STRING },
          source_doc_name: { type: Type.STRING },
          source_page: { type: Type.INTEGER },
        },
        required: [
          "question_type",
          "concept_name",
          "prompt",
          "options",
          "expected_answer_rubric",
          "source_doc_name",
          "source_page",
        ],
      },
    },
  },
  required: ["questions"],
};

const GRADING_SCHEMA: Schema = {
  type: Type.OBJECT,
  properties: {
    evaluations: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          question_id: { type: Type.STRING },
          score_0_to_100: { type: Type.NUMBER },
          is_correct: { type: Type.BOOLEAN },
          feedback: { type: Type.STRING },
          misconception_detected: { type: Type.STRING },
        },
        required: ["question_id", "score_0_to_100", "is_correct", "feedback"],
      },
    },
    revision_recommendations: { type: Type.ARRAY, items: { type: Type.STRING } },
    suggested_followup_questions: { type: Type.ARRAY, items: { type: Type.STRING } },
  },
  required: ["evaluations", "revision_recommendations", "suggested_followup_questions"],
};

export class KnowledgeAssessmentAgent {
  static readonly AGENT_ID = "learning_cognitive_support" as const;

  async generateQuiz(
    projectId: string,
    topic?: string | null,
    numQuestions = 6
  ): Promise<QuizSession> {
    const tracker = new AgentExecutionTracker(projectId);
    const t0 = tracker.start(
      KnowledgeAssessmentAgent.AGENT_ID,
      `Generating ${numQuestions} adaptive assessment questions from Unified Knowledge Model`
    );

    try {
      const ukm = storage.get<UnifiedKnowledgeModel>("unified_knowledge_models", projectId);
      const bundle = !ukm ? storage.get<KnowledgeBundle>("knowledge_bundles", projectId) : null;
      const allConcepts: ExtractedConcept[] = ukm?.concepts || bundle?.concepts || [];
      if (allConcepts.length === 0) {
        throw new Error(
          "Run the multi-agent intelligence pipeline before generating an assessment."
        );
      }

      let concepts: ExtractedConcept[] = allConcepts.filter(
        (c) => !topic || c.topic.toLowerCase() === topic.toLowerCase()
      );
      if (concepts.length === 0) concepts = allConcepts;

      const conceptByName = new Map(concepts.map((c) => [c.name.toLowerCase(), c]));
      const context = concepts
        .slice(0, 25)
        .map((c) => {
          const cit = c.citations[0];
          return `- ${c.name} (${c.topic}): ${c.definition} | Facts: ${c.key_facts
            .slice(0, 3)
            .join("; ")} | Source: ${cit?.doc_name || "Doc"} p.${cit?.page_number || 1}`;
        })
        .join("\n");

      const prompt =
        `Generate exactly ${numQuestions} assessment questions mixing 'mcq' (4 options), 'short_answer', and 'conceptual'. ` +
        "Every question must test real understanding of the concepts below and include source_doc_name and source_page.\n\n" +
        `CONCEPTS:\n${context}`;

      const llmOut = await geminiService.generateStructured<QuizLLMOutput>({
        systemInstruction:
          "You are the KNOWLYTIX Knowledge Assessment Agent. Create rigorous, unambiguous questions grounded strictly in the extracted knowledge. Avoid trivial recall.",
        prompt,
        responseSchema: QUIZ_SCHEMA,
      });

      const questions: QuizQuestion[] = (llmOut.questions || [])
        .slice(0, numQuestions)
        .map((rq) => {
          const matched = conceptByName.get(rq.concept_name.trim().toLowerCase());
          return {
            id: newId("q"),
            question_type: rq.question_type,
            concept_id: matched?.id || "unknown",
            concept_name: matched?.name || rq.concept_name,
            prompt: rq.prompt,
            options: rq.question_type === "mcq" ? rq.options || [] : [],
            correct_option_index:
              rq.question_type === "mcq" ? rq.correct_option_index ?? 0 : null,
            expected_answer_rubric: rq.expected_answer_rubric,
            source_doc_name: rq.source_doc_name,
            source_page: Math.max(1, rq.source_page || 1),
          };
        });

      const session: QuizSession = {
        id: newId("quiz"),
        project_id: projectId,
        topic: topic || null,
        questions,
        created_at: utcNow(),
      };

      storage.upsert("quizzes", session.id, session, projectId);
      tracker.complete(
        KnowledgeAssessmentAgent.AGENT_ID,
        t0,
        `Generated ${questions.length} assessment questions`,
        { quiz_id: session.id, question_count: questions.length }
      );
      return session;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      tracker.fail(KnowledgeAssessmentAgent.AGENT_ID, t0, msg);
      throw err;
    }
  }

  async evaluateSubmission(
    projectId: string,
    quizId: string,
    answers: QuizSubmissionAnswer[]
  ): Promise<AssessmentResult> {
    const tracker = new AgentExecutionTracker(projectId);
    const t0 = tracker.start(
      KnowledgeAssessmentAgent.AGENT_ID,
      "Evaluating answers & detecting concept-level knowledge gaps"
    );

    try {
      const quiz = storage.get<QuizSession>("quizzes", quizId);
      if (!quiz) {
        throw new Error("Quiz session not found.");
      }

      const answerMap = new Map(answers.map((a) => [a.question_id, a.user_answer]));
      const itemsForGrading = quiz.questions.map((q) => {
        const userAns = answerMap.get(q.id) || "";
        return (
          `QUESTION_ID: ${q.id}\nTYPE: ${q.question_type}\nCONCEPT: ${q.concept_name}\n` +
          `PROMPT: ${q.prompt}\nOPTIONS: ${JSON.stringify(q.options)}\n` +
          `CORRECT_OPT_INDEX: ${q.correct_option_index ?? "N/A"}\n` +
          `RUBRIC: ${q.expected_answer_rubric}\nUSER_ANSWER: ${userAns}`
        );
      });

      const llmOut = await geminiService.generateStructured<GradingLLMOutput>({
        systemInstruction:
          "You are the KNOWLYTIX Knowledge Assessment Agent. Grade each answer fairly (0-100) against the rubric. " +
          "Identify concrete misconceptions if the user answered incorrectly or partially. " +
          "Provide targeted revision recommendations and follow-up self-test questions.",
        prompt: itemsForGrading.join("\n\n---\n\n"),
        responseSchema: GRADING_SCHEMA,
      });

      const qById = new Map(quiz.questions.map((q) => [q.id, q]));
      const evals: QuestionEvaluation[] = [];
      const conceptScores = new Map<string, number[]>();
      const misconceptions: string[] = [];

      for (const ev of llmOut.evaluations || []) {
        const q = qById.get(ev.question_id);
        if (!q) continue;
        const score = Math.max(0, Math.min(100, Number(ev.score_0_to_100) || 0));
        const misconception = ev.misconception_detected?.trim() || null;

        evals.push({
          question_id: ev.question_id,
          concept_name: q.concept_name,
          score_0_to_100: score,
          is_correct: Boolean(ev.is_correct),
          feedback: ev.feedback,
          misconception_detected: misconception,
        });

        const bucket = conceptScores.get(q.concept_name) || [];
        bucket.push(score);
        conceptScores.set(q.concept_name, bucket);
        if (misconception) {
          misconceptions.push(`${q.concept_name}: ${misconception}`);
        }
      }

      const conceptMastery: Record<string, number> = {};
      for (const [cname, vals] of conceptScores.entries()) {
        conceptMastery[cname] =
          Math.round((vals.reduce((a, b) => a + b, 0) / vals.length) * 10) / 10;
      }

      const weak = Object.entries(conceptMastery)
        .filter(([, s]) => s < 65)
        .map(([c]) => c);
      const strong = Object.entries(conceptMastery)
        .filter(([, s]) => s >= 75)
        .map(([c]) => c);
      const overall =
        evals.length > 0
          ? Math.round(
              (evals.reduce((acc, e) => acc + e.score_0_to_100, 0) / evals.length) * 10
            ) / 10
          : 0;

      const result: AssessmentResult = {
        id: newId("res"),
        project_id: projectId,
        quiz_id: quizId,
        overall_score: overall,
        question_evaluations: evals,
        concept_mastery: conceptMastery,
        weak_concepts: weak,
        strong_concepts: strong,
        frequently_misunderstood: misconceptions,
        revision_recommendations: llmOut.revision_recommendations || [],
        suggested_followup_questions: llmOut.suggested_followup_questions || [],
        submitted_at: utcNow(),
      };

      storage.upsert("assessments", result.id, result, projectId);
      tracker.complete(
        KnowledgeAssessmentAgent.AGENT_ID,
        t0,
        `Graded quiz: ${overall}% overall (${weak.length} weak concepts flagged)`,
        { overall_score: overall, weak_concepts: weak, strong_concepts: strong }
      );
      return result;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      tracker.fail(KnowledgeAssessmentAgent.AGENT_ID, t0, msg);
      throw err;
    }
  }
}

export const assessmentAgent = new KnowledgeAssessmentAgent();
