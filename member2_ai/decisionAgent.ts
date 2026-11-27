import { Type, type Schema } from "@google/genai";
import type {
  DecisionAnalysis,
  DocumentRecord,
  SourceCitation,
  UnifiedKnowledgeModel,
} from "./types.ts";
import { geminiService } from "./services/gemini.ts";
import { storage } from "./services/storage.ts";
import { vectorStore } from "./services/vectorStore.ts";
import { AgentExecutionTracker, buildComponentContract, newId, utcNow } from "./base.ts";

interface RawCitation {
  doc_name: string;
  page_number: number;
  passage: string;
}

interface DecisionLLMOutput {
  available_evidence: { summary: string; citations: RawCitation[] }[];
  possible_options: {
    option_title: string;
    summary: string;
    advantages: string[];
    limitations: string[];
    supporting_citations: RawCitation[];
  }[];
  confidence_and_uncertainty: {
    confidence_level: "high" | "moderate" | "low";
    supported_facts: string[];
    uncertainties: string[];
    missing_information: string[];
  };
  recommendation: {
    summary: string;
    rationale: string;
    citations: RawCitation[];
  };
  unresolved_questions: string[];
  opportunities: string[];
}

const CITATION_SCHEMA: Schema = {
  type: Type.OBJECT,
  properties: {
    doc_name: { type: Type.STRING },
    page_number: { type: Type.INTEGER },
    passage: { type: Type.STRING },
  },
  required: ["doc_name", "page_number", "passage"],
};

const DECISION_SCHEMA: Schema = {
  type: Type.OBJECT,
  properties: {
    available_evidence: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          summary: { type: Type.STRING },
          citations: { type: Type.ARRAY, items: CITATION_SCHEMA },
        },
        required: ["summary", "citations"],
      },
    },
    possible_options: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          option_title: { type: Type.STRING },
          summary: { type: Type.STRING },
          advantages: { type: Type.ARRAY, items: { type: Type.STRING } },
          limitations: { type: Type.ARRAY, items: { type: Type.STRING } },
          supporting_citations: { type: Type.ARRAY, items: CITATION_SCHEMA },
        },
        required: [
          "option_title",
          "summary",
          "advantages",
          "limitations",
          "supporting_citations",
        ],
      },
    },
    confidence_and_uncertainty: {
      type: Type.OBJECT,
      properties: {
        confidence_level: { type: Type.STRING, enum: ["high", "moderate", "low"] },
        supported_facts: { type: Type.ARRAY, items: { type: Type.STRING } },
        uncertainties: { type: Type.ARRAY, items: { type: Type.STRING } },
        missing_information: { type: Type.ARRAY, items: { type: Type.STRING } },
      },
      required: [
        "confidence_level",
        "supported_facts",
        "uncertainties",
        "missing_information",
      ],
    },
    recommendation: {
      type: Type.OBJECT,
      properties: {
        summary: { type: Type.STRING },
        rationale: { type: Type.STRING },
        citations: { type: Type.ARRAY, items: CITATION_SCHEMA },
      },
      required: ["summary", "rationale", "citations"],
    },
    unresolved_questions: { type: Type.ARRAY, items: { type: Type.STRING } },
    opportunities: { type: Type.ARRAY, items: { type: Type.STRING } },
  },
  required: [
    "available_evidence",
    "possible_options",
    "confidence_and_uncertainty",
    "recommendation",
    "unresolved_questions",
    "opportunities",
  ],
};

export class DecisionSupportAgent {
  static readonly AGENT_ID = "decision_agent" as const;

  async analyze(projectId: string, decisionContext?: string): Promise<DecisionAnalysis> {
    const tracker = new AgentExecutionTracker(projectId);
    const isCustomQuery = Boolean(decisionContext && decisionContext.trim().length > 0);
    const contextQuestion =
      (decisionContext || "").trim() ||
      "Based on the Unified Knowledge Model, what are the highest-impact strategic options, trade-offs, uncertainties, and recommended actions?";

    const t0 = tracker.start(
      DecisionSupportAgent.AGENT_ID,
      `Analyzing Unified Knowledge Model evidence for decision support: ${contextQuestion.slice(0, 68)}`
    );

    try {
      const ukm = storage.get<UnifiedKnowledgeModel>("unified_knowledge_models", projectId);
      const docs = storage
        .listByProject<DocumentRecord>("documents", projectId)
        .filter((d) => d.status === "processed");

      if (docs.length === 0) {
        throw new Error("No processed documents available for Decision Agent.");
      }
      if (!ukm && !isCustomQuery) {
        throw new Error("Unified Knowledge Model is required before running Decision Agent.");
      }

      const docIdByName = new Map(docs.map((d) => [d.filename, d.id]));

      // Only perform vector lookup when user asks a custom ad-hoc decision question
      let retrievedText = "";
      if (isCustomQuery) {
        try {
          const retrieved = await vectorStore.search(projectId, contextQuestion, 6);
          retrievedText = retrieved
            .map(
              (r) =>
                `[DOC: ${r.doc_name} | PAGE: ${r.page_number} | SECTION: ${r.section_title}]\n${r.content}`
            )
            .join("\n\n");
        } catch {
          retrievedText = "";
        }
      }

      const conceptsCtx = (ukm?.concepts || [])
        .slice(0, 20)
        .map((c) => {
          const cit = c.citations[0];
          return `- ${c.name} [${c.importance}, conf=${c.confidence_level}]: ${c.definition} (${
            cit ? `${cit.doc_name} p.${cit.page_number}` : "no citation"
          })`;
        })
        .join("\n");

      const findingsCtx = (ukm?.findings || [])
        .slice(0, 18)
        .map(
          (f) =>
            `- [${f.category}] ${f.claim} (${f.citation.doc_name} p.${f.citation.page_number} | "${f.citation.passage.slice(
              0,
              140
            )}")`
        )
        .join("\n");

      const conflictsCtx = (ukm?.contradictions || [])
        .slice(0, 6)
        .map((c) => `- CONFLICT: ${c.title} — ${c.description}`)
        .join("\n");

      const gapsCtx = [
        ...(ukm?.missing_information || []).slice(0, 6),
        ...(ukm?.limitations || []).slice(0, 6),
      ]
        .map((g) => `- ${g}`)
        .join("\n");

      const coverageNotice = ukm
        ? `Unified Knowledge Model v${ukm.contract.output_version} | Coverage: ${
            ukm.confidence_and_uncertainty.coverage_pct
          }% | Overall Model Confidence: ${
            ukm.confidence_and_uncertainty.overall_confidence
          } | Uncertainties: ${
            ukm.confidence_and_uncertainty.uncertainties.join("; ") || "None"
          }`
        : "Evaluating uploaded corpus.";

      const systemInstruction =
        "You are the KNOWLYTIX Decision Agent. Consume the Unified Knowledge Model to generate actionable insights, " +
        "compare options with advantages & limitations, evaluate evidence & uncertainty, and recommend actions backed by exact source citations. " +
        "NEVER present unsupported assumptions as facts. Cite exact doc_name, page_number, and short verbatim passages.";

      const prompt =
        `DECISION CONTEXT:\n${contextQuestion}\n\n` +
        `UNIFIED KNOWLEDGE MODEL STATUS:\n${coverageNotice}\n\n` +
        `VALIDATED CONCEPTS:\n${conceptsCtx || "None"}\n\n` +
        `EVIDENCE FINDINGS:\n${findingsCtx || "None"}\n\n` +
        `CONTRADICTIONS IDENTIFIED:\n${conflictsCtx || "None"}\n\n` +
        `LIMITATIONS & MISSING INFORMATION:\n${gapsCtx || "None"}\n\n` +
        (retrievedText ? `TARGETED PASSAGES FOR QUERY:\n${retrievedText}\n\n` : "");

      const llmOut = await geminiService.generateStructured<DecisionLLMOutput>({
        systemInstruction,
        prompt,
        responseSchema: DECISION_SCHEMA,
      });

      const mapCits = (cits: RawCitation[] = []): SourceCitation[] =>
        cits.map((rc) => ({
          doc_id: docIdByName.get(rc.doc_name) || "unknown",
          doc_name: rc.doc_name,
          page_number: Math.max(1, rc.page_number || 1),
          passage: (rc.passage || "").slice(0, 380),
        }));

      const availableEvidence = (llmOut.available_evidence || []).map((ev) => ({
        summary: ev.summary,
        citations: mapCits(ev.citations),
      }));
      const possibleOptions = (llmOut.possible_options || []).map((opt) => ({
        option_title: opt.option_title,
        summary: opt.summary,
        advantages: opt.advantages || [],
        limitations: opt.limitations || [],
        supporting_citations: mapCits(opt.supporting_citations),
      }));
      const recommendation = {
        summary: llmOut.recommendation?.summary || "",
        rationale: llmOut.recommendation?.rationale || "",
        citations: mapCits(llmOut.recommendation?.citations),
      };

      const sourceRefs = [
        ...availableEvidence.flatMap((e) => e.citations),
        ...possibleOptions.flatMap((o) => o.supporting_citations),
        ...recommendation.citations,
      ];

      const contract = buildComponentContract({
        componentId: DecisionSupportAgent.AGENT_ID,
        projectId,
        documentIds: ukm?.document_ids || docs.map((d) => d.id),
        sourceReferences: sourceRefs,
        outputVersion: tracker.nextOutputVersion(DecisionSupportAgent.AGENT_ID),
        validationStatus: sourceRefs.length > 0 ? "valid" : "warning",
      });

      const analysis: DecisionAnalysis = {
        id: newId("dec"),
        project_id: projectId,
        decision_context: contextQuestion,
        available_evidence: availableEvidence,
        possible_options: possibleOptions,
        confidence_and_uncertainty: {
          confidence_level: llmOut.confidence_and_uncertainty?.confidence_level || "moderate",
          supported_facts: llmOut.confidence_and_uncertainty?.supported_facts || [],
          uncertainties: llmOut.confidence_and_uncertainty?.uncertainties || [],
          missing_information: llmOut.confidence_and_uncertainty?.missing_information || [],
        },
        recommendation,
        unresolved_questions: llmOut.unresolved_questions || [],
        opportunities: llmOut.opportunities || [],
        created_at: utcNow(),
        contract,
      };

      storage.upsert("decisions", analysis.id, analysis, projectId);
      tracker.complete(
        DecisionSupportAgent.AGENT_ID,
        t0,
        `Generated decision analysis (${analysis.possible_options.length} options, confidence: ${analysis.confidence_and_uncertainty.confidence_level})`,
        {
          decision_id: analysis.id,
          options: analysis.possible_options.length,
          confidence: analysis.confidence_and_uncertainty.confidence_level,
          ukm_version: ukm?.contract.output_version ?? 0,
        },
        contract
      );
      return analysis;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      tracker.fail(DecisionSupportAgent.AGENT_ID, t0, msg);
      throw err;
    }
  }
}

export const decisionAgent = new DecisionSupportAgent();
