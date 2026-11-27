import { Type, type Schema } from "@google/genai";
import type {
  DocumentChunk,
  DocumentRecord,
  EpistemicStatus,
  KnowledgeBundle,
  PaperComparisonRow,
  ResearchInsightItem,
  ResearchIntelligenceReport,
  SourceCitation,
} from "./types.ts";
import { geminiService } from "./services/gemini.ts";
import { storage } from "./services/storage.ts";
import { AgentExecutionTracker, buildComponentContract, utcNow } from "./base.ts";

interface RawCit {
  doc_name: string;
  page_number: number;
  passage: string;
}

interface RawPaperRow {
  doc_name: string;
  research_objective: string;
  methodology: string;
  main_findings: string[];
  limitations: string[];
  citations: RawCit[];
}

interface RawInsight {
  title: string;
  description: string;
  epistemic_status: EpistemicStatus;
  citations: RawCit[];
}

interface ResearchLLMOutput {
  comparison_matrix: RawPaperRow[];
  common_findings: RawInsight[];
  contradictory_findings: RawInsight[];
  research_trends: RawInsight[];
  research_gaps: RawInsight[];
  future_directions: RawInsight[];
  missing_information: string[];
  limitations_summary: string[];
}

const CIT_SCHEMA: Schema = {
  type: Type.OBJECT,
  properties: {
    doc_name: { type: Type.STRING },
    page_number: { type: Type.INTEGER },
    passage: { type: Type.STRING },
  },
  required: ["doc_name", "page_number", "passage"],
};

const INSIGHT_SCHEMA: Schema = {
  type: Type.OBJECT,
  properties: {
    title: { type: Type.STRING },
    description: { type: Type.STRING },
    epistemic_status: { type: Type.STRING, enum: ["evidence_supported", "ai_hypothesis"] },
    citations: { type: Type.ARRAY, items: CIT_SCHEMA },
  },
  required: ["title", "description", "epistemic_status", "citations"],
};

const RESEARCH_SCHEMA: Schema = {
  type: Type.OBJECT,
  properties: {
    comparison_matrix: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          doc_name: { type: Type.STRING },
          research_objective: { type: Type.STRING },
          methodology: { type: Type.STRING },
          main_findings: { type: Type.ARRAY, items: { type: Type.STRING } },
          limitations: { type: Type.ARRAY, items: { type: Type.STRING } },
          citations: { type: Type.ARRAY, items: CIT_SCHEMA },
        },
        required: [
          "doc_name",
          "research_objective",
          "methodology",
          "main_findings",
          "limitations",
          "citations",
        ],
      },
    },
    common_findings: { type: Type.ARRAY, items: INSIGHT_SCHEMA },
    contradictory_findings: { type: Type.ARRAY, items: INSIGHT_SCHEMA },
    research_trends: { type: Type.ARRAY, items: INSIGHT_SCHEMA },
    research_gaps: { type: Type.ARRAY, items: INSIGHT_SCHEMA },
    future_directions: { type: Type.ARRAY, items: INSIGHT_SCHEMA },
    missing_information: { type: Type.ARRAY, items: { type: Type.STRING } },
    limitations_summary: { type: Type.ARRAY, items: { type: Type.STRING } },
  },
  required: [
    "comparison_matrix",
    "common_findings",
    "contradictory_findings",
    "research_trends",
    "research_gaps",
    "future_directions",
    "missing_information",
    "limitations_summary",
  ],
};

export class ResearchIntelligenceAgent {
  static readonly AGENT_ID = "evidence_gap_analysis" as const;

  async run(projectId: string, docIds?: string[] | null): Promise<ResearchIntelligenceReport> {
    const tracker = new AgentExecutionTracker(projectId);
    const t0 = tracker.start(
      ResearchIntelligenceAgent.AGENT_ID,
      "Evaluating supporting evidence, conflicting findings, limitations & research gaps"
    );

    try {
      const processedDocs = storage
        .listByProject<DocumentRecord>("documents", projectId)
        .filter((d) => d.status === "processed");

      if (processedDocs.length === 0) {
        throw new Error("No processed documents found for research synthesis.");
      }

      const selected =
        docIds && docIds.length > 0
          ? processedDocs.filter((d) => docIds.includes(d.id))
          : processedDocs;

      if (selected.length === 0) {
        throw new Error("Selected documents were not found.");
      }

      const selectedIds = selected.map((d) => d.id);
      const docIdByName = new Map(selected.map((d) => [d.filename, d.id]));

      const allChunks = storage
        .listByProject<DocumentChunk>("chunks", projectId)
        .filter((c) => selectedIds.includes(c.doc_id));

      const perDoc = new Map<string, DocumentChunk[]>();
      for (const d of selected) perDoc.set(d.id, []);
      for (const ch of allChunks) {
        perDoc.get(ch.doc_id)?.push(ch);
      }

      const bundle = storage.get<KnowledgeBundle>("knowledge_bundles", projectId);
      const synthFindings = (bundle?.findings || [])
        .slice(0, 20)
        .map((f) => `- [${f.category}] ${f.claim} (${f.citation.doc_name} p.${f.citation.page_number})`)
        .join("\n");

      const digestParts: string[] = [];
      if (synthFindings) {
        digestParts.push(`=== SYNTHESIS AGENT FINDINGS ===\n${synthFindings}`);
      }
      for (const d of selected) {
        const dChunks = (perDoc.get(d.id) || []).sort((a, b) =>
          a.page_number !== b.page_number
            ? a.page_number - b.page_number
            : a.chunk_index - b.chunk_index
        );
        const sampled = dChunks.slice(0, 6);
        digestParts.push(`=== DOCUMENT: ${d.filename} (Pages: ${d.page_count}) ===`);
        for (const sc of sampled) {
          digestParts.push(
            `[Page ${sc.page_number} | ${sc.section_title}]\n${sc.content.slice(0, 950)}`
          );
        }
      }

      const systemInstruction =
        "You are the KNOWLYTIX Evidence & Gap Analysis Agent. Evaluate supporting evidence, conflicting findings, " +
        "missing information, and research limitations across the synthesized findings and document excerpts. " +
        "STRICT EPISTEMIC RULES:\n" +
        "1. Never invent scientific conclusions, metrics, or citations.\n" +
        "2. For comparison_matrix, common_findings, contradictory_findings, and research_trends, " +
        "cite exact doc_name, page_number, and passage, and mark epistemic_status='evidence_supported'.\n" +
        "3. For research_gaps and future_directions, distinguish established findings/limitations ('evidence_supported' with citation) " +
        "from open analytical hypotheses ('ai_hypothesis').\n" +
        "4. Populate missing_information and limitations_summary explicitly.";

      const llmOut = await geminiService.generateStructured<ResearchLLMOutput>({
        systemInstruction,
        prompt: digestParts.join("\n\n"),
        responseSchema: RESEARCH_SCHEMA,
      });

      const mapCits = (rawCits: RawCit[]): SourceCitation[] =>
        (rawCits || []).map((rc) => ({
          doc_id: docIdByName.get(rc.doc_name) || "unknown",
          doc_name: rc.doc_name,
          page_number: Math.max(1, rc.page_number || 1),
          passage: (rc.passage || "").slice(0, 400),
        }));

      const mapInsights = (items: RawInsight[]): ResearchInsightItem[] =>
        (items || []).map((i) => ({
          title: i.title,
          description: i.description,
          epistemic_status: i.epistemic_status || "evidence_supported",
          citations: mapCits(i.citations),
        }));

      const comparisonMatrix: PaperComparisonRow[] = (llmOut.comparison_matrix || []).map((r) => ({
        doc_id: docIdByName.get(r.doc_name) || "unknown",
        doc_name: r.doc_name,
        research_objective: r.research_objective,
        methodology: r.methodology,
        main_findings: r.main_findings || [],
        limitations: r.limitations || [],
        citations: mapCits(r.citations),
      }));

      const commonFindings = mapInsights(llmOut.common_findings);
      const contradictions = mapInsights(llmOut.contradictory_findings);
      const researchGaps = mapInsights(llmOut.research_gaps);
      const sourceRefs = [
        ...comparisonMatrix.flatMap((r) => r.citations),
        ...commonFindings.flatMap((c) => c.citations),
        ...contradictions.flatMap((c) => c.citations),
      ];
      const contract = buildComponentContract({
        componentId: ResearchIntelligenceAgent.AGENT_ID,
        projectId,
        documentIds: selectedIds,
        sourceReferences: sourceRefs,
        outputVersion: tracker.nextOutputVersion(ResearchIntelligenceAgent.AGENT_ID),
        validationStatus: comparisonMatrix.length > 0 ? "valid" : "warning",
      });

      const report: ResearchIntelligenceReport = {
        project_id: projectId,
        selected_doc_ids: selectedIds,
        comparison_matrix: comparisonMatrix,
        common_findings: commonFindings,
        contradictory_findings: contradictions,
        research_trends: mapInsights(llmOut.research_trends),
        research_gaps: researchGaps,
        future_directions: mapInsights(llmOut.future_directions),
        missing_information: llmOut.missing_information || [],
        limitations_summary: llmOut.limitations_summary || [],
        generated_at: utcNow(),
        contract,
      };

      storage.upsert("research_reports", projectId, report, projectId);
      tracker.complete(
        ResearchIntelligenceAgent.AGENT_ID,
        t0,
        `Evaluated ${comparisonMatrix.length} sources, ${contradictions.length} conflicts, ${researchGaps.length} gaps`,
        {
          papers_compared: comparisonMatrix.length,
          common_findings: commonFindings.length,
          contradictions: contradictions.length,
          gaps: researchGaps.length,
          missing_information: report.missing_information?.length || 0,
        },
        contract
      );
      return report;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      tracker.fail(ResearchIntelligenceAgent.AGENT_ID, t0, msg);
      throw err;
    }
  }
}

export const researchAgent = new ResearchIntelligenceAgent();
