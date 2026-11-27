import { Type, type Schema } from "@google/genai";
import type {
  AssistantResponse,
  ChatSession,
  DocumentRecord,
  KnowledgeGraphData,
  SourceCitation,
  UnifiedKnowledgeModel,
} from "./types.ts";
import { geminiService } from "./services/gemini.ts";
import { storage } from "./services/storage.ts";
import { vectorStore } from "./services/vectorStore.ts";
import { AgentExecutionTracker, newId, utcNow } from "./base.ts";

interface RawCit {
  doc_name: string;
  page_number: number;
  passage: string;
}

interface AssistantLLMOutput {
  answer: string;
  citations: RawCit[];
  related_concepts: string[];
  followup_questions: string[];
  uncertainty_note?: string | null;
  general_knowledge_used?: boolean;
}

const ASSISTANT_SCHEMA: Schema = {
  type: Type.OBJECT,
  properties: {
    answer: { type: Type.STRING },
    citations: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          doc_name: { type: Type.STRING },
          page_number: { type: Type.INTEGER },
          passage: { type: Type.STRING },
        },
        required: ["doc_name", "page_number", "passage"],
      },
    },
    related_concepts: { type: Type.ARRAY, items: { type: Type.STRING } },
    followup_questions: { type: Type.ARRAY, items: { type: Type.STRING } },
    uncertainty_note: { type: Type.STRING },
    general_knowledge_used: { type: Type.BOOLEAN },
  },
  required: ["answer", "citations", "related_concepts", "followup_questions"],
};

const FOLLOWUP_SCHEMA: Schema = {
  type: Type.OBJECT,
  properties: {
    followup_questions: { type: Type.ARRAY, items: { type: Type.STRING } },
    uncertainty_note: { type: Type.STRING },
    general_knowledge_used: { type: Type.BOOLEAN },
  },
  required: ["followup_questions", "general_knowledge_used"],
};

export class ResearchAssistantAgent {
  static readonly AGENT_ID = "ux_orchestrator" as const;

  private ensureSession(projectId: string, sessionId?: string | null, firstQuestion?: string): string {
    if (sessionId) {
      const existing = storage.get<ChatSession>("chat_sessions", sessionId);
      if (existing && existing.project_id === projectId) {
        storage.upsert(
          "chat_sessions",
          existing.id,
          { ...existing, updated_at: utcNow() },
          projectId
        );
        return existing.id;
      }
    }
    const id = newId("chat");
    const now = utcNow();
    const cleanTitle = (firstQuestion || "Research Conversation").trim().slice(0, 56) || "New Conversation";
    const session: ChatSession = {
      id,
      project_id: projectId,
      title: cleanTitle,
      created_at: now,
      updated_at: now,
    };
    storage.upsert("chat_sessions", id, session, projectId);
    return id;
  }

  private buildCoverageNote(projectId: string): string | null {
    const docs = storage.listByProject<DocumentRecord>("documents", projectId);
    if (docs.length === 0) return "No documents uploaded in this project.";
    const failed = docs.filter((d) => d.status === "failed");
    const partial = docs.filter((d) => d.status === "processed" && d.coverage_status === "partial");
    const notes: string[] = [];
    if (failed.length > 0) {
      notes.push(`${failed.length} document(s) failed extraction (${failed.map((d) => d.filename).join(", ")})`);
    }
    if (partial.length > 0) {
      notes.push(
        `${partial.length} document(s) had partial coverage (${partial
          .map((d) => `${d.filename}: ${d.extracted_units}/${d.total_units}`)
          .join(", ")})`
      );
    }
    return notes.length > 0 ? notes.join("; ") + "." : null;
  }

  private buildUnifiedModelContext(projectId: string): string {
    const ukm = storage.get<UnifiedKnowledgeModel>("unified_knowledge_models", projectId);
    if (!ukm) return "Unified Knowledge Model not yet compiled for this project.";
    const topConcepts = ukm.concepts
      .slice(0, 18)
      .map((c) => `- ${c.name} (${c.topic}, ${c.importance}): ${c.cognitive_layers.quick_summary}`)
      .join("\n");
    const topFindings = ukm.findings
      .slice(0, 12)
      .map((f) => `- [${f.category}] ${f.claim} [${f.citation.doc_name}, p.${f.citation.page_number}]`)
      .join("\n");
    const conflicts = ukm.contradictions
      .slice(0, 5)
      .map((c) => `- CONFLICT: ${c.title}: ${c.description}`)
      .join("\n");
    const gaps = ukm.research_gaps
      .slice(0, 5)
      .map((g) => `- GAP: ${g.title}: ${g.description}`)
      .join("\n");
    return (
      `UKM v${ukm.contract.output_version} (Confidence: ${ukm.confidence_and_uncertainty.overall_confidence}, Coverage: ${ukm.confidence_and_uncertainty.coverage_pct}%)\n` +
      `TOPICS: ${ukm.topics.join(", ")}\n` +
      `KEY CONCEPTS:\n${topConcepts || "None"}\n` +
      `VALIDATED FINDINGS:\n${topFindings || "None"}\n` +
      (conflicts ? `CONTRADICTIONS:\n${conflicts}\n` : "") +
      (gaps ? `RESEARCH GAPS:\n${gaps}\n` : "")
    );
  }

  async ask(params: {
    projectId: string;
    question: string;
    sessionId?: string | null;
    mode?: "simple" | "advanced";
    compareDocuments?: boolean;
    allowGeneralKnowledge?: boolean;
    history?: { role: string; content: string }[];
  }): Promise<AssistantResponse> {
    const {
      projectId,
      question,
      sessionId,
      mode = "simple",
      compareDocuments = false,
      allowGeneralKnowledge = true,
      history = [],
    } = params;
    const tracker = new AgentExecutionTracker(projectId);
    const t0 = tracker.start(
      ResearchAssistantAgent.AGENT_ID,
      `Retrieving vector passages & answering query (${mode} mode)`
    );

    try {
      const resolvedSessionId = this.ensureSession(projectId, sessionId, question);
      const retrieved = await vectorStore.search(projectId, question, compareDocuments ? 10 : 7);
      const coverageNote = this.buildCoverageNote(projectId);

      if (retrieved.length === 0 && !allowGeneralKnowledge) {
        throw new Error(
          "No indexed document passages available. Upload documents and run analysis first."
        );
      }

      const graph = storage.get<KnowledgeGraphData>("knowledge_graphs", projectId);
      const nodeByName = new Map<string, string>();
      let graphSummary = "";
      if (graph?.nodes) {
        for (const n of graph.nodes) {
          nodeByName.set(n.label.toLowerCase(), n.id);
        }
        graphSummary = graph.nodes
          .slice(0, 25)
          .map((n) => n.label)
          .join(", ");
      }

      const passagesCtx = retrieved
        .map(
          (r) =>
            `[DOC_ID: ${r.doc_id} | DOC: ${r.doc_name} | PAGE: ${r.page_number} | SECTION: ${
              r.section_title || "General"
            } | SIM: ${r.similarity.toFixed(3)}]\n${r.content}`
        )
        .join("\n\n");

      const docIdByName = new Map(retrieved.map((r) => [r.doc_name, r.doc_id]));
      const historyText = history
        .slice(-6)
        .map((h) => `${(h.role || "user").toUpperCase()}: ${h.content || ""}`)
        .join("\n");

      const depthDirective =
        mode === "simple"
          ? "Explain clearly in accessible language with intuitive analogies and crisp markdown headings/bullets while preserving key facts."
          : "Provide rigorous, multi-document analytical depth, methodology details, structured tables when helpful, and exact nuances.";
      const compareDirective = compareDocuments
        ? "Explicitly compare similarities, differences, methodologies, and findings across the different retrieved documents using structured sections or a markdown table."
        : "";
      const generalKnowledgeDirective = allowGeneralKnowledge
        ? "If the user asks a general question or asks for background beyond the retrieved passages, you may supplement with General AI Knowledge, MUST clearly label a separate section '### General AI Knowledge & Interpretation' distinct from '### Document Evidence', and NEVER fabricate document citations."
        : "Answer strictly from the retrieved passages. If evidence is missing, explicitly state what is missing in uncertainty_note.";

      const systemInstruction =
        "You are the KNOWLYTIX Research Assistant Agent. Prioritize retrieved document evidence and cite exact doc_name, page_number, and verbatim passages. " +
        "Preserve important nuances without silently omitting key details. NEVER fabricate citations or page numbers. " +
        `${depthDirective} ${compareDirective} ${generalKnowledgeDirective}`;

      const ukmContext = this.buildUnifiedModelContext(projectId);

      const prompt =
        `DOCUMENT COVERAGE STATUS: ${coverageNote || "All project documents extracted cleanly."}\n\n` +
        `UNIFIED KNOWLEDGE MODEL:\n${ukmContext}\n\n` +
        `KNOWN GRAPH CONCEPTS: ${graphSummary || "None yet"}\n\n` +
        `CONVERSATION HISTORY:\n${historyText || "None"}\n\n` +
        `RETRIEVED EVIDENCE PASSAGES:\n${passagesCtx || "No document passages indexed yet."}\n\n` +
        `USER QUESTION: ${question}`;

      const llmOut = await geminiService.generateStructured<AssistantLLMOutput>({
        systemInstruction,
        prompt,
        responseSchema: ASSISTANT_SCHEMA,
      });

      const relatedNodeIds = (llmOut.related_concepts || [])
        .map((c) => nodeByName.get(c.trim().toLowerCase()))
        .filter((id): id is string => Boolean(id));

      const citations: SourceCitation[] = (llmOut.citations || [])
        .filter((rc) => docIdByName.has(rc.doc_name))
        .map((rc) => ({
          doc_id: docIdByName.get(rc.doc_name) || "unknown",
          doc_name: rc.doc_name,
          page_number: Math.max(1, rc.page_number || 1),
          passage: (rc.passage || "").slice(0, 420),
          node_id: relatedNodeIds[0] || null,
        }));

      const resp: AssistantResponse = {
        id: newId("msg"),
        project_id: projectId,
        session_id: resolvedSessionId,
        question,
        answer: llmOut.answer,
        mode,
        citations,
        related_node_ids: relatedNodeIds,
        followup_questions: (llmOut.followup_questions || []).slice(0, 4),
        uncertainty_note: llmOut.uncertainty_note?.trim() || null,
        evidence_coverage_note: coverageNote,
        general_knowledge_used: Boolean(llmOut.general_knowledge_used),
        created_at: utcNow(),
      };

      storage.upsert("chat_messages", resp.id, resp, projectId);
      tracker.complete(
        ResearchAssistantAgent.AGENT_ID,
        t0,
        `Answered query with ${citations.length} verifiable citations`,
        { citations: citations.length, mode, session_id: resolvedSessionId }
      );
      return resp;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      tracker.fail(ResearchAssistantAgent.AGENT_ID, t0, msg);
      throw err;
    }
  }

  async askStream(params: {
    projectId: string;
    question: string;
    sessionId?: string | null;
    mode?: "simple" | "advanced";
    compareDocuments?: boolean;
    allowGeneralKnowledge?: boolean;
    history?: { role: string; content: string }[];
    onStatus: (statusText: string) => void;
    onDelta: (deltaText: string) => void;
  }): Promise<AssistantResponse> {
    const {
      projectId,
      question,
      sessionId,
      mode = "simple",
      compareDocuments = false,
      allowGeneralKnowledge = true,
      history = [],
      onStatus,
      onDelta,
    } = params;

    const tracker = new AgentExecutionTracker(projectId);
    const t0 = tracker.start(
      ResearchAssistantAgent.AGENT_ID,
      `Streaming grounded synthesis for query (${mode} mode)`
    );

    try {
      const resolvedSessionId = this.ensureSession(projectId, sessionId, question);
      onStatus("Querying Unified Knowledge Model & vector index...");
      const retrieved = await vectorStore.search(projectId, question, compareDocuments ? 10 : 7);
      const coverageNote = this.buildCoverageNote(projectId);

      if (retrieved.length === 0 && !allowGeneralKnowledge) {
        throw new Error(
          "No indexed document passages available. Upload documents and run analysis first."
        );
      }

      const graph = storage.get<KnowledgeGraphData>("knowledge_graphs", projectId);
      const nodeByName = new Map<string, string>();
      const nodeEntries: { id: string; label: string }[] = [];
      let graphSummary = "";
      if (graph?.nodes) {
        for (const n of graph.nodes) {
          nodeByName.set(n.label.toLowerCase(), n.id);
          nodeEntries.push({ id: n.id, label: n.label });
        }
        graphSummary = graph.nodes
          .slice(0, 25)
          .map((n) => n.label)
          .join(", ");
      }

      const passagesCtx = retrieved
        .map(
          (r) =>
            `[DOC: ${r.doc_name} | PAGE: ${r.page_number} | SECTION: ${
              r.section_title || "General"
            }]\n${r.content}`
        )
        .join("\n\n");

      const historyText = history
        .slice(-6)
        .map((h) => `${(h.role || "user").toUpperCase()}: ${h.content || ""}`)
        .join("\n");

      const depthDirective =
        mode === "simple"
          ? "Explain clearly in accessible language with analogies, markdown headings, and concise bullet points."
          : "Provide thorough technical & cross-document analytical depth, methodology details, and markdown tables where helpful.";
      const compareDirective = compareDocuments
        ? "Compare methodologies, findings, agreements, and contradictions across retrieved documents."
        : "";
      const gkDirective = allowGeneralKnowledge
        ? "If general background outside the documents is needed, include a clearly labeled '### General AI Knowledge & Interpretation' section separate from document-grounded findings. Cite retrieved passages inline like [filename, p.X] and never invent citations."
        : "Rely strictly on retrieved document passages; state clearly what is missing if passages lack information.";

      const systemInstruction =
        "You are KNOWLYTIX Research Assistant. Write well-structured Markdown answers (headings, bullets, tables, code blocks where useful). " +
        "Cite exact document names and page numbers from RETRIEVED PASSAGES in brackets like [doc.pdf, p.3]. " +
        "Do not fabricate facts, quotes, or page numbers. " +
        `${depthDirective} ${compareDirective} ${gkDirective}`;

      const ukmContext = this.buildUnifiedModelContext(projectId);

      const prompt =
        `DOCUMENT COVERAGE STATUS: ${coverageNote || "Complete extraction across project documents."}\n\n` +
        `UNIFIED KNOWLEDGE MODEL:\n${ukmContext}\n\n` +
        `KNOWN GRAPH CONCEPTS: ${graphSummary || "None yet"}\n\n` +
        `CONVERSATION HISTORY:\n${historyText || "None"}\n\n` +
        `RETRIEVED PASSAGES:\n${passagesCtx || "No passages indexed yet."}\n\n` +
        `USER QUESTION: ${question}`;

      onStatus(
        retrieved.length > 0
          ? `Synthesizing answer across ${retrieved.length} retrieved passages...`
          : "Synthesizing response..."
      );

      const fullAnswer = await geminiService.streamText({
        systemInstruction,
        prompt,
        onDelta,
      });

      // Match real retrieved passages that were cited or strongly align with the answer
      const answerLower = fullAnswer.toLowerCase();
      const matchedChunks = retrieved.filter(
        (r) =>
          answerLower.includes(r.doc_name.toLowerCase()) ||
          r.similarity >= 0.48
      );
      const chosenChunks = (matchedChunks.length > 0 ? matchedChunks : retrieved.slice(0, 3)).slice(0, 5);
      const relatedNodeIds = nodeEntries
        .filter((n) => answerLower.includes(n.label.toLowerCase()))
        .map((n) => n.id)
        .slice(0, 5);

      const citations: SourceCitation[] = chosenChunks.map((rc) => ({
        doc_id: rc.doc_id,
        doc_name: rc.doc_name,
        page_number: Math.max(1, rc.page_number || 1),
        passage: rc.content.slice(0, 420),
        node_id: relatedNodeIds[0] || null,
      }));

      // Generate concise followups + uncertainty metadata
      let followups: string[] = [];
      let uncertaintyNote: string | null = null;
      let generalKnowledgeUsed = answerLower.includes("general ai knowledge");
      try {
        const meta = await geminiService.generateStructured<{
          followup_questions: string[];
          uncertainty_note?: string;
          general_knowledge_used: boolean;
        }>({
          systemInstruction:
            "Given the user question and assistant answer, output 3 concise, high-value follow-up research questions, whether general knowledge beyond the retrieved passages was used, and any uncertainty_note if evidence was missing.",
          prompt: `QUESTION: ${question}\n\nANSWER:\n${fullAnswer.slice(0, 3000)}`,
          responseSchema: FOLLOWUP_SCHEMA,
          maxRetries: 0,
        });
        followups = (meta.followup_questions || []).slice(0, 3);
        uncertaintyNote = meta.uncertainty_note?.trim() || null;
        generalKnowledgeUsed = generalKnowledgeUsed || Boolean(meta.general_knowledge_used);
      } catch {
        followups = [];
      }

      const resp: AssistantResponse = {
        id: newId("msg"),
        project_id: projectId,
        session_id: resolvedSessionId,
        question,
        answer: fullAnswer,
        mode,
        citations,
        related_node_ids: relatedNodeIds,
        followup_questions: followups,
        uncertainty_note: uncertaintyNote,
        evidence_coverage_note: coverageNote,
        general_knowledge_used: generalKnowledgeUsed,
        created_at: utcNow(),
      };

      storage.upsert("chat_messages", resp.id, resp, projectId);
      tracker.complete(
        ResearchAssistantAgent.AGENT_ID,
        t0,
        `Streamed response with ${citations.length} verifiable citations`,
        { citations: citations.length, mode, session_id: resolvedSessionId }
      );
      return resp;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      tracker.fail(ResearchAssistantAgent.AGENT_ID, t0, msg);
      throw err;
    }
  }
}

export const researchAssistantAgent = new ResearchAssistantAgent();
