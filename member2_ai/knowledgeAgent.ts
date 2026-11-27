import { Type, type Schema } from "@google/genai";
import type {
  DocumentChunk,
  ExtractedConcept,
  ExtractedFinding,
  KnowledgeBundle,
  SourceCitation,
} from "./types.ts";
import { geminiService } from "./services/gemini.ts";
import { storage } from "./services/storage.ts";
import { AgentExecutionTracker, buildComponentContract, newId, utcNow } from "./base.ts";

interface RawCitation {
  doc_name: string;
  page_number: number;
  passage: string;
}

interface RawConcept {
  name: string;
  topic: string;
  importance: "major" | "supporting" | "prerequisite";
  definition: string;
  quick_summary: string;
  deep_explanation: string;
  research_context: string;
  key_facts: string[];
  methodologies: string[];
  entities: string[];
  prerequisites: string[];
  citations: RawCitation[];
}

interface RawFinding {
  claim: string;
  category: "finding" | "argument" | "methodology" | "conclusion";
  topic: string;
  citation: RawCitation;
}

interface KnowledgeLLMOutput {
  concepts: RawConcept[];
  findings: RawFinding[];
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

const KNOWLEDGE_SCHEMA: Schema = {
  type: Type.OBJECT,
  properties: {
    concepts: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          name: { type: Type.STRING },
          topic: { type: Type.STRING },
          importance: { type: Type.STRING, enum: ["major", "supporting", "prerequisite"] },
          definition: { type: Type.STRING },
          quick_summary: { type: Type.STRING },
          deep_explanation: { type: Type.STRING },
          research_context: { type: Type.STRING },
          key_facts: { type: Type.ARRAY, items: { type: Type.STRING } },
          methodologies: { type: Type.ARRAY, items: { type: Type.STRING } },
          entities: { type: Type.ARRAY, items: { type: Type.STRING } },
          prerequisites: { type: Type.ARRAY, items: { type: Type.STRING } },
          citations: { type: Type.ARRAY, items: CITATION_SCHEMA },
        },
        required: [
          "name",
          "topic",
          "importance",
          "definition",
          "quick_summary",
          "deep_explanation",
          "research_context",
          "key_facts",
          "methodologies",
          "entities",
          "prerequisites",
          "citations",
        ],
      },
    },
    findings: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          claim: { type: Type.STRING },
          category: {
            type: Type.STRING,
            enum: ["finding", "argument", "methodology", "conclusion"],
          },
          topic: { type: Type.STRING },
          citation: CITATION_SCHEMA,
        },
        required: ["claim", "category", "topic", "citation"],
      },
    },
  },
  required: ["concepts", "findings"],
};

export class KnowledgeExtractionAgent {
  static readonly AGENT_ID = "synthesis_agent" as const;

  async run(projectId: string): Promise<KnowledgeBundle> {
    const tracker = new AgentExecutionTracker(projectId);
    const t0 = tracker.start(
      KnowledgeExtractionAgent.AGENT_ID,
      "Combining extracted chunks, organizing topics, consolidating repeated details & preserving findings"
    );

    try {
      const chunks = storage.listByProject<DocumentChunk>("chunks", projectId);
      if (chunks.length === 0) {
        throw new Error("No processed document chunks available for knowledge extraction.");
      }

      const docMap = new Map<string, string>();
      for (const ch of chunks) {
        docMap.set(ch.doc_name, ch.doc_id);
      }

      // Group chunks into ~18k char batches
      const batches: DocumentChunk[][] = [];
      let currentBatch: DocumentChunk[] = [];
      let currentChars = 0;
      for (const ch of chunks) {
        if (currentChars + ch.char_count > 18000 && currentBatch.length > 0) {
          batches.push(currentBatch);
          currentBatch = [];
          currentChars = 0;
        }
        currentBatch.push(ch);
        currentChars += ch.char_count;
      }
      if (currentBatch.length > 0) batches.push(currentBatch);

      const mergedConcepts = new Map<string, ExtractedConcept>();
      const allFindings: ExtractedFinding[] = [];

      const systemInstruction =
        "You are the KNOWLYTIX Synthesis Agent. Combine extracted information into meaningful topics, " +
        "identify key concepts with supporting details, consolidate repeated information across passages, " +
        "and preserve important findings and conclusions ONLY from the provided source passages. " +
        "Never invent facts or citations. Every concept and finding MUST cite exact doc_name, page_number, and a short verbatim passage. " +
        "Provide 3 cognitive load layers per concept: quick_summary (1-2 crisp sentences), " +
        "deep_explanation (detailed mechanics & examples from text), and research_context (methodology/evidence).";

      const maxBatches = Math.min(batches.length, 8);
      for (let i = 0; i < maxBatches; i++) {
        const batch = batches[i];
        tracker.log(
          KnowledgeExtractionAgent.AGENT_ID,
          `Analyzing chunk batch ${i + 1}/${maxBatches} (${batch.length} passages)`
        );

        const contextText = batch
          .map(
            (c) =>
              `[DOC: ${c.doc_name} | PAGE: ${c.page_number} | SECTION: ${c.section_title}]\n${c.content}`
          )
          .join("\n\n");

        const prompt =
          "Extract the most important concepts (distinguishing major, supporting, and prerequisite concepts), " +
          "their definitions, methodologies, entities, prerequisites, and key findings/arguments/conclusions.\n\n" +
          `SOURCE PASSAGES:\n${contextText}`;

        const llmOut = await geminiService.generateStructured<KnowledgeLLMOutput>({
          systemInstruction,
          prompt,
          responseSchema: KNOWLEDGE_SCHEMA,
        });

        for (const rc of llmOut.concepts || []) {
          const key = rc.name.trim().toLowerCase();
          if (!key) continue;
          const citations: SourceCitation[] = (rc.citations || []).map((cit) => ({
            doc_id: docMap.get(cit.doc_name) || "unknown",
            doc_name: cit.doc_name,
            page_number: Math.max(1, cit.page_number || 1),
            passage: (cit.passage || "").slice(0, 400),
          }));

          const existing = mergedConcepts.get(key);
          if (existing) {
            existing.key_facts = Array.from(new Set([...existing.key_facts, ...(rc.key_facts || [])])).slice(0, 8);
            existing.methodologies = Array.from(
              new Set([...existing.methodologies, ...(rc.methodologies || [])])
            ).slice(0, 6);
            existing.entities = Array.from(new Set([...existing.entities, ...(rc.entities || [])])).slice(0, 10);
            existing.prerequisites = Array.from(
              new Set([...existing.prerequisites, ...(rc.prerequisites || [])])
            ).slice(0, 6);
            existing.citations.push(...citations);
            existing.cross_doc_count = Math.max(
              1,
              new Set(existing.citations.map((c) => c.doc_name)).size
            );
          } else {
            mergedConcepts.set(key, {
              id: newId("con"),
              name: rc.name.trim(),
              topic: (rc.topic || "General").trim(),
              importance: rc.importance || "supporting",
              definition: (rc.definition || "").trim(),
              cognitive_layers: {
                quick_summary: (rc.quick_summary || rc.definition || "").trim(),
                deep_explanation: (rc.deep_explanation || rc.definition || "").trim(),
                research_context: (rc.research_context || rc.definition || "").trim(),
              },
              key_facts: (rc.key_facts || []).slice(0, 8),
              methodologies: (rc.methodologies || []).slice(0, 6),
              entities: (rc.entities || []).slice(0, 10),
              prerequisites: (rc.prerequisites || []).slice(0, 6),
              citations,
              cross_doc_count: Math.max(1, new Set(citations.map((c) => c.doc_name)).size),
            });
          }
        }

        for (const rf of llmOut.findings || []) {
          allFindings.push({
            id: newId("fnd"),
            claim: (rf.claim || "").trim(),
            category: rf.category || "finding",
            topic: (rf.topic || "General").trim(),
            citation: {
              doc_id: docMap.get(rf.citation?.doc_name || "") || "unknown",
              doc_name: rf.citation?.doc_name || "Document",
              page_number: Math.max(1, rf.citation?.page_number || 1),
              passage: (rf.citation?.passage || "").slice(0, 400),
            },
          });
        }
      }

      const concepts = Array.from(mergedConcepts.values());
      const topics = Array.from(new Set(concepts.map((c) => c.topic))).sort();
      const docIds = Array.from(new Set(chunks.map((c) => c.doc_id)));
      const sourceRefs = [
        ...concepts.flatMap((c) => c.citations.slice(0, 2)),
        ...allFindings.map((f) => f.citation),
      ];
      const contract = buildComponentContract({
        componentId: KnowledgeExtractionAgent.AGENT_ID,
        projectId,
        documentIds: docIds,
        sourceReferences: sourceRefs,
        outputVersion: tracker.nextOutputVersion(KnowledgeExtractionAgent.AGENT_ID),
        validationStatus: concepts.length > 0 ? "valid" : "warning",
      });

      const bundle: KnowledgeBundle = {
        project_id: projectId,
        concepts,
        findings: allFindings,
        topics,
        generated_at: utcNow(),
        contract,
      };

      storage.upsert("knowledge_bundles", projectId, bundle, projectId);
      tracker.complete(
        KnowledgeExtractionAgent.AGENT_ID,
        t0,
        `Synthesized ${concepts.length} consolidated concepts & ${allFindings.length} findings across ${topics.length} topics`,
        {
          concept_count: concepts.length,
          finding_count: allFindings.length,
          topics,
        },
        contract
      );
      return bundle;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      tracker.fail(KnowledgeExtractionAgent.AGENT_ID, t0, msg);
      throw err;
    }
  }
}

export const knowledgeAgent = new KnowledgeExtractionAgent();
