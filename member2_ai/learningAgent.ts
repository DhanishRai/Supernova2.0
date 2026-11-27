import { Type, type Schema } from "@google/genai";
import type {
  AssessmentResult,
  KnowledgeBundle,
  LearningRoadmap,
  RoadmapDifficulty,
  RoadmapItem,
  RoadmapStatus,
  UnifiedConceptEntry,
  UnifiedKnowledgeModel,
} from "./types.ts";
import { geminiService } from "./services/gemini.ts";
import { storage } from "./services/storage.ts";
import { AgentExecutionTracker, buildComponentContract, newId, utcNow } from "./base.ts";

interface RawRoadmapItem {
  concept_name: string;
  difficulty: RoadmapDifficulty;
  estimated_minutes: number;
  priority_reason: string;
}

interface RoadmapLLMOutput {
  ordered_items: RawRoadmapItem[];
  revision_recommendations: string[];
}

const ROADMAP_SCHEMA: Schema = {
  type: Type.OBJECT,
  properties: {
    ordered_items: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          concept_name: { type: Type.STRING },
          difficulty: { type: Type.STRING, enum: ["foundational", "intermediate", "advanced"] },
          estimated_minutes: { type: Type.INTEGER },
          priority_reason: { type: Type.STRING },
        },
        required: ["concept_name", "difficulty", "estimated_minutes", "priority_reason"],
      },
    },
    revision_recommendations: {
      type: Type.ARRAY,
      items: { type: Type.STRING },
    },
  },
  required: ["ordered_items", "revision_recommendations"],
};

export class PersonalizedLearningAgent {
  static readonly AGENT_ID = "learning_cognitive_support" as const;

  async run(projectId: string): Promise<LearningRoadmap> {
    const tracker = new AgentExecutionTracker(projectId);
    const t0 = tracker.start(
      PersonalizedLearningAgent.AGENT_ID,
      "Sequencing concepts simple → complex from Unified Knowledge Model & adapting cognitive load"
    );

    try {
      const ukm = storage.get<UnifiedKnowledgeModel>("unified_knowledge_models", projectId);
      const bundle = !ukm ? storage.get<KnowledgeBundle>("knowledge_bundles", projectId) : null;

      const sourceConcepts: UnifiedConceptEntry[] = ukm
        ? ukm.concepts
        : (bundle?.concepts || []).map((c) => ({
            ...c,
            page_numbers: c.citations.map((cit) => cit.page_number),
            confidence_level: c.citations.length >= 2 ? "high" : "moderate",
          }));

      if (sourceConcepts.length === 0) {
        throw new Error("Unified Knowledge Model concepts are required for Learning & Cognitive Support.");
      }

      const assessments = storage.listByProject<AssessmentResult>("assessments", projectId);
      let latestMastery: Record<string, number> = {};
      let weakSet = new Set<string>();
      if (assessments.length > 0) {
        assessments.sort((a, b) => a.submitted_at.localeCompare(b.submitted_at));
        const latest = assessments[assessments.length - 1];
        latestMastery = latest.concept_mastery || {};
        weakSet = new Set((latest.weak_concepts || []).map((w) => w.toLowerCase()));
      }

      const prevRoadmap = storage.get<LearningRoadmap>("learning_roadmaps", projectId);
      const prevStatus = new Map<string, RoadmapStatus>();
      if (prevRoadmap?.items) {
        for (const it of prevRoadmap.items) {
          prevStatus.set(it.concept_name.toLowerCase(), it.status);
        }
      }

      const conceptByName = new Map<string, UnifiedConceptEntry>();
      for (const c of sourceConcepts) {
        conceptByName.set(c.name.toLowerCase(), c);
      }

      const prereqRelations = (ukm?.relationships || []).filter(
        (r) => r.relationship_type === "prerequisite_of"
      );

      const topicDepsText = (ukm?.topic_dependencies || [])
        .map(
          (td) =>
            `- ${td.topic}: prerequisites=[${td.prerequisite_topics.join(", ") || "none"}]`
        )
        .join("\n");

      const conceptsText = sourceConcepts
        .slice(0, 50)
        .map(
          (c) =>
            `- ${c.name} (topic: ${c.topic}, importance: ${c.importance}, confidence: ${
              c.confidence_level
            }, prereqs: [${c.prerequisites.join(", ")}], mastery: ${
              latestMastery[c.name] ?? "untested"
            })`
        )
        .join("\n");

      const prompt =
        "Order these concepts from the Unified Knowledge Model into an optimal simple-to-complex learning sequence " +
        "respecting prerequisite dependencies and minimizing cognitive load. Prioritize weak or foundational concepts.\n\n" +
        `TOPIC DEPENDENCIES:\n${topicDepsText || "None"}\n\n` +
        `PREREQUISITE LINKS (${prereqRelations.length}):\n` +
        prereqRelations
          .slice(0, 20)
          .map((r) => `- ${r.source_name} -> ${r.target_name}`)
          .join("\n") +
        `\n\nCONCEPTS:\n${conceptsText}`;

      const llmOut = await geminiService.generateStructured<RoadmapLLMOutput>({
        systemInstruction:
          "You are the KNOWLYTIX Learning & Cognitive Support component. Build a pedagogical, low-cognitive-load study sequence from simple foundations to complex topics using the Unified Knowledge Model.",
        prompt,
        responseSchema: ROADMAP_SCHEMA,
      });

      const items: RoadmapItem[] = [];
      const seen = new Set<string>();

      for (const r of llmOut.ordered_items || []) {
        const matched = conceptByName.get(r.concept_name.trim().toLowerCase());
        if (!matched || seen.has(matched.id)) continue;
        seen.add(matched.id);

        const cnameLow = matched.name.toLowerCase();
        const mastery = latestMastery[matched.name] ?? null;
        let status: RoadmapStatus = prevStatus.get(cnameLow) || "not_started";
        if (weakSet.has(cnameLow) || (mastery !== null && mastery < 65)) {
          status = "needs_revision";
        }

        items.push({
          id: newId("rm"),
          order_index: items.length + 1,
          concept_id: matched.id,
          concept_name: matched.name,
          topic: matched.topic,
          difficulty: r.difficulty || "intermediate",
          prerequisites: matched.prerequisites || [],
          estimated_minutes: Math.max(5, Math.min(60, r.estimated_minutes || 15)),
          estimate_note: "AI-estimated study duration (varies by prior background)",
          status,
          mastery_score: mastery,
          priority_reason: r.priority_reason,
        });
      }

      for (const c of sourceConcepts) {
        if (!seen.has(c.id)) {
          const mastery = latestMastery[c.name] ?? null;
          let status: RoadmapStatus = prevStatus.get(c.name.toLowerCase()) || "not_started";
          if (weakSet.has(c.name.toLowerCase()) || (mastery !== null && mastery < 65)) {
            status = "needs_revision";
          }
          items.push({
            id: newId("rm"),
            order_index: items.length + 1,
            concept_id: c.id,
            concept_name: c.name,
            topic: c.topic,
            difficulty: c.importance === "prerequisite" ? "foundational" : "intermediate",
            prerequisites: c.prerequisites || [],
            estimated_minutes: 15,
            estimate_note: "AI-estimated study duration (varies by prior background)",
            status,
            mastery_score: mastery,
            priority_reason: "Core concept from Unified Knowledge Model.",
          });
        }
      }

      const nextIds = items
        .filter((it) => ["needs_revision", "in_progress", "not_started"].includes(it.status))
        .slice(0, 4)
        .map((it) => it.id);

      const contract = buildComponentContract({
        componentId: PersonalizedLearningAgent.AGENT_ID,
        projectId,
        documentIds: ukm?.document_ids || [],
        sourceReferences: sourceConcepts.flatMap((c) => c.citations.slice(0, 1)).slice(0, 20),
        outputVersion: tracker.nextOutputVersion(PersonalizedLearningAgent.AGENT_ID),
        validationStatus: items.length > 0 ? "valid" : "warning",
      });

      const roadmap: LearningRoadmap = {
        project_id: projectId,
        items,
        recommended_next_ids: nextIds,
        revision_recommendations: llmOut.revision_recommendations || [],
        generated_at: utcNow(),
        contract,
      };

      storage.upsert("learning_roadmaps", projectId, roadmap, projectId);
      tracker.complete(
        PersonalizedLearningAgent.AGENT_ID,
        t0,
        `Sequenced ${items.length} concepts (simple → complex) from Unified Knowledge Model`,
        {
          total_items: items.length,
          revision_alerts: roadmap.revision_recommendations.length,
          ukm_version: ukm?.contract.output_version ?? 0,
        },
        contract
      );
      return roadmap;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      tracker.fail(PersonalizedLearningAgent.AGENT_ID, t0, msg);
      throw err;
    }
  }
}

export const learningAgent = new PersonalizedLearningAgent();
