import type {
  DecisionAnalysis,
  LearningRoadmap,
  UnifiedKnowledgeModel,
  UXDensityMode,
  UXOrchestratorPayload,
} from "./types.ts";
import { storage } from "./services/storage.ts";
import { AgentExecutionTracker, buildComponentContract, newId, utcNow } from "./base.ts";

export class UXOrchestratorService {
  static readonly AGENT_ID = "ux_orchestrator" as const;

  async run(projectId: string): Promise<UXOrchestratorPayload> {
    const tracker = new AgentExecutionTracker(projectId);
    const t0 = tracker.start(
      UXOrchestratorService.AGENT_ID,
      "Organizing hierarchy, density control, progressive disclosure & view selection across all 6 dashboard sections"
    );

    try {
      const ukm = storage.get<UnifiedKnowledgeModel>("unified_knowledge_models", projectId);
      if (!ukm) {
        throw new Error("Unified Knowledge Model is required before running UX Orchestrator.");
      }
      const roadmap = storage.get<LearningRoadmap>("learning_roadmaps", projectId);
      const decisions = storage.listByProject<DecisionAnalysis>("decisions", projectId);
      decisions.sort((a, b) => (b.created_at || "").localeCompare(a.created_at || ""));
      const latestDecision = decisions[0] || null;

      const conceptCount = ukm.concepts.length;
      const globalDensity: UXDensityMode =
        conceptCount > 24 ? "compact" : conceptCount > 10 ? "balanced" : "detailed";

      const overviewHighlights = [
        `${ukm.concepts.length} validated concepts (${ukm.confidence_and_uncertainty.importance_breakdown.major} major)`,
        `${ukm.findings.length} source-cited findings across ${ukm.document_ids.length} document(s)`,
        `Confidence: ${ukm.confidence_and_uncertainty.overall_confidence.toUpperCase()} (${Math.round(
          ukm.confidence_and_uncertainty.evidence_backed_ratio * 100
        )}% citation coverage)`,
      ];

      const graphHighlights = [
        `${ukm.relationships.length} semantic & prerequisite relationships`,
        `${ukm.topic_dependencies.length} topic dependency clusters`,
      ];

      const researchHighlights = [
        `${ukm.supporting_evidence.length} consensus findings`,
        `${ukm.contradictions.length} conflicting findings`,
        `${ukm.research_gaps.length} identified research gaps`,
      ];

      const learningHighlights = [
        `${roadmap?.items?.length || 0} sequenced concepts (simple → complex)`,
        `${roadmap?.revision_recommendations?.length || 0} adaptive revision signals`,
      ];

      const decisionHighlights = latestDecision
        ? [
            `${latestDecision.possible_options.length} evaluated options`,
            `Decision confidence: ${latestDecision.confidence_and_uncertainty.confidence_level}`,
            `${latestDecision.unresolved_questions.length} unresolved uncertainties`,
          ]
        : ["Run Decision Agent to evaluate strategic options over the Unified Knowledge Model"];

      const version = tracker.nextOutputVersion(UXOrchestratorService.AGENT_ID);
      const contract = buildComponentContract({
        componentId: UXOrchestratorService.AGENT_ID,
        projectId,
        documentIds: ukm.document_ids,
        sourceReferences: ukm.source_references.slice(0, 15),
        processingStatus: "completed",
        outputVersion: version,
        validationStatus: ukm.contract.validation_status,
        validationNotes: [
          `Derived presentation hierarchy from Unified Knowledge Model v${ukm.contract.output_version}`,
        ],
      });

      const payload: UXOrchestratorPayload = {
        id: newId("ux"),
        project_id: projectId,
        unified_model_version: ukm.contract.output_version,
        global_density: globalDensity,
        cognitive_load_strategy:
          conceptCount > 20
            ? "Progressive disclosure with summary-first cards and expandable deep technical layers"
            : "Balanced multi-depth presentation with side-by-side evidence verification",
        sections: {
          overview: {
            section: "overview",
            title: "Unified Knowledge Overview",
            hierarchy_priority: 1,
            density_mode: globalDensity,
            recommended_views: ["text", "table"],
            progressive_disclosure_default: "summary",
            primary_focus: "Unified Knowledge Model concepts, key takeaways & confidence cues",
            highlights: overviewHighlights,
          },
          knowledge_graph: {
            section: "knowledge_graph",
            title: "Interactive Knowledge Graph",
            hierarchy_priority: 2,
            density_mode: ukm.relationships.length > 25 ? "compact" : "balanced",
            recommended_views: ["graph", "diagram"],
            progressive_disclosure_default: "collapsed",
            primary_focus: "Concept relationships, prerequisite dependencies & flow paths",
            highlights: graphHighlights,
          },
          research_map: {
            section: "research_map",
            title: "Evidence & Gap Research Map",
            hierarchy_priority: 3,
            density_mode: "balanced",
            recommended_views: ["table", "text"],
            progressive_disclosure_default: "summary",
            primary_focus: "Cross-document matrix, consensus, contradictions & research gaps",
            highlights: researchHighlights,
          },
          learning_path: {
            section: "learning_path",
            title: "Cognitive Learning Path",
            hierarchy_priority: 4,
            density_mode: "balanced",
            recommended_views: ["diagram", "text"],
            progressive_disclosure_default: "summary",
            primary_focus: "Prerequisite-ordered sequence with progressive cognitive depths & quiz",
            highlights: learningHighlights,
          },
          ask_ai: {
            section: "ask_ai",
            title: "Conversational Knowledge Assistant",
            hierarchy_priority: 5,
            density_mode: "balanced",
            recommended_views: ["text", "table"],
            progressive_disclosure_default: "summary",
            primary_focus: "Source-grounded conversational exploration of the Unified Knowledge Model",
            highlights: [
              `Grounded in ${ukm.concepts.length} concepts & ${ukm.source_references.length} citations`,
              `${ukm.contradictions.length} conflict checks active`,
            ],
          },
          insights_decision: {
            section: "insights_decision",
            title: "Insights & Decision Workbench",
            hierarchy_priority: 6,
            density_mode: "detailed",
            recommended_views: ["table", "text"],
            progressive_disclosure_default: "expanded",
            primary_focus: "Option comparison, uncertainty disclosure & evidence-backed recommendation",
            highlights: decisionHighlights,
          },
        },
        generated_at: utcNow(),
        contract,
      };

      storage.upsert("ux_workspaces", projectId, payload, projectId);
      tracker.complete(
        UXOrchestratorService.AGENT_ID,
        t0,
        `Organized 6 adaptive workspace sections (density: ${globalDensity}, UKM v${ukm.contract.output_version})`,
        {
          global_density: globalDensity,
          unified_model_version: ukm.contract.output_version,
          sections_configured: Object.keys(payload.sections).length,
        },
        contract
      );
      return payload;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      tracker.fail(UXOrchestratorService.AGENT_ID, t0, msg);
      throw err;
    }
  }
}

export const uxOrchestrator = new UXOrchestratorService();
