import type { AssessmentResult, QuizSubmissionAnswer } from "./types.ts";
import { assessmentAgent } from "./assessmentAgent.ts";
import { researchAssistantAgent } from "./assistantAgent.ts";
import { AgentExecutionTracker, buildComponentContract } from "./base.ts";
import { decisionAgent } from "./decisionAgent.ts";
import { documentAgent } from "./documentAgent.ts";
import { knowledgeGraphAgent } from "./graphAgent.ts";
import { knowledgeAgent } from "./knowledgeAgent.ts";
import { learningAgent } from "./learningAgent.ts";
import { researchAgent } from "./researchAgent.ts";
import { unifiedKnowledgeModelBuilder } from "./unifiedKnowledgeModel.ts";
import { uxOrchestrator } from "./uxOrchestrator.ts";

export class AgentOrchestrator {
  static readonly AGENT_ID = "orchestrator" as const;
  static readonly WORKSPACE_ID = "adaptive_knowledge_workspace" as const;
  private runningProjects = new Set<string>();

  isRunning(projectId: string): boolean {
    return this.runningProjects.has(projectId);
  }

  private async runWithRetry<T>(
    tracker: AgentExecutionTracker,
    label: string,
    fn: () => Promise<T>,
    maxRetries = 1
  ): Promise<T> {
    let lastErr: unknown;
    for (let attempt = 0; attempt <= maxRetries; attempt++) {
      try {
        return await fn();
      } catch (err) {
        lastErr = err;
        if (attempt < maxRetries) {
          const msg = err instanceof Error ? err.message : String(err);
          tracker.log(
            AgentOrchestrator.AGENT_ID,
            `Retrying ${label} after transient failure (${msg})`
          );
          await new Promise((r) => setTimeout(r, 900));
        }
      }
    }
    throw lastErr;
  }

  async runFullIntelligencePipeline(projectId: string): Promise<Record<string, unknown>> {
    if (this.runningProjects.has(projectId)) {
      throw new Error("An intelligence pipeline is already running for this project.");
    }
    this.runningProjects.add(projectId);
    const tracker = new AgentExecutionTracker(projectId);
    tracker.initializeIdleIfMissing();
    const t0 = tracker.start(
      AgentOrchestrator.AGENT_ID,
      "Coordinating official 10-component DAG: Extraction → Synthesis → [Graph || Evidence & Gap] → UKM → [Learning || Decision] → UX → Workspace"
    );

    try {
      // Stage 1: Extraction Agent (semantic indexing over extracted chunks)
      tracker.log(AgentOrchestrator.AGENT_ID, "Stage 1: Dispatching Extraction Agent vector indexing");
      const indexedCount = await this.runWithRetry(tracker, "Extraction Agent", () =>
        documentAgent.indexProjectVectors(projectId)
      );

      // Stage 2: Synthesis Agent
      tracker.log(AgentOrchestrator.AGENT_ID, "Stage 2: Dispatching Synthesis Agent");
      const bundle = await this.runWithRetry(tracker, "Synthesis Agent", () =>
        knowledgeAgent.run(projectId)
      );

      // Stage 3 (Parallel): Knowledge Graph Agent || Evidence & Gap Analysis
      tracker.log(
        AgentOrchestrator.AGENT_ID,
        "Stage 3 (Parallel): Dispatching Knowledge Graph Agent || Evidence & Gap Analysis"
      );
      const [graph, report] = await Promise.all([
        this.runWithRetry(tracker, "Knowledge Graph Agent", () =>
          knowledgeGraphAgent.run(projectId)
        ),
        this.runWithRetry(tracker, "Evidence & Gap Analysis", () =>
          researchAgent.run(projectId)
        ),
      ]);

      // Stage 4: Unified Knowledge Model (validates & combines Synthesis + Graph + Evidence & Gap)
      tracker.log(
        AgentOrchestrator.AGENT_ID,
        "Stage 4: Compiling & validating Unified Knowledge Model"
      );
      const unifiedModel = await unifiedKnowledgeModelBuilder.run(projectId);

      // Stage 5 (Parallel): Learning & Cognitive Support || Decision Agent (consuming Unified Knowledge Model)
      tracker.log(
        AgentOrchestrator.AGENT_ID,
        "Stage 5 (Parallel): Dispatching Learning & Cognitive Support || Decision Agent"
      );
      const [roadmap, decision] = await Promise.all([
        this.runWithRetry(tracker, "Learning & Cognitive Support", () =>
          learningAgent.run(projectId)
        ),
        this.runWithRetry(tracker, "Decision Agent", () =>
          decisionAgent.analyze(projectId)
        ),
      ]);

      // Stage 6: UX Orchestrator (governs hierarchy, density, progressive disclosure & display modes)
      tracker.log(
        AgentOrchestrator.AGENT_ID,
        "Stage 6: Dispatching UX Orchestrator over Unified Knowledge Model, Learning & Decision outputs"
      );
      const uxPlan = await uxOrchestrator.run(projectId);

      // Stage 7: Adaptive Knowledge Workspace validation & publish
      const tWs = tracker.start(
        AgentOrchestrator.WORKSPACE_ID,
        "Validating component contracts & publishing synchronized 6-section Adaptive Knowledge Workspace"
      );
      const workspaceContract = buildComponentContract({
        componentId: AgentOrchestrator.WORKSPACE_ID,
        projectId,
        documentIds: unifiedModel.document_ids,
        sourceReferences: unifiedModel.source_references.slice(0, 15),
        outputVersion: tracker.nextOutputVersion(AgentOrchestrator.WORKSPACE_ID),
        validationStatus:
          unifiedModel.contract.validation_status === "valid" &&
          roadmap.items.length > 0 &&
          decision.possible_options.length > 0
            ? "valid"
            : "warning",
        validationNotes: [
          `Published Overview, Knowledge Graph (${graph.nodes.length} nodes), Research Map (${report.comparison_matrix.length} docs), Learning Path (${roadmap.items.length} topics), Ask AI, and Decision Workbench (${decision.possible_options.length} options).`,
        ],
      });

      const workspaceSummary = {
        published_sections: 6,
        unified_model_version: unifiedModel.contract.output_version,
        ux_global_density: uxPlan.global_density,
        concepts: unifiedModel.concepts.length,
        graph_nodes: graph.nodes.length,
        graph_edges: graph.edges.length,
        papers_compared: report.comparison_matrix.length,
        roadmap_items: roadmap.items.length,
        decision_options: decision.possible_options.length,
      };
      tracker.complete(
        AgentOrchestrator.WORKSPACE_ID,
        tWs,
        `Published 6 synchronized workspace views (UKM v${unifiedModel.contract.output_version}, density: ${uxPlan.global_density})`,
        workspaceSummary,
        workspaceContract
      );

      const orchestratorContract = buildComponentContract({
        componentId: AgentOrchestrator.AGENT_ID,
        projectId,
        documentIds: unifiedModel.document_ids,
        sourceReferences: unifiedModel.source_references.slice(0, 10),
        outputVersion: tracker.nextOutputVersion(AgentOrchestrator.AGENT_ID),
        validationStatus: workspaceContract.validation_status,
      });

      const summary = {
        status: "completed",
        indexed_chunks: indexedCount,
        concepts: bundle.concepts.length,
        graph_nodes: graph.nodes.length,
        graph_edges: graph.edges.length,
        papers_compared: report.comparison_matrix.length,
        roadmap_items: roadmap.items.length,
        decision_options: decision.possible_options.length,
        unified_model_version: unifiedModel.contract.output_version,
      };
      tracker.complete(
        AgentOrchestrator.AGENT_ID,
        t0,
        `Validated 10-component pipeline (${bundle.concepts.length} concepts, ${graph.nodes.length} nodes, ${report.comparison_matrix.length} docs, UKM v${unifiedModel.contract.output_version})`,
        summary,
        orchestratorContract
      );
      return summary;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      tracker.fail(AgentOrchestrator.AGENT_ID, t0, msg);
      throw err;
    } finally {
      this.runningProjects.delete(projectId);
    }
  }

  async runResearchComparison(projectId: string, docIds?: string[] | null) {
    const report = await researchAgent.run(projectId, docIds);
    // Keep Unified Knowledge Model & UX Orchestrator synchronized when Evidence & Gap Analysis refreshes
    try {
      const bundle = await unifiedKnowledgeModelBuilder.run(projectId);
      if (bundle) {
        await uxOrchestrator.run(projectId);
      }
    } catch {
      // ignore if knowledge graph or synthesis hasn't run yet
    }
    return report;
  }

  async runDecisionAnalysis(projectId: string, decisionContext?: string) {
    const decision = await decisionAgent.analyze(projectId, decisionContext);
    try {
      await uxOrchestrator.run(projectId);
    } catch {
      // ignore if UKM hasn't compiled yet
    }
    return decision;
  }

  async submitAssessmentAndAdaptRoadmap(
    projectId: string,
    quizId: string,
    answers: QuizSubmissionAnswer[]
  ): Promise<AssessmentResult> {
    const result = await assessmentAgent.evaluateSubmission(projectId, quizId, answers);
    try {
      await learningAgent.run(projectId);
      await uxOrchestrator.run(projectId);
    } catch {
      // Do not fail assessment return if roadmap adaptation hits transient issue
    }
    return result;
  }

  async askAssistant(params: {
    projectId: string;
    question: string;
    sessionId?: string | null;
    mode?: "simple" | "advanced";
    compareDocuments?: boolean;
    allowGeneralKnowledge?: boolean;
    history?: { role: string; content: string }[];
  }) {
    return researchAssistantAgent.ask(params);
  }

  async askAssistantStream(params: {
    projectId: string;
    question: string;
    sessionId?: string | null;
    mode?: "simple" | "advanced";
    compareDocuments?: boolean;
    allowGeneralKnowledge?: boolean;
    history?: { role: string; content: string }[];
    onStatus: (statusText: string) => void;
    onDelta: (deltaText: string) => void;
  }) {
    return researchAssistantAgent.askStream(params);
  }
}

export const orchestrator = new AgentOrchestrator();
