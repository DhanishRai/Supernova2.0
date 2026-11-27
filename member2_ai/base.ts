import crypto from "crypto";
import type {
  AgentExecutionRecord,
  AgentStatus,
  ComponentContractMeta,
  OfficialComponentId,
  SourceCitation,
  ValidationStatus,
} from "./types.ts";
import { storage } from "./services/storage.ts";

export interface AgentDef {
  agent_id: OfficialComponentId;
  agent_name: string;
  responsibility: string;
  dependencies: OfficialComponentId[];
}

export const AGENT_DEFINITIONS: AgentDef[] = [
  {
    agent_id: "orchestrator",
    agent_name: "Orchestrator",
    responsibility:
      "Coordinates document analysis, manages execution dependencies, shared state, retries, and completion validation.",
    dependencies: [],
  },
  {
    agent_id: "extraction_agent",
    agent_name: "Extraction Agent",
    responsibility:
      "Extracts multi-format documents while preserving headings, sections, page numbers, metadata, and chunked vector traceability.",
    dependencies: ["orchestrator"],
  },
  {
    agent_id: "synthesis_agent",
    agent_name: "Synthesis Agent",
    responsibility:
      "Combines extracted chunks into organized topics, consolidated concepts, repeated-detail deduplication, and preserved findings.",
    dependencies: ["extraction_agent"],
  },
  {
    agent_id: "knowledge_graph_agent",
    agent_name: "Knowledge Graph Agent",
    responsibility:
      "Identifies concepts and entities, discovers typed & prerequisite relationships, and generates cross-document graph nodes and edges.",
    dependencies: ["synthesis_agent"],
  },
  {
    agent_id: "evidence_gap_analysis",
    agent_name: "Evidence & Gap Analysis",
    responsibility:
      "Evaluates supporting evidence, conflicting findings, missing information, limitations, and evidence-vs-hypothesis research gaps.",
    dependencies: ["synthesis_agent"],
  },
  {
    agent_id: "unified_knowledge_model",
    agent_name: "Unified Knowledge Model",
    responsibility:
      "Validates and merges Synthesis, Knowledge Graph, and Evidence & Gap outputs into the central shared model with citations, dependencies, and uncertainty.",
    dependencies: ["knowledge_graph_agent", "evidence_gap_analysis"],
  },
  {
    agent_id: "learning_cognitive_support",
    agent_name: "Learning & Cognitive Support",
    responsibility:
      "Sequences concepts from simple to complex using prerequisites, reduces cognitive load, and adapts mastery assessments from the Unified Knowledge Model.",
    dependencies: ["unified_knowledge_model"],
  },
  {
    agent_id: "decision_agent",
    agent_name: "Decision Agent",
    responsibility:
      "Analyzes evidence from the Unified Knowledge Model, evaluates option trade-offs & uncertainty, and generates source-cited recommendations.",
    dependencies: ["unified_knowledge_model"],
  },
  {
    agent_id: "ux_orchestrator",
    agent_name: "UX Orchestrator",
    responsibility:
      "Governs information hierarchy, density control, progressive disclosure, optimal views, and conversational Q&A presentation over the Unified Knowledge Model.",
    dependencies: ["learning_cognitive_support", "decision_agent"],
  },
  {
    agent_id: "adaptive_knowledge_workspace",
    agent_name: "Adaptive Knowledge Workspace",
    responsibility:
      "Validates component contracts and publishes final synchronized outputs to the 6-section KNOWLYTIX workspace.",
    dependencies: ["ux_orchestrator"],
  },
];

export const OFFICIAL_COMPONENT_IDS = new Set<string>(
  AGENT_DEFINITIONS.map((d) => d.agent_id)
);

export function utcNow(): string {
  return new Date().toISOString();
}

export function newId(prefix: string): string {
  return `${prefix}_${crypto.randomBytes(5).toString("hex")}`;
}

export function buildComponentContract(params: {
  componentId: OfficialComponentId;
  projectId: string;
  documentIds: string[];
  sourceReferences: SourceCitation[];
  processingStatus?: AgentStatus;
  outputVersion: number;
  validationStatus?: ValidationStatus;
  validationNotes?: string[];
}): ComponentContractMeta {
  const def = AGENT_DEFINITIONS.find((d) => d.agent_id === params.componentId);
  return {
    component_id: params.componentId,
    component_name: def?.agent_name || params.componentId,
    project_id: params.projectId,
    document_ids: Array.from(new Set(params.documentIds.filter(Boolean))),
    source_references: params.sourceReferences.slice(0, 40),
    processing_status: params.processingStatus || "completed",
    execution_timestamp: utcNow(),
    output_version: params.outputVersion,
    validation_status: params.validationStatus || "valid",
    validation_notes: params.validationNotes || [],
  };
}

export class AgentExecutionTracker {
  private projectId: string;

  constructor(projectId: string) {
    this.projectId = projectId;
  }

  initializeIdleIfMissing(): void {
    const existingList = storage.listByProject<AgentExecutionRecord>("agent_runs", this.projectId);
    const existing = new Map<string, AgentExecutionRecord>();

    // Prune any legacy non-official agent runs so only the 10 official components appear
    for (const rec of existingList) {
      if (!OFFICIAL_COMPONENT_IDS.has(rec.agent_id)) {
        storage.delete("agent_runs", rec.run_id);
      } else {
        existing.set(rec.agent_id, rec);
      }
    }

    for (const def of AGENT_DEFINITIONS) {
      const prev = existing.get(def.agent_id);
      if (!prev) {
        const rec: AgentExecutionRecord = {
          run_id: `${this.projectId}:${def.agent_id}`,
          project_id: this.projectId,
          agent_id: def.agent_id,
          agent_name: def.agent_name,
          responsibility: def.responsibility,
          dependencies: def.dependencies,
          status: "idle",
          current_task: "Awaiting orchestrator assignment",
          logs: [],
          output_version: 0,
          validation_status: "valid",
        };
        storage.upsert("agent_runs", rec.run_id, rec, this.projectId);
      } else if (
        prev.agent_name !== def.agent_name ||
        prev.responsibility !== def.responsibility ||
        JSON.stringify(prev.dependencies) !== JSON.stringify(def.dependencies)
      ) {
        storage.upsert(
          "agent_runs",
          prev.run_id,
          {
            ...prev,
            agent_name: def.agent_name,
            responsibility: def.responsibility,
            dependencies: def.dependencies,
          },
          this.projectId
        );
      }
    }
  }

  nextOutputVersion(agentId: OfficialComponentId): number {
    const runId = `${this.projectId}:${agentId}`;
    const existing = storage.get<AgentExecutionRecord>("agent_runs", runId);
    return (existing?.output_version ?? 0) + 1;
  }

  start(agentId: OfficialComponentId, task: string): number {
    this.initializeIdleIfMissing();
    const runId = `${this.projectId}:${agentId}`;
    const existing = storage.get<AgentExecutionRecord>("agent_runs", runId);
    const def = AGENT_DEFINITIONS.find((d) => d.agent_id === agentId);
    const updated: AgentExecutionRecord = {
      run_id: runId,
      project_id: this.projectId,
      agent_id: agentId,
      agent_name: def?.agent_name || existing?.agent_name || agentId,
      responsibility: def?.responsibility || existing?.responsibility || "",
      dependencies: def?.dependencies || existing?.dependencies || [],
      status: "running",
      current_task: task,
      started_at: utcNow(),
      finished_at: null,
      duration_ms: null,
      error: null,
      logs: [`[${utcNow()}] STARTED: ${task}`],
      output_preview: existing?.output_preview ?? null,
      output_version: existing?.output_version ?? 0,
      validation_status: existing?.validation_status ?? "valid",
    };
    storage.upsert("agent_runs", runId, updated, this.projectId);
    return Date.now();
  }

  log(agentId: OfficialComponentId, message: string): void {
    const runId = `${this.projectId}:${agentId}`;
    const rec = storage.get<AgentExecutionRecord>("agent_runs", runId);
    if (!rec) return;
    const logs = [...(rec.logs || []), `[${utcNow()}] ${message}`].slice(-40);
    storage.upsert("agent_runs", runId, { ...rec, logs }, this.projectId);
  }

  complete(
    agentId: OfficialComponentId,
    t0: number,
    summary: string,
    outputPreview?: unknown,
    contract?: ComponentContractMeta
  ): void {
    const runId = `${this.projectId}:${agentId}`;
    const rec = storage.get<AgentExecutionRecord>("agent_runs", runId);
    if (!rec) return;
    const elapsedMs = Math.max(1, Date.now() - t0);
    const version = contract?.output_version ?? (rec.output_version ?? 0) + 1;
    const validationStatus: ValidationStatus = contract?.validation_status || "valid";
    const logs = [
      ...(rec.logs || []),
      `[${utcNow()}] COMPLETED v${version} [${validationStatus}] (${elapsedMs} ms): ${summary}`,
    ].slice(-40);
    storage.upsert(
      "agent_runs",
      runId,
      {
        ...rec,
        status: "completed",
        current_task: summary,
        finished_at: utcNow(),
        duration_ms: elapsedMs,
        logs,
        output_preview: outputPreview ?? rec.output_preview,
        output_version: version,
        validation_status: validationStatus,
        contract: contract ?? rec.contract,
        error: null,
      },
      this.projectId
    );
  }

  fail(agentId: OfficialComponentId, t0: number, errorMsg: string): void {
    const runId = `${this.projectId}:${agentId}`;
    const rec = storage.get<AgentExecutionRecord>("agent_runs", runId);
    if (!rec) return;
    const elapsedMs = Math.max(1, Date.now() - t0);
    const logs = [...(rec.logs || []), `[${utcNow()}] FAILED: ${errorMsg}`].slice(-40);
    storage.upsert(
      "agent_runs",
      runId,
      {
        ...rec,
        status: "failed",
        current_task: "Execution failed",
        finished_at: utcNow(),
        duration_ms: elapsedMs,
        logs,
        validation_status: "invalid",
        error: errorMsg,
      },
      this.projectId
    );
  }
}
