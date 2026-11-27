import { Type, type Schema } from "@google/genai";
import type {
  EdgeRelationship,
  ExtractedConcept,
  GraphEdgeData,
  GraphNodeData,
  KnowledgeBundle,
  KnowledgeFlowPath,
  KnowledgeFlowStep,
  KnowledgeGraphData,
  TopicCluster,
} from "./types.ts";
import { geminiService } from "./services/gemini.ts";
import { storage } from "./services/storage.ts";
import { AgentExecutionTracker, buildComponentContract, newId, utcNow } from "./base.ts";

interface RawEdge {
  source_concept: string;
  target_concept: string;
  relationship_type: EdgeRelationship;
  rationale: string;
}

interface RawClusterSummary {
  topic: string;
  summary: string;
}

interface RawFlowStep {
  stage: "Fundamental" | "Supporting" | "Advanced" | "Application";
  concept_name: string;
  why_it_matters: string;
}

interface RawFlowPath {
  title: string;
  steps: RawFlowStep[];
}

interface GraphLLMOutput {
  edges: RawEdge[];
  cluster_summaries: RawClusterSummary[];
  flow_paths: RawFlowPath[];
}

const GRAPH_SCHEMA: Schema = {
  type: Type.OBJECT,
  properties: {
    edges: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          source_concept: { type: Type.STRING },
          target_concept: { type: Type.STRING },
          relationship_type: {
            type: Type.STRING,
            enum: ["prerequisite_of", "supports", "contradicts", "extends", "part_of"],
          },
          rationale: { type: Type.STRING },
        },
        required: ["source_concept", "target_concept", "relationship_type", "rationale"],
      },
    },
    cluster_summaries: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          topic: { type: Type.STRING },
          summary: { type: Type.STRING },
        },
        required: ["topic", "summary"],
      },
    },
    flow_paths: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          title: { type: Type.STRING },
          steps: {
            type: Type.ARRAY,
            items: {
              type: Type.OBJECT,
              properties: {
                stage: {
                  type: Type.STRING,
                  enum: ["Fundamental", "Supporting", "Advanced", "Application"],
                },
                concept_name: { type: Type.STRING },
                why_it_matters: { type: Type.STRING },
              },
              required: ["stage", "concept_name", "why_it_matters"],
            },
          },
        },
        required: ["title", "steps"],
      },
    },
  },
  required: ["edges", "cluster_summaries", "flow_paths"],
};

export class KnowledgeGraphAgent {
  static readonly AGENT_ID = "knowledge_graph_agent" as const;

  async run(projectId: string): Promise<KnowledgeGraphData> {
    const tracker = new AgentExecutionTracker(projectId);
    const t0 = tracker.start(
      KnowledgeGraphAgent.AGENT_ID,
      "Synthesizing Knowledge Universe graph, clusters & prerequisite flows"
    );

    try {
      const bundle = storage.get<KnowledgeBundle>("knowledge_bundles", projectId);
      if (!bundle) {
        throw new Error("Knowledge bundle missing. Run Knowledge Extraction Agent first.");
      }
      if (!bundle.concepts || bundle.concepts.length === 0) {
        throw new Error("No concepts extracted to build knowledge graph.");
      }

      const conceptByName = new Map<string, ExtractedConcept>();
      for (const c of bundle.concepts) {
        conceptByName.set(c.name.toLowerCase(), c);
      }

      const conceptsDigest = bundle.concepts
        .slice(0, 60)
        .map(
          (c) =>
            `- ${c.name} [${c.importance} | topic: ${c.topic} | prereqs: ${
              c.prerequisites.join(", ") || "none"
            }]: ${c.definition}`
        )
        .join("\n");

      const systemInstruction =
        "You are the KNOWLYTIX Knowledge Graph Agent. Using ONLY the provided extracted concepts, " +
        "identify directed semantic relationships (prerequisite_of, supports, contradicts, extends, part_of), " +
        "topic cluster summaries, and 2-4 progressive Knowledge Flow paths showing how knowledge builds " +
        "from Fundamental -> Supporting -> Advanced -> Application.";

      const llmOut = await geminiService.generateStructured<GraphLLMOutput>({
        systemInstruction,
        prompt: `EXTRACTED CONCEPTS:\n${conceptsDigest}`,
        responseSchema: GRAPH_SCHEMA,
      });

      const topics = Array.from(new Set(bundle.concepts.map((c) => c.topic))).sort();
      const topicAngle = new Map<string, number>();
      topics.forEach((t, i) => {
        topicAngle.set(t, (2 * Math.PI * i) / Math.max(1, topics.length));
      });
      const topicCounts = new Map<string, number>(topics.map((t) => [t, 0]));

      const nodes: GraphNodeData[] = bundle.concepts.map((c) => {
        const idxInTopic = topicCounts.get(c.topic) || 0;
        topicCounts.set(c.topic, idxInTopic + 1);
        const ang = topicAngle.get(c.topic) || 0;
        const clusterCx = Math.cos(ang) * 350;
        const clusterCy = Math.sin(ang) * 270;
        const localX = (idxInTopic % 3) * 235 - 235;
        const localY = Math.floor(idxInTopic / 3) * 145 - 70;

        const nodeCitations = c.citations.map((cit) => ({
          ...cit,
          node_id: c.id,
        }));

        return {
          id: c.id,
          label: c.name,
          node_type: c.importance,
          topic: c.topic,
          definition: c.definition,
          cognitive_layers: c.cognitive_layers,
          doc_names: Array.from(new Set(c.citations.map((cit) => cit.doc_name))).sort(),
          citations: nodeCitations,
          position: {
            x: Math.round((clusterCx + localX) * 10) / 10,
            y: Math.round((clusterCy + localY) * 10) / 10,
          },
        };
      });

      const edges: GraphEdgeData[] = [];
      const seenEdges = new Set<string>();
      for (const re of llmOut.edges || []) {
        const src = conceptByName.get(re.source_concept.trim().toLowerCase());
        const tgt = conceptByName.get(re.target_concept.trim().toLowerCase());
        if (!src || !tgt || src.id === tgt.id) continue;
        const key = `${src.id}|${tgt.id}|${re.relationship_type}`;
        if (seenEdges.has(key)) continue;
        seenEdges.add(key);

        edges.push({
          id: newId("edge"),
          source: src.id,
          target: tgt.id,
          relationship_type: re.relationship_type,
          rationale: re.rationale,
          citations: [...src.citations.slice(0, 1), ...tgt.citations.slice(0, 1)],
        });
      }

      const summaryMap = new Map(
        (llmOut.cluster_summaries || []).map((cs) => [cs.topic.toLowerCase(), cs.summary])
      );
      const clusters: TopicCluster[] = topics.map((t) => ({
        topic: t,
        node_ids: nodes.filter((n) => n.topic === t).map((n) => n.id),
        summary: summaryMap.get(t.toLowerCase()) || `Concept cluster covering ${t}.`,
      }));

      const flows: KnowledgeFlowPath[] = [];
      for (const fp of llmOut.flow_paths || []) {
        const steps: KnowledgeFlowStep[] = [];
        for (const st of fp.steps || []) {
          const matched = conceptByName.get(st.concept_name.trim().toLowerCase());
          if (matched) {
            steps.push({
              stage: st.stage,
              node_id: matched.id,
              concept_name: matched.name,
              why_it_matters: st.why_it_matters,
            });
          }
        }
        if (steps.length >= 2) {
          flows.push({
            id: newId("flow"),
            title: fp.title,
            steps,
          });
        }
      }

      const docIds = bundle.contract?.document_ids || [];
      const sourceRefs = nodes.flatMap((n) => n.citations.slice(0, 1));
      const contract = buildComponentContract({
        componentId: KnowledgeGraphAgent.AGENT_ID,
        projectId,
        documentIds: docIds,
        sourceReferences: sourceRefs,
        outputVersion: tracker.nextOutputVersion(KnowledgeGraphAgent.AGENT_ID),
        validationStatus: edges.length > 0 ? "valid" : "warning",
        validationNotes:
          edges.length === 0 ? ["No inter-concept edges matched extracted nodes."] : [],
      });

      const graph: KnowledgeGraphData = {
        project_id: projectId,
        nodes,
        edges,
        clusters,
        flows,
        generated_at: utcNow(),
        contract,
      };

      storage.upsert("knowledge_graphs", projectId, graph, projectId);
      tracker.complete(
        KnowledgeGraphAgent.AGENT_ID,
        t0,
        `Constructed graph with ${nodes.length} nodes, ${edges.length} edges, ${clusters.length} clusters, ${flows.length} flows`,
        {
          nodes: nodes.length,
          edges: edges.length,
          clusters: clusters.length,
          flows: flows.length,
        },
        contract
      );
      return graph;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      tracker.fail(KnowledgeGraphAgent.AGENT_ID, t0, msg);
      throw err;
    }
  }
}

export const knowledgeGraphAgent = new KnowledgeGraphAgent();
