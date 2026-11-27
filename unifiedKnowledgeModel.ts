import type {
  DocumentRecord,
  KnowledgeBundle,
  KnowledgeGraphData,
  ResearchIntelligenceReport,
  SourceCitation,
  UnifiedConceptEntry,
  UnifiedKnowledgeModel,
  UnifiedRelationshipEntry,
  UnifiedTopicDependency,
  ValidationStatus,
} from "./types.ts";
import { storage } from "./services/storage.ts";
import { AgentExecutionTracker, buildComponentContract, newId, utcNow } from "./base.ts";

export class UnifiedKnowledgeModelBuilder {
  static readonly AGENT_ID = "unified_knowledge_model" as const;

  async run(projectId: string): Promise<UnifiedKnowledgeModel> {
    const tracker = new AgentExecutionTracker(projectId);
    const t0 = tracker.start(
      UnifiedKnowledgeModelBuilder.AGENT_ID,
      "Validating & merging Synthesis, Knowledge Graph, and Evidence & Gap outputs into Unified Knowledge Model"
    );

    try {
      const bundle = storage.get<KnowledgeBundle>("knowledge_bundles", projectId);
      const graph = storage.get<KnowledgeGraphData>("knowledge_graphs", projectId);
      const report = storage.get<ResearchIntelligenceReport>("research_reports", projectId);
      const processedDocs = storage
        .listByProject<DocumentRecord>("documents", projectId)
        .filter((d) => d.status === "processed");

      if (!bundle || bundle.concepts.length === 0) {
        throw new Error("Synthesis Agent output is missing or empty; cannot build Unified Knowledge Model.");
      }

      const validationNotes: string[] = [];
      let validationStatus: ValidationStatus = "valid";

      if (!graph || graph.nodes.length === 0) {
        validationStatus = "warning";
        validationNotes.push("Knowledge Graph Agent output was empty; relationships derived solely from synthesis prerequisites.");
      }
      if (!report) {
        validationStatus = "warning";
        validationNotes.push("Evidence & Gap Analysis output missing; evidence conflict & gap coverage incomplete.");
      }

      const documentIds = processedDocs.map((d) => d.id);
      const documentNames = processedDocs.map((d) => d.filename);

      // Compute overall extraction coverage
      const totalUnits = processedDocs.reduce((acc, d) => acc + (d.total_units ?? d.page_count ?? 1), 0);
      const extractedUnits = processedDocs.reduce(
        (acc, d) => acc + (d.extracted_units ?? d.page_count ?? 1),
        0
      );
      const coveragePct =
        totalUnits > 0 ? Math.min(100, Math.round((extractedUnits / totalUnits) * 100)) : 100;
      if (coveragePct < 100) {
        validationStatus = "warning";
        validationNotes.push(`Corpus extraction coverage is ${coveragePct}% (${extractedUnits}/${totalUnits} units).`);
      }

      // Build unified concepts with page tracking & per-concept confidence
      const concepts: UnifiedConceptEntry[] = bundle.concepts.map((c) => {
        const cleanCitations = (c.citations || []).filter(
          (cit) => Boolean(cit.doc_name) && Boolean(cit.passage?.trim())
        );
        const pageNumbers = Array.from(
          new Set(cleanCitations.map((cit) => Math.max(1, cit.page_number || 1)))
        ).sort((a, b) => a - b);

        let confidence: "high" | "moderate" | "low" = "low";
        if (cleanCitations.length >= 2 || c.cross_doc_count >= 2) {
          confidence = "high";
        } else if (cleanCitations.length === 1) {
          confidence = "moderate";
        }

        return {
          ...c,
          citations: cleanCitations,
          page_numbers: pageNumbers,
          confidence_level: confidence,
        };
      });

      const ungroundedConcepts = concepts.filter((c) => c.citations.length === 0);
      if (ungroundedConcepts.length > 0) {
        validationStatus = "warning";
        validationNotes.push(
          `${ungroundedConcepts.length} concept(s) had zero verified verbatim citations and were marked low confidence.`
        );
      }

      const nodeMap = new Map((graph?.nodes || []).map((n) => [n.id, n]));
      const relationships: UnifiedRelationshipEntry[] = (graph?.edges || []).map((e) => ({
        id: e.id,
        source_id: e.source,
        source_name: nodeMap.get(e.source)?.label || e.source,
        target_id: e.target,
        target_name: nodeMap.get(e.target)?.label || e.target,
        relationship_type: e.relationship_type,
        rationale: e.rationale,
        citations: e.citations || [],
      }));

      // Build topic-level dependency graph across concepts & edges
      const conceptById = new Map(concepts.map((c) => [c.id, c]));
      const topicPrereqs = new Map<string, Set<string>>();
      const topicDependents = new Map<string, Set<string>>();
      const clusterSummaries = new Map((graph?.clusters || []).map((cl) => [cl.topic, cl.summary]));

      for (const topic of bundle.topics) {
        topicPrereqs.set(topic, new Set());
        topicDependents.set(topic, new Set());
      }

      for (const rel of relationships) {
        if (rel.relationship_type === "prerequisite_of" || rel.relationship_type === "extends") {
          const srcTopic = conceptById.get(rel.source_id)?.topic;
          const tgtTopic = conceptById.get(rel.target_id)?.topic;
          if (srcTopic && tgtTopic && srcTopic !== tgtTopic) {
            topicPrereqs.get(tgtTopic)?.add(srcTopic);
            topicDependents.get(srcTopic)?.add(tgtTopic);
          }
        }
      }

      const topicDependencies: UnifiedTopicDependency[] = bundle.topics.map((topic) => ({
        topic,
        prerequisite_topics: Array.from(topicPrereqs.get(topic) || []),
        dependent_topics: Array.from(topicDependents.get(topic) || []),
        concept_count: concepts.filter((c) => c.topic === topic).length,
        summary: clusterSummaries.get(topic) || `Synthesized knowledge cluster for ${topic}.`,
      }));

      // Collect limitations & missing information from Evidence & Gap Analysis
      const matrixLimitations = (report?.comparison_matrix || []).flatMap((row) =>
        (row.limitations || []).map((l) => `[${row.doc_name}] ${l}`)
      );
      const limitations = Array.from(
        new Set([...(report?.limitations_summary || []), ...matrixLimitations])
      ).slice(0, 15);

      const missingInformation = Array.from(
        new Set([
          ...(report?.missing_information || []),
          ...(report?.research_gaps || []).map((g) => `${g.title}: ${g.description}`),
        ])
      ).slice(0, 12);

      // Consolidate all source references & page numbers
      const allCitations: SourceCitation[] = [];
      const seenCitKeys = new Set<string>();
      const pushCit = (cit?: SourceCitation) => {
        if (!cit || !cit.doc_name) return;
        const key = `${cit.doc_name}|${cit.page_number}|${(cit.passage || "").slice(0, 60)}`;
        if (seenCitKeys.has(key)) return;
        seenCitKeys.add(key);
        allCitations.push(cit);
      };

      concepts.forEach((c) => c.citations.forEach(pushCit));
      bundle.findings.forEach((f) => pushCit(f.citation));
      (report?.common_findings || []).forEach((i) => i.citations.forEach(pushCit));
      (report?.contradictory_findings || []).forEach((i) => i.citations.forEach(pushCit));

      const allPageNumbers = Array.from(
        new Set(allCitations.map((c) => Math.max(1, c.page_number || 1)))
      ).sort((a, b) => a - b);

      const groundedConcepts = concepts.length - ungroundedConcepts.length;
      const evidenceBackedRatio =
        concepts.length > 0 ? Math.round((groundedConcepts / concepts.length) * 100) / 100 : 0;

      const uncertainties: string[] = [];
      if ((report?.contradictory_findings || []).length > 0) {
        uncertainties.push(
          `${report!.contradictory_findings.length} conflicting finding(s) detected across documents.`
        );
      }
      if (coveragePct < 100) {
        uncertainties.push(`Document extraction coverage is ${coveragePct}%; unextracted pages may omit details.`);
      }
      if (ungroundedConcepts.length > 0) {
        uncertainties.push(`${ungroundedConcepts.length} extracted concept(s) lack direct verbatim citations.`);
      }

      const overallConfidence: "high" | "moderate" | "low" =
        evidenceBackedRatio >= 0.85 && coveragePct >= 95 && (report?.contradictory_findings.length || 0) <= 2
          ? "high"
          : evidenceBackedRatio >= 0.55
          ? "moderate"
          : "low";

      const version = tracker.nextOutputVersion(UnifiedKnowledgeModelBuilder.AGENT_ID);
      const contract = buildComponentContract({
        componentId: UnifiedKnowledgeModelBuilder.AGENT_ID,
        projectId,
        documentIds,
        sourceReferences: allCitations,
        processingStatus: "completed",
        outputVersion: version,
        validationStatus,
        validationNotes,
      });

      const model: UnifiedKnowledgeModel = {
        id: newId("ukm"),
        project_id: projectId,
        document_ids: documentIds,
        document_names: documentNames,
        topics: bundle.topics,
        concepts,
        relationships,
        findings: bundle.findings,
        supporting_evidence: report?.common_findings || [],
        contradictions: report?.contradictory_findings || [],
        limitations,
        missing_information: missingInformation,
        research_gaps: report?.research_gaps || [],
        future_directions: report?.future_directions || [],
        topic_dependencies: topicDependencies,
        source_references: allCitations.slice(0, 60),
        page_numbers: allPageNumbers,
        confidence_and_uncertainty: {
          overall_confidence: overallConfidence,
          evidence_backed_ratio: evidenceBackedRatio,
          coverage_pct: coveragePct,
          uncertainties,
          missing_information: missingInformation,
          importance_breakdown: {
            major: concepts.filter((c) => c.importance === "major").length,
            supporting: concepts.filter((c) => c.importance === "supporting").length,
            prerequisite: concepts.filter((c) => c.importance === "prerequisite").length,
          },
        },
        generated_at: utcNow(),
        contract,
      };

      storage.upsert("unified_knowledge_models", projectId, model, projectId);
      tracker.complete(
        UnifiedKnowledgeModelBuilder.AGENT_ID,
        t0,
        `Unified Knowledge Model v${version} validated (${concepts.length} concepts, ${relationships.length} relations, confidence: ${overallConfidence})`,
        {
          version,
          validation_status: validationStatus,
          concepts: concepts.length,
          relationships: relationships.length,
          findings: bundle.findings.length,
          contradictions: model.contradictions.length,
          research_gaps: model.research_gaps.length,
          overall_confidence: overallConfidence,
        },
        contract
      );
      return model;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      tracker.fail(UnifiedKnowledgeModelBuilder.AGENT_ID, t0, msg);
      throw err;
    }
  }
}

export const unifiedKnowledgeModelBuilder = new UnifiedKnowledgeModelBuilder();
