export type AgentStatus = "idle" | "running" | "completed" | "failed" | "skipped";
export type ValidationStatus = "valid" | "warning" | "invalid";
export type OfficialComponentId = "orchestrator" | "extraction_agent" | "synthesis_agent" | "knowledge_graph_agent" | "evidence_gap_analysis" | "unified_knowledge_model" | "learning_cognitive_support" | "decision_agent" | "ux_orchestrator" | "adaptive_knowledge_workspace";
export type EpistemicStatus = "evidence_supported" | "ai_hypothesis";
export type CoverageStatus = "complete" | "partial" | "failed" | "duplicate";
export type DocumentFormat = "pdf" | "docx" | "pptx" | "xlsx" | "csv" | "txt" | "md" | "doc" | "ppt" | "image" | "png" | "jpg" | "jpeg" | "unknown";
export type QuestionType = "mcq" | "short_answer" | "conceptual";
export type RoadmapDifficulty = "foundational" | "intermediate" | "advanced";
export type RoadmapStatus = "not_started" | "in_progress" | "completed" | "needs_revision";
export type UXDensityMode = "compact" | "balanced" | "detailed";
export interface SourceCitation { doc_id: string; doc_name?: string; page_number: number; passage: string; chunk_id?: string; }
export interface ComponentContractMeta { component_id: OfficialComponentId; component_name: string; project_id: string; document_ids: string[]; source_references: SourceCitation[]; processing_status: AgentStatus; execution_timestamp: string; output_version: number; validation_status: ValidationStatus; validation_notes: string[]; }
export interface AgentExecutionRecord { run_id: string; project_id: string; agent_id: OfficialComponentId; agent_name: string; responsibility: string; dependencies: OfficialComponentId[]; status: AgentStatus; current_task: string; started_at?: string | null; finished_at?: string | null; duration_ms?: number | null; error?: string | null; logs: string[]; output_preview?: unknown; output_version: number; validation_status: ValidationStatus; contract?: ComponentContractMeta; }
export interface DocumentRecord { id: string; project_id: string; filename: string; stored_filename?: string; format: DocumentFormat; status: "processing" | "processed" | "failed" | "duplicate"; page_count: number; total_units?: number; extracted_units?: number; coverage_status?: CoverageStatus; created_at?: string; [key: string]: any; }
export interface DocumentChunk { chunk_id: string; doc_id: string; doc_name: string; project_id?: string; chunk_index: number; page_number: number; section_title: string; content: string; char_count: number; [key: string]: any; }
export interface ExtractedTable { title?: string; page_number: number; headers?: string[]; rows: string[][]; }
export interface FailedDocumentUnit { unit?: number; label?: string; page_number?: number; reason: string; }
export interface ExtractedConcept { id: string; name: string; topic: string; definition: string; importance: "major" | "supporting" | "prerequisite"; prerequisites: string[]; citations: SourceCitation[]; cross_doc_count: number; key_facts?: any; cognitive_layers: { quick_summary: string; [key: string]: any }; [key: string]: any; }
export interface ExtractedFinding { id?: string; category: string; claim: string; citation: SourceCitation; [key: string]: unknown; }
export interface KnowledgeBundle { project_id: string; document_ids?: string[]; topics: string[]; concepts: ExtractedConcept[]; findings: ExtractedFinding[]; [key: string]: any; }
export interface GraphNodeData { id: string; label: string; topic?: string; citations: SourceCitation[]; [key: string]: any; }
export interface GraphEdgeData { id: string; source: string; target: string; relationship_type: string; rationale: string; citations: SourceCitation[]; [key: string]: any; }
export interface TopicCluster { topic: string; summary: string; [key: string]: any; }
export interface KnowledgeFlowStep { concept_id?: string; node_id?: string; [key: string]: any; }
export interface KnowledgeFlowPath { steps?: KnowledgeFlowStep[]; [key: string]: any; }
export type EdgeRelationship = "supports" | "contradicts" | "prerequisite_of" | "extends" | "related_to" | "part_of" | "causes" | "uses";
export interface KnowledgeGraphData { project_id: string; nodes: GraphNodeData[]; edges: GraphEdgeData[]; clusters: TopicCluster[]; [key: string]: unknown; }
export interface ResearchInsightItem { title: string; description: string; epistemic_status: EpistemicStatus; citations: SourceCitation[]; }
export interface PaperComparisonRow { doc_id: string; doc_name: string; research_objective: string; methodology: string; main_findings: string[]; limitations: string[]; citations: SourceCitation[]; }
export interface ResearchIntelligenceReport { project_id: string; selected_doc_ids: string[]; comparison_matrix: PaperComparisonRow[]; common_findings: ResearchInsightItem[]; contradictory_findings: ResearchInsightItem[]; research_trends: ResearchInsightItem[]; research_gaps: ResearchInsightItem[]; future_directions: ResearchInsightItem[]; missing_information: string[]; limitations_summary: string[]; generated_at: string; contract: ComponentContractMeta; }
export interface UnifiedConceptEntry extends ExtractedConcept { page_numbers: number[]; confidence_level: "high" | "moderate" | "low"; }
export interface UnifiedRelationshipEntry { id: string; source_id: string; source_name: string; target_id: string; target_name: string; relationship_type: string; rationale: string; citations: SourceCitation[]; }
export interface UnifiedTopicDependency { topic: string; prerequisite_topics: string[]; dependent_topics: string[]; concept_count: number; summary: string; }
export interface UnifiedKnowledgeModel { id: string; project_id: string; document_ids: string[]; document_names: string[]; topics: string[]; concepts: UnifiedConceptEntry[]; relationships: UnifiedRelationshipEntry[]; findings: ExtractedFinding[]; supporting_evidence: ResearchInsightItem[]; contradictions: ResearchInsightItem[]; limitations: string[]; missing_information: string[]; research_gaps: ResearchInsightItem[]; future_directions: ResearchInsightItem[]; topic_dependencies: UnifiedTopicDependency[]; source_references: SourceCitation[]; page_numbers: number[]; confidence_and_uncertainty: { overall_confidence: "high" | "moderate" | "low"; evidence_backed_ratio: number; coverage_pct: number; uncertainties: string[]; missing_information: string[]; importance_breakdown: Record<string, number>; }; generated_at: string; contract: ComponentContractMeta; }
export interface RoadmapItem { id: string; order_index: number; concept_id: string; concept_name: string; topic: string; difficulty: RoadmapDifficulty; prerequisites: string[]; estimated_minutes: number; estimate_note: string; status: RoadmapStatus; mastery_score: number | null; priority_reason: string; }
export interface LearningRoadmap { project_id: string; items: RoadmapItem[]; recommended_next_ids: string[]; revision_recommendations: string[]; generated_at: string; contract: ComponentContractMeta; }
export interface QuizQuestion { id: string; question_type: QuestionType; concept_name: string; prompt: string; options: string[]; correct_option_index?: number | null; expected_answer_rubric: string; source_citation?: SourceCitation; [key: string]: any; }
export interface QuizSubmissionAnswer { question_id: string; user_answer: string; answer?: string; }
export interface QuestionEvaluation { question_id: string; concept_name?: string; concept_id?: string; score_0_to_100: number; is_correct: boolean; feedback: string; misconception_detected?: string | null; [key: string]: any; }
export interface QuizSession { id: string; project_id: string; questions: QuizQuestion[]; [key: string]: any; }
export interface AssessmentResult { id: string; project_id: string; submitted_at: string; concept_mastery: Record<string, number>; weak_concepts: string[]; evaluations?: QuestionEvaluation[]; [key: string]: any; }
export interface DecisionAnalysis { id: string; project_id: string; possible_options: { [key: string]: any }[]; confidence_and_uncertainty?: any; unresolved_questions?: any; [key: string]: any; }
export interface AssistantResponse { id: string; project_id: string; answer: string; citations: SourceCitation[]; related_concepts?: string[]; followup_questions: string[]; [key: string]: any; }
export interface ChatSession { id: string; project_id: string; title: string; created_at: string; updated_at: string; }
export interface UXOrchestratorPayload { [key: string]: any; project_id: string; global_density: UXDensityMode; sections: Record<string, any>; }
