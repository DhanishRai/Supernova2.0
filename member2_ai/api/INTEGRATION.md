# Shared backend integration contract

Repository inspection found no Python FastAPI application, router-registration point,
document ingestion endpoint, document-set model, or processed-document retrieval adapter
outside `member2_ai/`. The root-level TypeScript files are not a FastAPI backend. Therefore
this package provides an `APIRouter` only; the host application must include it using its
existing registration mechanism. This package does not construct or replace a FastAPI app.

## Host-provided dependencies

Set these on the existing application's `app.state` before serving requests:

- `member2_document_provider`: an object implementing
  `get_document_chunks(document_set_id, document_ids)` and
  `get_extracted_knowledge(document_set_id, document_ids=None)`. Return a sequence of
  `DocumentChunk` and `ExtractedKnowledge` objects (or values valid for those Pydantic
  schemas). An empty `document_ids` sequence means all chunks in the set. Scope every
  lookup to the supplied set, verify requested IDs belong to it, and raise
  `DocumentSetNotFoundError` when the set does not exist.
- `member2_agent_runtime` (optional): an `AgentRuntime` containing the shared
  `ResearchWorkflow`, `LearningAgent`, and `DecisionSupportAgent`. If omitted, Member 2
  creates one shared `GeminiService` lazily on the first request.

No MongoDB, Qdrant, or other storage schema is assumed. The host owns mapping its actual
document APIs and persistence into this adapter. In the current Member 2 workflow,
`GET /api/research/insights/{document_set_id}` reruns the workflow from retrieved chunks;
the repository has no persisted insight-result interface to query yet.

The process endpoint returns extracted results but does not persist them. For the later
learning and decision endpoints to work after processing, the host's
`get_extracted_knowledge` implementation must retrieve Member 2's persisted extraction
results (or another agreed source of equivalent `ExtractedKnowledge`). No write-back API
or persistence transaction contract is present here, so this handoff remains an integration
dependency rather than a completed end-to-end pipeline.

## Cross-member contracts still to confirm

- **Member 1 (document processing/retrieval):** implement the `DocumentProvider` adapter
  above over the real document-set and ingestion APIs. Confirm how an unknown set differs
  from a valid set with no selected documents, then raise `DocumentSetNotFoundError` for
  the former and return an empty sequence for the latter. Confirm that supplied
  `document_ids` are scoped to the requested set. No matching content currently produces
  HTTP 404.
- **Member 3 (Qdrant/knowledge retrieval):** no Qdrant client, retrieval module, or shared
  knowledge-model contract exists in this checkout. These routes currently consume
  Member 1's `DocumentChunk` and `ExtractedKnowledge` models; they do not call Qdrant.
  If Member 3 provides a retrieval API, agree its request/result schema and citation
  mapping before adding an adapter. Each result must preserve document ID, chunk ID, and
  page where known so Member 2 can validate citations.
- **Member 4 (React frontend):** no frontend API client or consumer contract is present in
  this checkout. Responses are Pydantic JSON (`model_dump(mode="json")` compatible):
  enums serialize as their string values, and references use
  `{document_id, chunk_id, page, quote}`. The frontend should treat workflow `errors`,
  `uncertainties`, and status as first-class partial-result fields. Confirm these shapes
  with Member 4 before relying on field names as a shared frontend contract.

## HTTP API contract

| Method and path | Request body | Response body |
| --- | --- | --- |
| `POST /api/agents/process` | `ProcessRequest`: `document_set_id`, non-empty `document_ids` | `ProcessResponse`: extracted knowledge, synthesis, graph, gap analysis, `workflow_status`, structured `errors`, `uncertainties`, and `node_statuses` |
| `GET /api/research/insights/{document_set_id}` | Path `document_set_id` | `ResearchInsightsResponse`: common topics, trends, contradictions, potential gaps, graph counts/labels, evidence items, status, errors, uncertainties |
| `POST /api/learning/path` | `LearningPathRequest`: `document_set_id`, `learning_goal`, optional `user_level` (defaults to `INTERMEDIATE`) | Existing `LearningPath` schema, including ordered steps, prerequisites, duration, and source references |
| `POST /api/learning/quiz` | `QuizRequest`: `document_set_id`, `topic`, optional `difficulty`, `question_count` (1–50, default 5) | Existing `Quiz` schema, including four-option questions, answer keys, explanations, and source references |
| `POST /api/decision/analyze` | `DecisionRequest`: `document_set_id`, `research_question`, optional candidate approaches and context | Existing `DecisionReport` schema, including options, evidence, risks, optional recommendation, citations, confidence, and uncertainty |

Schema validation failures use FastAPI's HTTP 422 response. Semantic invalid input maps to
400; absent sets/documents map to 404; unexpected agent or provider failures map to a
sanitized 500 response. Workflow stage failures are returned as structured partial results
with status and sanitized error records rather than converted to HTTP 500. Extraction
chunks are batched by up to 4 items / 12,000 text characters and synthesis by up to 4
documents / 24,000 serialized characters (a single oversized item can still exceed its
batch character target). Learning and decision prompting currently serializes all supplied
extracted knowledge in one request; no corpus-wide context limit or API payload cap is
configured there. Large inputs may therefore exceed Gemini context or request limits.

## Router registration

Once the host confirms this dependency contract, include `member2_ai.api.router` from its
existing application setup. There is deliberately no application entry point in this
package. Route paths and prefixes are declared fully under `/api`.
