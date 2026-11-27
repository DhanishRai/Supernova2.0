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

## Router registration

Once the host confirms this dependency contract, include `member2_ai.api.router` from its
existing application setup. There is deliberately no application entry point in this
package. Route paths and prefixes are declared fully under `/api`.
