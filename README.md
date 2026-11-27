# Knowledge Infrastructure & RAG (Member 3)

Unified knowledge infrastructure for **Rapid Knowledge Internalization** (Resurrect 2026).

## Implemented Modules

- **Step 1 — OKF (`knowledge/okf/`)**: Pydantic schemas (`Document`, `DocumentChunk`, `Concept`, `ResearchProblem`, `Objective`, `Methodology`, `Finding`, `Limitation`, `ResearchGap`, `KnowledgeRelationship`, `EvidenceReference`, `UnifiedKnowledgeBundle`), deterministic `KnowledgeBuilder`, and `OKFValidator`.
- **Step 2 — Embeddings, Qdrant & MongoDB**:
  - `rag/embeddings.py`: `GeminiEmbedder` (configurable via `GEMINI_API_KEY` / `GEMINI_EMBEDDING_MODEL` / `EMBEDDING_DIM`, with dimension validation and rate-limit retries) and deterministic `MockEmbedder`.
  - `knowledge/qdrant/`: `get_qdrant_client`, `ensure_collections` (`okf_chunks`, `okf_knowledge`), and `QdrantVectorStore` with deterministic UUID5 point IDs, upsert, search, filter, payload update, and delete.
  - `knowledge/mongo/`: `DocumentMetadataRecord`, `KnowledgeBundleRecord`, `ProcessingStatusRecord`, `GraphSnapshotRecord`, and reusable repositories.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
```

Configure `.env` with:
- `GEMINI_API_KEY` (optional for tests — `MockEmbedder` runs offline)
- `GEMINI_EMBEDDING_MODEL=text-embedding-004`
- `EMBEDDING_DIM=768`
- `QDRANT_URL=http://localhost:6333` (or `QDRANT_IN_MEMORY=true`)
- `MONGODB_URI=mongodb://localhost:27017`
- `MONGODB_DB_NAME=knowledge_rag`

## Run Tests

```bash
pytest -v
```
