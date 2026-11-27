# Knowledge Infrastructure & Grounded RAG (Member 3)

Unified knowledge infrastructure for **Rapid Knowledge Internalization** (Resurrect 2026).

## Architecture

Member 3's pipeline connects Member 1 (document chunking) and Member 2 (structured knowledge extraction) to Member 4 (UI, React Flow visualization, and downstream agents):

1. **Unified OKF Representation (`knowledge/okf/`)**: Normalizes multi-paper chunks, entities (`Concept`, `ResearchProblem`, `Objective`, `Methodology`, `Finding`, `Limitation`, `ResearchGap`), typed `KnowledgeRelationship`s, and `EvidenceReference`s into `UnifiedKnowledgeBundle`.
2. **Gemini Embeddings (`rag/embeddings.py`)**: Generates and dimension-validates embeddings for chunks and structured knowledge with exponential-backoff retries and a deterministic `MockEmbedder` for offline tests.
3. **Qdrant Vector Store (`knowledge/qdrant/`)**: Exclusive vector database storing separate `okf_chunks` and `okf_knowledge` collections with deterministic UUID5 point IDs to prevent duplicate records on retries.
4. **MongoDB Persistence (`knowledge/mongo/`)**: Stores document metadata, knowledge bundle summaries, per-stage processing status, and graph snapshot references.
5. **NetworkX Knowledge Graph (`knowledge/graph/`)**: Builds typed multi-paper knowledge graphs, persists JSON snapshots with SHA-256 checksums, and exports deterministic React Flow JSON for Member 4.
6. **Original Evidence Store (`knowledge/evidence/`)**: Preserves exact `document_id`, `document_title`, `document_set_id`, `chunk_id`, `file_name`, `page_number`, `section`, `original_passage`, and citation metadata.
7. **Grounded RAG & Verified Citations (`rag/` + `api/`)**: Performs hybrid Qdrant + NetworkX retrieval, builds citation-indexed `[E#]` context, generates grounded answers (or returns insufficient-evidence), and rejects any unverified/fabricated citations.

## Folder Structure

```text
knowledge-rag/
  knowledge/
    okf/            # schema.py, knowledge_builder.py, validator.py
    qdrant/         # client.py, collections.py, vector_store.py
    graph/          # graph_builder.py, graph_store.py, graph_exporter.py
    mongo/          # models.py, repositories.py
    evidence/       # evidence_store.py
  rag/              # embeddings.py, retrieval.py, graph_retrieval.py, context_builder.py, citation_builder.py
  api/              # schemas.py, routes.py
  tests/            # unit, component, API, and 3-paper end-to-end integration tests
  examples/         # sample_knowledge_bundle.json, three_paper_research_dataset.py
  .env.example
  requirements.txt
  README.md
```

## Installation

```bash
pip install -r requirements.txt
cp .env.example .env
```

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `MOCK_MODE` | `false` | Set `true` to run without Gemini, Qdrant server, or MongoDB server |
| `GEMINI_API_KEY` | — | Google Gemini API key |
| `GEMINI_EMBEDDING_MODEL` | `text-embedding-004` | Gemini embedding model |
| `GEMINI_GENERATION_MODEL` | `gemini-2.5-flash` | Gemini grounded answering model |
| `EMBEDDING_DIM` | `768` | Embedding vector dimensionality |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant server URL |
| `QDRANT_API_KEY` | `""` | Optional Qdrant API key |
| `QDRANT_COLLECTION_PREFIX` | `okf_` | Collection name prefix |
| `QDRANT_IN_MEMORY` | `false` | Use in-memory Qdrant (`:memory:`) |
| `MONGODB_URI` | `mongodb://localhost:27017` | MongoDB connection URI |
| `MONGODB_DB_NAME` | `knowledge_rag` | MongoDB database name |
| `MONGODB_IN_MEMORY` | `false` | Use `mongomock` in-memory MongoDB |
| `GRAPH_STORAGE_DIR` | `./data/graphs` | Directory for persisted NetworkX JSON snapshots |
| `EVIDENCE_STORAGE_DIR` | `./data/evidence` | Directory for persisted source evidence |

## Qdrant & MongoDB Setup (Local Docker)

```bash
docker run -d --name qdrant -p 6333:6333 qdrant/qdrant
docker run -d --name mongodb -p 27017:27017 mongo:7
```

## Running the API

Mount `api.routes.router` into your host FastAPI application:

```python
from fastapi import FastAPI
from api.routes import register_routes

app = FastAPI()
register_routes(app)
```

Or run standalone in mock mode:

```bash
MOCK_MODE=true uvicorn api.routes:create_app --factory --reload --port 8000
```

## Running Tests & Demo

```bash
pytest -v
python -m examples.three_paper_research_dataset
```

## Mock Testing Mode (No Gemini, Qdrant, or MongoDB Required)

You can test Member 3's complete pipeline independently before the main backend or databases are ready by enabling `MOCK_MODE=true`.

Mock mode swaps in:
- `MockEmbedder` (`rag/embeddings.py`): deterministic token-hashed 768-d vectors (no Gemini API key needed).
- `MockQdrantVectorStore` (`knowledge/qdrant/mock_store.py`): pure-Python vector store implementing `VectorStoreProtocol` (interchangeable with `QdrantVectorStore`).
- `MockMongoDatabase` (`knowledge/mongo/mock_db.py`): pure-Python in-memory MongoDB adapter interchangeable with PyMongo.
- `KnowledgeGraphBuilder` & `GraphStore`: NetworkX runs locally without any database.
- `EvidenceStore`: preserves `document_id`, `chunk_id`, `page_number`, and `original_passage` in memory/JSON.

Run the 3-paper **Fraud Detection** mock test suite:

```bash
pytest tests/test_mock_mode_fraud_detection.py -v
```

> **Note:** Mock tests validate application logic, schemas, retrieval, graph generation, and citation verification against in-memory mock adapters; they do not test live Qdrant or MongoDB network connections.

## API Examples

### 1. Store Knowledge (`POST /api/knowledge/store`)

```bash
curl -X POST http://localhost:8000/api/knowledge/store \
  -H "Content-Type: application/json" \
  -d '{
    "document_set_id": "set_demo",
    "documents": [{
      "document_id": "doc_1",
      "document_set_id": "set_demo",
      "file_name": "paper1.pdf",
      "title": "Grounded RAG",
      "chunks": [{
        "document_id": "doc_1",
        "document_set_id": "set_demo",
        "chunk_id": "c_1",
        "text": "Graph RAG combines vector search with knowledge graphs.",
        "page_number": 2,
        "file_name": "paper1.pdf",
        "section": "Methods"
      }]
    }],
    "extractions": [{
      "document_id": "doc_1",
      "concepts": [{"name": "Graph RAG", "evidence_references": ["c_1"]}]
    }]
  }'
```

### 2. Grounded Query (`POST /api/knowledge/query`)

```bash
curl -X POST http://localhost:8000/api/knowledge/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "How does Graph RAG work?",
    "document_set_id": "set_demo",
    "top_k": 5,
    "graph_hops": 1
  }'
```

### 3. React Flow Graph (`GET /api/knowledge/graph/{document_set_id}`)

```bash
curl http://localhost:8000/api/knowledge/graph/set_demo
```

### 4. Document Metadata & Evidence (`GET /api/knowledge/documents/{document_id}`)

```bash
curl http://localhost:8000/api/knowledge/documents/doc_1
```

### 5. Reusable Agent Retrieval (`POST /api/knowledge/retrieve`)

```bash
curl -X POST http://localhost:8000/api/knowledge/retrieve \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Graph RAG research gaps",
    "document_set_id": "set_demo"
  }'
```

### 6. Incremental Graph Update (`POST /api/knowledge/graph/update`)

```bash
curl -X POST http://localhost:8000/api/knowledge/graph/update \
  -H "Content-Type: application/json" \
  -d '{
    "document_set_id": "set_demo",
    "documents": [],
    "extractions": [{
      "document_id": "doc_1",
      "research_gaps": [{"name": "Real-time Graph Sync", "evidence_references": ["c_1"]}]
    }]
  }'
```
