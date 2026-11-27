# Knowledge Infrastructure & RAG (Member 3)

Unified knowledge infrastructure for **Rapid Knowledge Internalization** (Resurrect 2026).

## Architecture

- **OKF (`knowledge/okf/`)**: Unified Open Knowledge Format Pydantic schemas, deterministic `KnowledgeBuilder`, and `OKFValidator`.
- **Qdrant (`knowledge/qdrant/`)**: Exclusive vector database with deterministic UUID5 point IDs to prevent duplicate vectors on retries.
- **Knowledge Graph (`knowledge/graph/`)**: NetworkX directed knowledge graph builder, JSON persistence, and React Flow exporter for Member 4.
- **MongoDB (`knowledge/mongo/`)**: Application persistence for document metadata, research insights, and RAG query audit logs.
- **Evidence Store (`knowledge/evidence/`)**: Preserves original source chunks (`document_id`, `chunk_id`, `page_number`, `file_name`, `section`, `text`).
- **Grounded RAG (`rag/`)**: Gemini embeddings (`text-embedding-004` + deterministic `MockEmbedder`), semantic + graph retrieval, grounded context builder, and verified `CitationBuilder`.
- **FastAPI (`api/`)**: REST endpoints for ingestion, grounded RAG queries, React Flow graphs, document metadata, insights, and evidence lookup.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
```

## Run Tests

```bash
pytest -v
```

## Run API Server

```bash
uvicorn api.routes:app --reload --port 8000
```

