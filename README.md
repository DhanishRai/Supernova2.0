# Rapid Knowledge Internalization

> **Resurrect 2026 Hackathon** — An AI-powered research intelligence, grounded knowledge synthesis, and adaptive learning platform.

Rapid Knowledge Internalization accepts dense research papers (PDFs) and transforms them into structured, interconnected, and evidence-backed knowledge representations. The platform eliminates cognitive overload by extracting core concepts, mapping relationships, performing cross-paper synthesis, identifying research gaps and contradictions, generating personalized prerequisite-aware learning paths, and conducting grounded Q&A with verifiable page-level citations.

---

## 1. System Architecture

```mermaid
flowchart TD
    subgraph Frontend["Member 4: React + Vite UI"]
        UI_Dash["Dashboard & Multi-PDF Upload"]
        UI_Prog["Live Pipeline Progress"]
        UI_Map["Knowledge Map (React Flow)"]
        UI_Syn["Research Intelligence Matrix"]
        UI_Chat["Grounded Q&A Assistant"]
        UI_Learn["Adaptive Learning & Quiz"]
    end

    subgraph Backend_API["Unified FastAPI Backend (Port 8000)"]
        API_Doc["/api/documents/*"]
        API_Agent["/api/agents/*"]
        API_Know["/api/knowledge/*"]
        API_Res["/api/research/*"]
        API_Learn["/api/learning/*"]
        API_Dec["/api/decision/*"]
    end

    subgraph Member1["Member 1: Ingestion & Document Processing"]
        Upload["PDF Upload & Validation"]
        Dedup["SHA-256 Deduplication"]
        PyMuPDF["PyMuPDF Text Extractor"]
        OCR["Tesseract OCR Fallback"]
        Cleaner["Scientific Text Cleaner"]
        Sections["Section Detector"]
        Chunker["Section-Aware Chunker"]
        DocService["MongoDB Metadata & Chunks"]
    end

    subgraph Member2["Member 2: AI Agents & Orchestration"]
        LangGraph["LangGraph Research Workflow"]
        Agent_Ext["Extraction Agent"]
        Agent_Syn["Synthesis Agent"]
        Agent_Graph["Knowledge Graph Agent"]
        Agent_Gap["Gap Analysis Agent"]
        Agent_Learn["Learning Agent (Paths & Quizzes)"]
        Agent_Dec["Decision Support Agent"]
        Gemini["Google Gemini API (2.5-flash)"]
    end

    subgraph Member3["Member 3: Knowledge Storage & Grounded RAG"]
        OKF["Open Knowledge Format (OKF)"]
        Qdrant[("Qdrant Vector DB (Chunks & Entities)")]
        GraphStore[("NetworkX Knowledge Graph")]
        EvidenceStore[("File Evidence Store")]
        MongoStore[("MongoDB Repositories")]
        RAG["Hybrid Grounded RAG & Citations"]
    end

    UI_Dash -->|Upload PDFs| API_Doc
    API_Doc --> Upload --> Dedup --> PyMuPDF --> OCR --> Cleaner --> Sections --> Chunker --> DocService

    DocService -->|Processed Chunks| LangGraph
    LangGraph --> Agent_Ext --> Gemini
    Agent_Ext --> Agent_Syn & Agent_Graph & Agent_Gap
    Agent_Syn & Agent_Graph & Agent_Gap --> OKF

    OKF --> EvidenceStore & Qdrant & GraphStore & MongoStore
    API_Know --> RAG
    RAG --> Qdrant & GraphStore & EvidenceStore

    API_Res --> Agent_Syn
    API_Learn --> Agent_Learn
    API_Dec --> Agent_Dec

    UI_Map --> API_Know
    UI_Chat --> API_Know
    UI_Syn --> API_Res
    UI_Learn --> API_Learn
```

---

## 2. Technology Stack

| Layer | Component | Implementation |
|---|---|---|
| **API Backend** | Single-Process Web Framework | **FastAPI** + **Uvicorn** (Standard) |
| **Primary Database** | Document Metadata & Bundles | **MongoDB** + **PyMongo** / **mongomock** |
| **Vector Database** | Semantic Chunk & Entity Vectors | **Qdrant** (`qdrant-client`) |
| **Knowledge Graph** | Deterministic Concept Graphs | **NetworkX** (Exported to React Flow JSON) |
| **LLM & AI Agents** | AI Generation & Structured Outputs | **Google Gemini API** (`google-genai`) + **LangGraph** |
| **PDF Extraction & OCR** | PDF Parsing & Scanned Page Fallback | **PyMuPDF** (`fitz`), **pytesseract**, **Pillow** |
| **Frontend UI** | Reactive Dashboard & Interactive Visuals | **React 19**, **Vite 8**, **Tailwind CSS v4**, **React Flow** |
| **Validation & Schema** | Strong Typing & Contracts | **Pydantic v2** (`pydantic>=2.9.0`) |

---

## 3. Directory Layout

`
rapid-knowledge/
│
├── frontend/
│   ├── src/
│   ├── components/
│   └── pages/
│
├── backend/
│   ├── api/
│   ├── orchestrator/
│   └── services/
│
├── document_processing/
│   ├── pdf_extractor.py
│   ├── ocr.py
│   ├── chunking.py
│   └── metadata.py
│
├── agents/
│   ├── extraction_agent.py
│   ├── synthesis_agent.py
│   ├── knowledge_graph_agent.py
│   ├── gap_analysis_agent.py
│   ├── learning_agent.py
│   └── decision_agent.py
│
├── knowledge/
│   ├── okf/
│   ├── qdrant/
│   ├── graph/
│   └── evidence/
│
├── rag/
│   ├── retrieval.py
│   ├── embeddings.py
│   └── context_builder.py
│
├── evaluation/
│   ├── understanding.py
│   ├── decision_quality.py
│   └── cognitive_load.py
│
├── tests/
├── requirements.txt
└── README.md
``
.
├── backend/                        # Member 1 & Central Backend Engine
│   ├── api/                        # Unified modular API route handlers
│   │   ├── agent_routes.py         # POST /api/agents/process
│   │   ├── decision_routes.py      # POST /api/decision/analyze
│   │   ├── document_routes.py      # /api/documents (upload, process, status, chunks)
│   │   ├── knowledge_routes.py     # /api/knowledge (store, query, graph, retrieve)
│   │   ├── learning_routes.py      # /api/learning (path, quiz)
│   │   └── research_routes.py      # /api/research (insights)
│   ├── document_processing/        # PDF extraction, OCR, cleaning & chunking
│   ├── models/                     # Shared Pydantic contracts & schemas
│   ├── services/                   # DocumentService, ProcessingService, IntegratedProvider
│   ├── database.py                 # MongoDB DatabaseManager & connection pool
│   ├── config.py                   # Environment configuration loader
│   └── main.py                     # Root FastAPI application instance & lifespan
├── member2_ai/                     # Member 2: AI Agents & Intelligence
│   ├── agents/                     # Extraction, Synthesis, Graph, Gap, Learning, Decision
│   ├── orchestrator/               # LangGraph workflow, nodes, process isolation
│   ├── prompts/                    # System & contextual prompts for Gemini
│   └── tests/                      # 98 comprehensive offline unit tests
├── knowledge_storage/              # Member 3: Knowledge Storage & Grounded RAG
│   ├── knowledge/                  # OKF, Qdrant vectors, NetworkX graphs, Evidence store, Mongo
│   ├── rag/                        # Semantic retriever, graph retrieval, citations
│   ├── api/                        # Reusable Member 3 routes & schemas
│   └── tests/                      # 49 unit and pipeline tests
├── evaluation/                     # Cross-cutting evaluation metrics
│   ├── understanding.py            # Quiz recall & concept mastery scores
│   ├── decision_quality.py         # Evidence grounding & tradeoff coverage
│   └── cognitive_load.py           # Character compression & reading time saved
├── frontend/                       # Member 4: React + Vite Web Application
│   ├── src/
│   │   ├── components/             # Reusable UI components & React Flow views
│   │   ├── context/                # WorkspaceContext (polling, state)
│   │   ├── pages/                  # Dashboard, KnowledgeMap, ResearchIntelligence, Assistant, Learning
│   │   └── services/               # documentService, knowledgeService, learningService
│   └── package.json
├── data/                           # Local runtime persistence
│   ├── uploads/                    # Raw uploaded PDFs
│   ├── processed/                  # Processed document artifacts
│   ├── evidence/                   # Raw immutable passage evidence
│   └── graphs/                     # Serialized NetworkX graph snapshots
├── tests/                          # Root Master End-to-End Test Suite
│   └── test_integration_all.py     # Unified integration test across all 4 modules
├── requirements.txt                # Consolidated root dependencies
└── .env.example                    # Master environment variables template
```

---

## 4. Setup & Installation (Windows PowerShell)

### Prerequisites
- **Python 3.10+** (Tested on Python 3.13)
- **Node.js 18+** & **npm** (Tested on Node.js v22)
- **MongoDB** (Local instance or Atlas connection string)
- **Tesseract OCR** (Optional, for scanned PDF OCR fallback)

### Step 1: Environment Configuration
Copy the master `.env.example` to `.env`:
```powershell
Copy-Item .env.example .env
Copy-Item .env.example backend\.env
```
Edit `.env` and provide your `GEMINI_API_KEY` (and optional `MONGODB_URI` / `QDRANT_URL`).

### Step 2: Install Backend Dependencies
Activate the virtual environment and install the unified packages:
```powershell
.\backend\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Step 3: Install Frontend Dependencies
```powershell
cd frontend
npm install
cd ..
```

---

## 5. Running the Application

### Start the Unified Backend API
From the root directory:
```powershell
.\backend\.venv\Scripts\Activate.ps1
python -m uvicorn backend.main:create_app --factory --host 0.0.0.0 --port 8000 --reload
```
The backend starts at `http://127.0.0.1:8000`:
- Interactive Swagger UI: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/api/health`

### Start the Frontend Dev Server
In a separate terminal:
```powershell
cd frontend
npm run dev
```
The React UI will be accessible at `http://localhost:5173`.

---

## 6. API Reference & Sample Requests

### Document Ingestion (Member 1)
- **POST `/api/documents/upload`** — Upload single or multiple PDFs.
  ```bash
  curl -X POST "http://localhost:8000/api/documents/upload" \
    -F "files=@paper1.pdf" -F "files=@paper2.pdf"
  ```
- **POST `/api/documents/process`** — Trigger background processing for uploaded documents.
  ```bash
  curl -X POST "http://localhost:8000/api/documents/process" \
    -H "Content-Type: application/json" \
    -d '{"document_ids": ["doc_001"]}'
  ```
- **GET `/api/documents/status/{document_id}`** — Track processing progress and status.
- **GET `/api/documents/{document_id}`** — Retrieve document metadata.
- **GET `/api/documents/{document_id}/chunks`** — Retrieve section-aware chunks.

### Knowledge Storage & Grounded RAG (Member 3)
- **POST `/api/knowledge/store`** — Ingest and validate Open Knowledge Format (OKF) bundle.
- **POST `/api/knowledge/query`** — Execute grounded RAG query with strict verifiable citations.
  ```bash
  curl -X POST "http://localhost:8000/api/knowledge/query" \
    -H "Content-Type: application/json" \
    -d '{"query": "What are the core findings?", "document_set_id": "default-set"}'
  ```
- **GET `/api/knowledge/graph?document_set_id=default-set`** — Export React Flow graph nodes and edges.

### AI Agents & Intelligence (Member 2)
- **POST `/api/agents/process`** — Run full LangGraph agent workflow (extraction, synthesis, graph, gap analysis).
- **GET `/api/research/insights?document_set_id=default-set`** — Cross-paper synthesis and contradiction matrix.
- **GET `/api/learning/path?document_set_id=default-set`** — Progressive learning path with prerequisite ordering.
- **GET `/api/learning/quiz?document_set_id=default-set`** — Multiple-choice recall quiz with evidence citations.
- **POST `/api/decision/analyze`** — Empirical decision support evaluation against research options.

---

## 7. Running Tests

All 191 automated tests across all four member implementations and integration suites pass:

```powershell
# 1. Run Unified End-to-End Integration Suite
.\backend\.venv\Scripts\python.exe -m pytest tests/test_integration_all.py -v

# 2. Run Member 1 (Document Processing & Upload) Tests (38 tests)
.\backend\.venv\Scripts\python.exe -m pytest backend/tests -v

# 3. Run Member 3 (Knowledge Storage, Qdrant & Grounded RAG) Tests (49 tests)
.\backend\.venv\Scripts\python.exe -m pytest knowledge_storage/tests -v

# 4. Run Member 2 (AI Agents & LangGraph) Offline Tests (98 tests)
.\backend\.venv\Scripts\python.exe -m pytest member2_ai/tests -k "not live" -v
```

---

## 8. Integration Guidelines

1. **Shared Evidence Contract:** Every entity, finding, quiz question, and decision recommendation references immutable evidence records via `(document_id, chunk_id, page_number)`.
2. **Qdrant Vector Database:** Qdrant is the sole vector database. Chunks and structured entities are stored in isolated collections (`okf_chunks` and `okf_knowledge`).
3. **Idempotency:** Document deduplication is guaranteed via SHA-256 hash detection. Knowledge storage uses deterministic IDs (`make_stable_id()`) to ensure repeat ingestion never corrupts graph topology or creates duplicate embeddings.
4. **Resilience & Fallbacks:** Scanned PDFs fall back to OCR; missing Gemini credentials fall back to extractive heuristic synthesis; missing live databases fall back to in-memory Qdrant and mongomock for testing.
