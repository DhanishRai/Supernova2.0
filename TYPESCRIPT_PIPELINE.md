# Root TypeScript research-agent pipeline

The twelve root TypeScript agents form a standalone pipeline coordinated by `orchestrator.ts`. They are not currently wired into `member2_ai/` or a web application entry point.

## Setup and typecheck

Install the dependencies with `npm install`, then run `npm run typecheck`. The compiler is configured only for the root TypeScript pipeline and its `services/` modules.

Set `GEMINI_API_KEY` and optionally `GEMINI_MODEL` in the runtime environment before calling agents that invoke Gemini. The service uses `@google/genai` Interactions API and structured JSON output. Importing `orchestrator.ts` does not make a Gemini request.

## Infrastructure adapters

`services/storage.ts` is a process-local in-memory metadata adapter. It is sufficient for a single process but does not persist metadata across restarts or share data between workers. Replace it with the host application's durable storage adapter before production use.

`services/vectorStore.ts` defines the required `VectorStoreAdapter` contract and deliberately has no default implementation. The host application must call `configureVectorStore(adapter)` with its actual vector database implementation before document indexing, assistant retrieval, or decision retrieval. Calls fail explicitly when no adapter is registered; no placeholder results are produced.

Uploads are stored below `.knowlytix/uploads` by default. Set `KNOWLYTIX_DATA_DIR` to a durable, writable data directory for deployment. This pipeline currently has no HTTP/API application or routing configuration.
