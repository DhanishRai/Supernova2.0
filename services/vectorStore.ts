import type { DocumentChunk } from "../types.ts";

export interface VectorSearchResult {
  doc_id: string;
  doc_name: string;
  page_number: number;
  section_title: string;
  content: string;
  similarity: number;
  chunk?: DocumentChunk;
}

/** Adapter contract for the deployment's vector database. No default fake search/index implementation is provided. */
export interface VectorStoreAdapter {
  search(projectId: string, query: string, limit: number): Promise<VectorSearchResult[]>;
  rebuildProjectIndex(projectId: string, chunks: DocumentChunk[]): Promise<number>;
}

let configuredAdapter: VectorStoreAdapter | undefined;

export function configureVectorStore(adapter: VectorStoreAdapter): void {
  configuredAdapter = adapter;
}

function adapter(): VectorStoreAdapter {
  if (!configuredAdapter) {
    throw new Error("Vector store is not configured. Register a VectorStoreAdapter for the host vector database before indexing or retrieval.");
  }
  return configuredAdapter;
}

export const vectorStore = {
  search(projectId: string, query: string, limit: number): Promise<VectorSearchResult[]> {
    return adapter().search(projectId, query, limit);
  },
  rebuildProjectIndex(projectId: string, chunks: DocumentChunk[]): Promise<number> {
    return adapter().rebuildProjectIndex(projectId, chunks);
  },
};
