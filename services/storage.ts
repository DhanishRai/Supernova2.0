import fs from "node:fs";
import path from "node:path";

type Stored = { value: unknown; projectId: string | null };

/** Process-local metadata adapter. Replace with the host application's durable repository adapter in deployment. */
class MemoryStorageAdapter {
  private tables = new Map<string, Map<string, Stored>>();

  get<T>(table: string, id: string): T | null {
    return (this.tables.get(table)?.get(id)?.value as T | undefined) ?? null;
  }

  listByProject<T>(table: string, projectId: string): T[] {
    return [...(this.tables.get(table)?.values() ?? [])]
      .filter((entry) => entry.projectId === projectId)
      .map((entry) => entry.value as T);
  }

  upsert<T>(table: string, id: string, value: T, projectId?: string): void {
    let records = this.tables.get(table);
    if (!records) this.tables.set(table, (records = new Map()));
    const old = records.get(id);
    records.set(id, { value, projectId: projectId ?? old?.projectId ?? null });
  }

  delete(table: string, id: string): void {
    this.tables.get(table)?.delete(id);
  }

  resolveSafeUploadPath(filename: string): string {
    const root = path.resolve(process.env.KNOWLYTIX_DATA_DIR || ".knowlytix", "uploads");
    fs.mkdirSync(root, { recursive: true });
    const safe = path.basename(filename);
    if (!safe || safe === "." || safe === "..") throw new Error("Invalid upload filename.");
    const resolved = path.resolve(root, safe);
    if (!resolved.startsWith(root + path.sep)) throw new Error("Upload path is outside the configured upload directory.");
    return resolved;
  }
}

export const storage = new MemoryStorageAdapter();
