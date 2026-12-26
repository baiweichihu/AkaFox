/** Browser IndexedDB store for local replays (with in-memory fallback for tests). */

import type { ReplayAnalysisReport, SeatInfo } from "../types";

export interface StoredReplay {
  id: string;
  title: string;
  favorite?: boolean;
  notes: string;
  source: string;
  created_at: string;
  length: number;
  rule_set: string;
  rule_set_label: string;
  seed: number[] | null;
  seats: SeatInfo[];
  human_seat: number | null;
  scores: number[];
  ranks: number[];
  kyoku_count: number;
  has_all_hands: boolean;
  events: Record<string, unknown>[];
  analyses?: Record<string, ReplayAnalysisReport>;
}

const DB_NAME = "akafox_playground_local_v1";
const STORE_NAME = "replays";
const DB_VERSION = 1;

class MemoryReplayStore {
  private map = new Map<string, StoredReplay>();

  async list(): Promise<StoredReplay[]> {
    return Array.from(this.map.values()).sort((a, b) =>
      b.created_at.localeCompare(a.created_at),
    );
  }
  async get(id: string): Promise<StoredReplay | null> {
    const hit = this.map.get(id);
    return hit ? structuredClone(hit) : null;
  }
  async put(record: StoredReplay): Promise<void> {
    this.map.set(record.id, structuredClone(record));
  }
  async delete(id: string): Promise<boolean> {
    return this.map.delete(id);
  }
}

class IndexedDbReplayStore {
  private dbPromise: Promise<IDBDatabase> | null = null;

  private open(): Promise<IDBDatabase> {
    if (this.dbPromise) return this.dbPromise;
    this.dbPromise = new Promise<IDBDatabase>((resolve, reject) => {
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_NAME)) {
          db.createObjectStore(STORE_NAME, { keyPath: "id" });
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error ?? new Error("IndexedDB open failed"));
    });
    return this.dbPromise;
  }

  async list(): Promise<StoredReplay[]> {
    const db = await this.open();
    return new Promise<StoredReplay[]>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, "readonly");
      const req = tx.objectStore(STORE_NAME).getAll();
      req.onsuccess = () => {
        const rows = (req.result as StoredReplay[]) ?? [];
        rows.sort((a, b) => String(b.created_at ?? "").localeCompare(String(a.created_at ?? "")));
        resolve(rows);
      };
      req.onerror = () => reject(req.error ?? new Error("IndexedDB getAll failed"));
    });
  }

  async get(id: string): Promise<StoredReplay | null> {
    const db = await this.open();
    return new Promise<StoredReplay | null>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, "readonly");
      const req = tx.objectStore(STORE_NAME).get(id);
      req.onsuccess = () => resolve((req.result as StoredReplay | undefined) ?? null);
      req.onerror = () => reject(req.error ?? new Error("IndexedDB get failed"));
    });
  }

  async put(record: StoredReplay): Promise<void> {
    const db = await this.open();
    return new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, "readwrite");
      tx.objectStore(STORE_NAME).put(record);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error("IndexedDB put failed"));
    });
  }

  async delete(id: string): Promise<boolean> {
    const existing = await this.get(id);
    if (!existing) return false;
    const db = await this.open();
    return new Promise<boolean>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, "readwrite");
      tx.objectStore(STORE_NAME).delete(id);
      tx.oncomplete = () => resolve(true);
      tx.onerror = () => reject(tx.error ?? new Error("IndexedDB delete failed"));
    });
  }
}

export interface ReplayDb {
  list(): Promise<StoredReplay[]>;
  get(id: string): Promise<StoredReplay | null>;
  put(record: StoredReplay): Promise<void>;
  delete(id: string): Promise<boolean>;
}

export function createReplayDb(): ReplayDb {
  if (typeof indexedDB !== "undefined") {
    return new IndexedDbReplayStore();
  }
  return new MemoryReplayStore();
}
