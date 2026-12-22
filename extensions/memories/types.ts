export type MemoryScope = "global" | "local";

export type MemoryType = "core" | "regular";

export interface Memory {
  id: string; // "global:<uuid>" | "local:<uuid>"
  content: string;
  key?: string;
  type: MemoryType;
  timestamp: string;
}

export interface MemoryDraft {
  content: string;
  key?: string;
  type: MemoryType;
  scope: MemoryScope;
}

export interface MemoryCandidate extends MemoryDraft {
  rationale?: string;
}

export type MemoryChanges = Partial<Pick<Memory, "content" | "key" | "type">>;

export interface MemorySelectionParams {
  ids?: string[];
  keys?: string[];
  query?: string;
  scope?: MemoryScope | "both";
  type?: MemoryType | "both";
  limit?: number;
}
