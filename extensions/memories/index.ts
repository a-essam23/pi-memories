/**
 * Memories Extension
 *
 * Persistent, cross-session memory system for pi. The LLM proactively saves
 * concise notes about user preferences, project conventions, and personal
 * facts. Core memories are auto-injected into the system prompt on every turn.
 *
 * Memory model:
 *   type:  "core" (always loaded) | "regular" (on-demand recall)
 *   scope: "global" (all projects) | "local" (this project only)
 *   location exclusions: selected global memories can be disabled for one exact cwd
 *
 * Storage:
 *   global -> ~/.pi/agent/configs/memories.json
 *   local  -> <cwd>/.pi/memories.json
 *   exclusions -> <cwd>/.pi/memory-settings.json (never inherited by subdirectories)
 *
 * Tools:     save_memory, list_memories, read_memories, delete_memory, update_memory
 * Commands:  /memories (view all), /memory add (quick add), /memory scan (review session-derived candidates)
 * Widget:    Shows live memory counts below the editor
 */

import type { AgentMessage } from "@earendil-works/pi-agent-core";
import {
  BorderedLoader,
  convertToLlm,
  getAgentDir,
  getSettingsListTheme,
  serializeConversation,
  withFileMutationQueue,
  type ExtensionAPI,
  type ExtensionCommandContext,
  type ExtensionContext,
  type SessionEntry,
  type Theme,
} from "@earendil-works/pi-coding-agent";
import { StringEnum, type AssistantMessage, type Message, type ThinkingLevel } from "@earendil-works/pi-ai";
import { Container, Key, matchesKey, type SettingItem, SettingsList, Text, truncateToWidth, wrapTextWithAnsi } from "@earendil-works/pi-tui";
import { Type } from "typebox";
import * as fs from "node:fs";
import * as path from "node:path";
import { randomUUID } from "node:crypto";
import {
  MEMORY_SAVE_GUIDELINES,
  MEMORY_SCAN_SYSTEM_PROMPT,
  SCOPE_LABELS,
  SEARCH_STOPWORDS,
  SEARCH_TECH_TOKENS,
} from "./constants.ts";
import {
  isGlobalMemoryDisabled,
  loadMemorySettings,
  setGlobalMemoryDisabled,
  type MemorySettings,
} from "./settings.ts";
import type {
  Memory,
  MemoryCandidate,
  MemoryChanges,
  MemoryDraft,
  MemoryScope,
  MemorySelectionParams,
  MemoryType,
} from "./types.ts";

// ═══════════════════════════════════════════════════════════════════════════════
// Storage
// ═══════════════════════════════════════════════════════════════════════════════

const MEMORY_FILES: Record<MemoryScope, (cwd: string) => string> = {
  global: () => path.join(getAgentDir(), "configs", "memories.json"),
  local: (cwd) => path.join(cwd, ".pi", "memories.json"),
};

let cache: Record<MemoryScope, Memory[]> = { global: [], local: [] };
let memorySettings: MemorySettings = { disabledGlobalMemoryIds: [] };
let sessionNewCount = 0; // memories added this session

function readMemoryFile(filePath: string): Memory[] {
  if (!fs.existsSync(filePath)) return [];
  let memories: unknown;
  try {
    memories = JSON.parse(fs.readFileSync(filePath, "utf-8"));
  } catch (error) {
    throw new Error(`Could not read ${filePath}: ${(error as Error).message}`);
  }
  if (!Array.isArray(memories)) throw new Error(`${filePath} does not hold a list of memories`);
  return memories as Memory[];
}

function reloadAll(cwd: string): void {
  cache = {
    global: readMemoryFile(MEMORY_FILES.global(cwd)),
    local: readMemoryFile(MEMORY_FILES.local(cwd)),
  };
  memorySettings = loadMemorySettings(cwd);
}

async function changeMemories<T>(cwd: string, scope: MemoryScope, change: (memories: Memory[]) => T): Promise<T> {
  const filePath = MEMORY_FILES[scope](cwd);
  return withFileMutationQueue(filePath, async () => {
    reloadAll(cwd);
    const memories = cache[scope];
    const result = change(memories);
    fs.mkdirSync(path.dirname(filePath), { recursive: true });
    fs.writeFileSync(filePath, JSON.stringify(memories, null, 2), "utf-8");
    return result;
  });
}

function makeId(scope: MemoryScope): string {
  return `${scope}:${randomUUID()}`;
}

function scopeOf(memory: Memory): MemoryScope {
  return memory.id.startsWith("global:") ? "global" : "local";
}

function scopeFromId(id: string): MemoryScope {
  const scope = id.match(/^(global|local):./)?.[1];
  if (!scope) throw new Error(`Invalid memory ID "${id}". IDs look like "global:<uuid>" or "local:<uuid>".`);
  return scope as MemoryScope;
}

function indexOfMemory(memories: Memory[], id: string): number {
  const index = memories.findIndex((memory) => memory.id === id);
  if (index === -1) throw new Error(`Memory "${id}" not found.`);
  return index;
}

async function addMemory(ctx: ExtensionContext, draft: MemoryDraft): Promise<Memory> {
  const memory: Memory = {
    id: makeId(draft.scope),
    content: draft.content.trim(),
    key: draft.key?.trim() || undefined,
    type: draft.type,
    timestamp: new Date().toISOString(),
  };
  await changeMemories(ctx.cwd, draft.scope, (memories) => {
    assertValidMemory(memory);
    assertNotDuplicate(memory);
    memories.push(memory);
  });
  sessionNewCount++;
  refreshStatus(ctx);
  return memory;
}

async function updateMemory(cwd: string, id: string, changes: MemoryChanges): Promise<Memory> {
  return changeMemories(cwd, scopeFromId(id), (memories) => {
    const index = indexOfMemory(memories, id);
    const updated: Memory = { ...memories[index]!, ...changes };
    assertValidMemory(updated);
    if (changes.content !== undefined || changes.key !== undefined) assertNotDuplicate(updated);
    memories[index] = updated;
    return updated;
  });
}

async function removeMemory(cwd: string, id: string): Promise<Memory> {
  const removed = await changeMemories(cwd, scopeFromId(id), (memories) => {
    const [memory] = memories.splice(indexOfMemory(memories, id), 1);
    return memory!;
  });
  setGlobalMemoryDisabled(cwd, id, false);
  return removed;
}

async function moveMemory(cwd: string, id: string, toScope: MemoryScope): Promise<Memory> {
  const moved = await changeMemories(cwd, toScope, (memories) => {
    const source = cache[scopeFromId(id)];
    const copy: Memory = { ...source[indexOfMemory(source, id)]!, id: makeId(toScope) };
    assertValidMemory(copy);
    memories.push(copy);
    return copy;
  });
  await removeMemory(cwd, id);
  return moved;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Search and duplicates
// ═══════════════════════════════════════════════════════════════════════════════

function normalizeSearchText(value: string): string {
  return value.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
}

function queryTokens(query?: string): string[] {
  if (!query) return [];
  const raw = normalizeSearchText(query).split(/\s+/).filter(Boolean);
  const meaningful = raw.filter((token) => (token.length > 2 || SEARCH_TECH_TOKENS.has(token)) && (!SEARCH_STOPWORDS.has(token) || SEARCH_TECH_TOKENS.has(token)));
  const tokens = meaningful.length > 0 ? meaningful : raw.filter((token) => token.length > 1);
  return [...new Set(tokens)];
}

function bigrams(text: string): Set<string> {
  const pairs = new Set<string>();
  for (let i = 0; i < text.length - 1; i++) pairs.add(text.slice(i, i + 2));
  return pairs;
}

// Dice coefficient on character bigrams
function diceSimilarity(a: string, b: string): number {
  if (a === b) return 1;
  const left = bigrams(a);
  const right = bigrams(b);
  if (left.size === 0 || right.size === 0) return 0;
  let overlap = 0;
  for (const pair of left) if (right.has(pair)) overlap++;
  return (2 * overlap) / (left.size + right.size);
}

function tokenWordScore(token: string, word: string): number {
  if (token === word) return 1;
  if (word.startsWith(token)) return 0.9;
  if (token.length >= 3 && word.includes(token)) return 0.75;
  return diceSimilarity(token, word);
}

function memorySearchScore(memory: Memory, tokens: string[]): number {
  if (tokens.length === 0) return 1;

  const key = normalizeSearchText(memory.key ?? "");
  const content = normalizeSearchText(memory.content);
  const haystack = `${key} ${content}`.trim();
  const words = haystack.split(/\s+/).filter(Boolean);
  const query = tokens.join(" ");

  let score = 0;
  if (key && key === query) score += 20;
  if (key && key.includes(query)) score += 12;
  if (content.includes(query)) score += 8;

  let matched = 0;
  for (const token of tokens) {
    let best = 0;
    for (const word of words) {
      const wordScore = tokenWordScore(token, word);
      if (wordScore > best) best = wordScore;
    }

    if (key.split(/\s+/).includes(token)) best += 0.4;
    if (best >= 0.65) {
      matched++;
      score += Math.min(best, 1.25);
    }
  }

  if (matched === 0) return -1;

  const coverage = matched / tokens.length;
  // Long natural-language queries should not fail because of extra words, but
  // they still need either decent coverage or at least two meaningful hits.
  if (tokens.length === 1 && coverage < 1) return -1;
  if (tokens.length > 1 && coverage < 0.3 && matched < 2) return -1;

  return score + coverage * 3 + matched * 0.35;
}

function selectMemories(params: MemorySelectionParams): { results: Memory[]; total: number } {
  const scope = params.scope ?? "both";
  const type = params.type ?? "both";
  const limit = params.limit ?? 0; // 0 = no limit
  const ids = new Set(params.ids ?? []);
  const keys = new Set(params.keys ?? []);
  const tokens = queryTokens(params.query);

  let matches = allMemories().filter((memory) => {
    if (scope !== "both" && scopeOf(memory) !== scope) return false;
    if (type !== "both" && memory.type !== type) return false;
    if (ids.size > 0 || keys.size > 0) {
      return ids.has(memory.id) || (memory.key !== undefined && keys.has(memory.key));
    }
    return true;
  });

  if (tokens.length > 0) {
    matches = matches
      .map((memory) => ({ memory, score: memorySearchScore(memory, tokens) }))
      .filter((entry) => entry.score >= 0)
      .sort((a, b) => b.score - a.score)
      .map((entry) => entry.memory);
  } else {
    matches.sort((a, b) => new Date(b.timestamp).getTime() - new Date(a.timestamp).getTime());
  }

  return { results: limit > 0 ? matches.slice(0, limit) : matches, total: matches.length };
}

function memoryKey(memory: Memory): string {
  return memory.key ?? memory.id;
}

function findDuplicateMemory(candidate: { content: string; key?: string }, memories: Memory[]): Memory | undefined {
  const candidateText = candidate.content.trim().toLowerCase();
  return memories.find((memory) => {
    if (candidate.key && memory.key === candidate.key) return true;
    return diceSimilarity(candidateText, memory.content.trim().toLowerCase()) >= 0.82;
  });
}

function assertValidMemory(memory: Memory): void {
  if (!memory.content) throw new Error("Content is required");
  if (memory.type === "core" && scopeOf(memory) !== "global") {
    throw new Error("Core memories must be global; project memories must be regular.");
  }
}

function assertNotDuplicate(memory: Memory): void {
  const others = allMemories().filter((other) => other.id !== memory.id);
  const duplicate = findDuplicateMemory(memory, others);
  if (duplicate) throw new Error(`Similar memory already exists: ${memoryKey(duplicate)}`);
}

function dedupeMemoryCandidates(candidates: MemoryCandidate[], memories: Memory[]): MemoryCandidate[] {
  const accepted: MemoryCandidate[] = [];
  const known = [...memories];
  for (const candidate of candidates) {
    if (findDuplicateMemory(candidate, known)) continue;
    accepted.push(candidate);
    known.push({
      id: `${candidate.scope}:candidate`,
      content: candidate.content,
      key: candidate.key,
      type: candidate.type,
      timestamp: "",
    });
  }
  return accepted;
}

// ═══════════════════════════════════════════════════════════════════════════════
// Conversation scan
// ═══════════════════════════════════════════════════════════════════════════════

type ScanModel = NonNullable<ExtensionCommandContext["model"]>;

function responseText(response: AssistantMessage): string {
  return response.content
    .filter((content): content is { type: "text"; text: string } => content.type === "text")
    .map((content) => content.text)
    .join("\n")
    .trim();
}

function parseJsonArray(text: string): unknown[] {
  const trimmed = text.trim().replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, "");

  // Find the first `[` that starts a JSON array (not text like "[Assistant" or "[Some label]").
  // A JSON array starts with `[` followed by whitespace then `{`, `"`, `]`, or a JSON primitive.
  let start = -1;
  for (let i = 0; i < trimmed.length; i++) {
    if (trimmed[i] !== "[") continue;
    const after = trimmed.slice(i + 1).trimStart();
    if (!after || after[0] === "{" || after[0] === '"' || after[0] === "[" || after[0] === "]" || after[0] === "t" || after[0] === "f" || after[0] === "n" || "0123456789-".includes(after[0])) {
      start = i;
      break;
    }
    // If `[` is followed by a capital letter ("[Label", "[Assistant"), skip it.
  }
  if (start < 0) return [];

  const end = trimmed.lastIndexOf("]");
  if (end < start) return [];

  try {
    const parsed = JSON.parse(trimmed.slice(start, end + 1));
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function isMemoryCandidate(value: unknown): value is MemoryCandidate {
  if (!value || typeof value !== "object") return false;
  const candidate = value as Partial<MemoryCandidate>;
  return (
    typeof candidate.content === "string" &&
    candidate.content.trim().length > 0 &&
    (candidate.key === undefined || typeof candidate.key === "string") &&
    (candidate.scope === "global" || candidate.scope === "local") &&
    (candidate.type === "regular" || (candidate.type === "core" && candidate.scope === "global")) &&
    (candidate.rationale === undefined || typeof candidate.rationale === "string")
  );
}

async function generateWithLoader<T>(
  ctx: ExtensionContext,
  label: string,
  fn: (signal: AbortSignal) => Promise<T | null>,
): Promise<T | null> {
  const result = await ctx.ui.custom<
    | { ok: true; value: T }
    | { ok: false; error: string }
    | null
  >((tui, theme, _keybindings, done) => {
    const loader = new BorderedLoader(tui, theme, `${label}...`);
    loader.onAbort = () => done(null);

    fn(loader.signal)
      .then((value) => done(value === null ? null : { ok: true, value }))
      .catch((error) => {
        console.error(`${label} failed:`, error);
        done({ ok: false, error: (error as Error).message });
      });

    return loader;
  });

  if (result === null) return null;
  if (!result.ok) throw new Error(result.error);
  return result.value;
}

async function generateMemoryCandidates(input: {
  ctx: ExtensionContext;
  model: ScanModel;
  conversationText: string;
  existingMemories: Memory[];
  signal: AbortSignal;
  reasoning?: ThinkingLevel;
}): Promise<MemoryCandidate[] | null> {
  const existing = input.existingMemories
    .map((memory) => `- [${scopeOf(memory)}/${memory.type}] ${memory.key ?? ""}: ${memory.content}`)
    .join("\n");
  const policy = MEMORY_SAVE_GUIDELINES.map((line) => `- ${line}`).join("\n");
  const userMessage: Message = {
    role: "user",
    content: [
      {
        type: "text",
        text: `## Memory Save Policy\n\n${policy}\n\n## Existing Memories\n\n${existing || "(none)"}\n\n## Conversation History\n\n${input.conversationText}`,
      },
    ],
    timestamp: Date.now(),
  };

  const response = await input.ctx.modelRegistry
    .streamSimple(
      input.model,
      { systemPrompt: MEMORY_SCAN_SYSTEM_PROMPT, messages: [userMessage] },
      { signal: input.signal, reasoning: input.reasoning },
    )
    .result();

  if (response.stopReason === "aborted") return null;
  if (response.stopReason === "error") throw new Error(response.errorMessage ?? "Memory scan failed");

  return parseJsonArray(responseText(response)).filter(isMemoryCandidate).slice(0, 8);
}

async function reviewMemoryCandidates(ctx: ExtensionContext, candidates: MemoryCandidate[]): Promise<MemoryCandidate[] | null> {
  if (candidates.length === 0) return [];

  const selected = new Map(candidates.map((_candidate, index) => [String(index), "skip"]));
  const items: SettingItem[] = candidates.map((candidate, index) => ({
    id: String(index),
    label: `[${candidate.scope}/${candidate.type}] ${candidate.key ?? "memory"}`,
    description: `${candidate.content}${candidate.rationale ? `\nWhy: ${candidate.rationale}` : ""}`,
    currentValue: "skip",
    values: ["skip", "save"],
  }));

  const result = await ctx.ui.custom<"done">((tui, theme, _keybindings, done) => {
    const container = new Container();
    container.addChild(new Text(theme.fg("accent", theme.bold("Memory candidates")), 1, 1));
    container.addChild(new Text(theme.fg("muted", "Toggle candidates to save. Close with Escape when done."), 1, 0));

    const settings = new SettingsList(
      items,
      Math.min(items.length + 4, 16),
      getSettingsListTheme(),
      (id, newValue) => selected.set(id, newValue),
      () => done("done"),
      { enableSearch: true },
    );
    container.addChild(settings);

    return {
      render: (width) => container.render(width),
      invalidate: () => container.invalidate(),
      handleInput: (data) => settings.handleInput?.(data),
    };
  });

  if (result !== "done") return null;
  return candidates.filter((_candidate, index) => selected.get(String(index)) === "save");
}

async function scanConversationForMemories(input: {
  ctx: ExtensionContext;
  model: ScanModel;
  conversationText: string;
  reasoning?: ThinkingLevel;
}): Promise<{ savedCount: number; candidateCount: number } | null> {
  reloadAll(input.ctx.cwd);
  const candidates = await generateWithLoader(input.ctx, "Scanning memories", (signal) =>
    generateMemoryCandidates({ ...input, existingMemories: allMemories(), signal }),
  );

  if (candidates === null) return null;
  const filtered = dedupeMemoryCandidates(candidates, allMemories());
  const selected = await reviewMemoryCandidates(input.ctx, filtered);
  if (selected === null) return null;

  for (const candidate of selected) await addMemory(input.ctx, candidate);

  return { savedCount: selected.length, candidateCount: filtered.length };
}

function entryToMessage(entry: SessionEntry): AgentMessage | undefined {
  if (entry.type === "message") return entry.message;
  if (entry.type === "compaction") {
    return {
      role: "compactionSummary",
      summary: entry.summary,
      tokensBefore: entry.tokensBefore,
      timestamp: new Date(entry.timestamp).getTime(),
    };
  }
  return undefined;
}

function getScanMessages(branch: SessionEntry[]): AgentMessage[] {
  return branch.map(entryToMessage).filter((message) => message !== undefined);
}

function formatMemoryList(memories: Memory[], total: number): string {
  if (memories.length === 0) return "No memories found.";
  const lines = memories.map((memory) => `- ${memoryKey(memory)} [${scopeOf(memory)}, ${memory.type}]`);
  const suffix = total > memories.length ? ` (of ${total} total)` : "";
  return `${memories.length} memories${suffix}:\n\n${lines.join("\n")}`;
}

function formatMemoryContent(memories: Memory[], total: number): string {
  if (memories.length === 0) return "No memories found.";
  const lines = memories.map((memory) => {
    const badges = `[${scopeOf(memory)}] [${memory.type}]${memory.key ? ` [${memory.key}]` : ""}`;
    return `- \`${memory.id}\` ${badges}: ${memory.content}`;
  });
  const suffix = total > memories.length ? ` (of ${total} total)` : "";
  return `${memories.length} memories${suffix}:\n\n${lines.join("\n")}`;
}

function storedMemories(): Memory[] {
  return [...cache.global, ...cache.local];
}

function allMemories(): Memory[] {
  return [
    ...cache.global.filter((memory) => !isGlobalMemoryDisabled(memorySettings, memory.id)),
    ...cache.local,
  ];
}

function stats() {
  const active = allMemories();
  const core = active.filter((memory) => memory.type === "core").length;
  return {
    core,
    regular: active.length - core,
    disabled: storedMemories().length - active.length,
    total: active.length,
  };
}

function findGlobalMemories(identifier: string): Memory[] {
  const exact = cache.global.find((memory) => memory.id === identifier);
  return exact ? [exact] : cache.global.filter((memory) => memory.key === identifier);
}

// ═══════════════════════════════════════════════════════════════════════════════
// Widget
// ═══════════════════════════════════════════════════════════════════════════════

function renderStatus(theme: Theme, newCount: number): string {
  const s = stats();
  const parts: string[] = [];

  if (s.core > 0) parts.push(theme.fg("accent", `${s.core} core`));
  if (s.regular > 0) parts.push(theme.fg("muted", `${s.regular} regular`));
  if (s.total === 0) return "";

  let line = theme.fg("dim", "[MEMORIES]") + " " + parts.join(" · ");

  if (newCount > 0) {
    line += "  " + theme.fg("muted", `+${newCount}`);
  }

  return line;
}

function refreshStatus(ctx: ExtensionContext): void {
  if (!ctx.hasUI) return;
  ctx.ui.setStatus("memories", renderStatus(ctx.ui.theme, sessionNewCount) || undefined);
}

// ═══════════════════════════════════════════════════════════════════════════════
// System prompt injection
// ═══════════════════════════════════════════════════════════════════════════════

function buildMemoriesSection(): string {
  const all = allMemories();
  const cores = all.filter((m) => m.type === "core");
  const lines: string[] = [];
  lines.push("## Memories");

  // Core memories in full
  if (cores.length > 0) {
    lines.push("Core memories:");
    for (const m of cores) {
      lines.push(`- ${m.content}`);
    }
    lines.push("");
  }

  // Compact index of all memory keys (for awareness + duplicate prevention)
  const keys = [...new Set(all.map((m) => m.key).filter(Boolean))];
  if (keys.length > 0) {
    lines.push(`Saved memory keys: ${keys.join(", ")}`);
    lines.push("");
  }

  lines.push("Memory policy:");
  lines.push("- Before building or debugging, check relevant memories first.");
  for (const guideline of MEMORY_SAVE_GUIDELINES) {
    lines.push(`- ${guideline}`);
  }
  lines.push("When the save criteria are met, call save_memory before the final answer.");
  lines.push("Call save_memory, list_memories, read_memories, update_memory and delete_memory from codemode scripts.");

  return lines.join("\n");
}

// ═══════════════════════════════════════════════════════════════════════════════
// Tool schemas
// ═══════════════════════════════════════════════════════════════════════════════

const SaveParams = Type.Object({
  content: Type.String({
    description:
      "The memory to save. Must be extremely concise — one short sentence.",
  }),
  key: Type.Optional(
    Type.String({
      description:
        "Category key (e.g. 'coding-style', 'tools', 'personal', 'project-convention')",
    }),
  ),
  type: Type.Optional(
    StringEnum(["core", "regular"] as const, {
      description:
        "core = always loaded into system prompt. regular = only on recall. Default: regular.",
    }),
  ),
  scope: Type.Optional(
    StringEnum(["global", "local"] as const, {
      description:
        "global = applies everywhere. local = this project only. Default: local.",
    }),
  ),
});

const ListParams = Type.Object({
  query: Type.Optional(
    Type.String({
      description: "Fuzzy search term — tokens are matched against content and key",
    }),
  ),
  key: Type.Optional(
    Type.String({
      description: "Filter by exact key/title/slug",
    }),
  ),
  scope: Type.Optional(
    StringEnum(["global", "local", "both"] as const, {
      description: "Which scopes to list. Default: both.",
    }),
  ),
  type: Type.Optional(
    StringEnum(["core", "regular", "both"] as const, {
      description: "Which memory types to list. Default: both.",
    }),
  ),
  limit: Type.Optional(
    Type.Number({
      description: "Max results to return. Default: 0 (no cap).",
    }),
  ),
});

const ReadParams = Type.Object({
  ids: Type.Optional(
    Type.Array(Type.String(), {
      description: "Memory IDs to read",
    }),
  ),
  keys: Type.Optional(
    Type.Array(Type.String(), {
      description: "Memory keys/titles/slugs to read",
    }),
  ),
  query: Type.Optional(
    Type.String({
      description: "Fuzzy search term — tokens are matched against content and key",
    }),
  ),
  scope: Type.Optional(
    StringEnum(["global", "local", "both"] as const, {
      description: "Which scopes to read. Default: both.",
    }),
  ),
  type: Type.Optional(
    StringEnum(["core", "regular", "both"] as const, {
      description: "Which memory types to read. Default: both.",
    }),
  ),
  limit: Type.Optional(
    Type.Number({
      description: "Max results to return. Default: 0 (no cap).",
    }),
  ),
}, { additionalProperties: false });

const DeleteParams = Type.Object({
  id: Type.Optional(
    Type.String({
      description: "Memory ID to delete (e.g. 'global:abc123')",
    }),
  ),
  key: Type.Optional(
    Type.String({
      description: "Delete by key/category instead of ID. Deletes all matching.",
    }),
  ),
  scope: Type.Optional(
    StringEnum(["global", "local", "both"] as const, {
      description:
        "Which scope to search when deleting by key. Default: both.",
    }),
  ),
});

const UpdateParams = Type.Object({
  id: Type.String({
    description: "Memory ID to update",
  }),
  content: Type.Optional(
    Type.String({
      description: "New content",
    }),
  ),
  key: Type.Optional(
    Type.String({
      description: "New key/category",
    }),
  ),
  type: Type.Optional(
    StringEnum(["core", "regular"] as const, {
      description: "New type",
    }),
  ),
});

// ═══════════════════════════════════════════════════════════════════════════════
// TUI component for /memories
// ═══════════════════════════════════════════════════════════════════════════════

class MemoriesList {
  private memories: Memory[];
  private theme: Theme;
  private ctx: ExtensionContext;
  private requestRender: () => void;
  private onClose: () => void;
  private selected = 0;
  private expanded = new Set<string>();
  private pendingDeleteId: string | undefined;
  private message: string | undefined;

  constructor(options: {
    memories: Memory[];
    theme: Theme;
    ctx: ExtensionContext;
    requestRender: () => void;
    onClose: () => void;
  }) {
    this.memories = this.orderMemories(options.memories);
    this.theme = options.theme;
    this.ctx = options.ctx;
    this.requestRender = options.requestRender;
    this.onClose = options.onClose;
  }

  invalidate(): void {}

  private orderMemories(memories: Memory[]): Memory[] {
    const rank = (m: Memory) => {
      const scopeRank = m.id.startsWith("global:") ? 0 : 2;
      const typeRank = m.type === "core" ? 0 : 1;
      return scopeRank + typeRank;
    };
    return [...memories].sort((a, b) => {
      const byRank = rank(a) - rank(b);
      if (byRank !== 0) return byRank;
      return new Date(b.timestamp).getTime() - new Date(a.timestamp).getTime();
    });
  }

  private reload(selectId?: string): void {
    reloadAll(this.ctx.cwd);
    this.memories = this.orderMemories(storedMemories());
    const index = this.memories.findIndex((memory) => memory.id === selectId);
    this.selected = index !== -1 ? index : Math.max(0, Math.min(this.selected, this.memories.length - 1));
  }

  private async run(action: () => string | Promise<string>): Promise<void> {
    try {
      this.message = await action();
    } catch (error) {
      this.message = (error as Error).message;
    }
    refreshStatus(this.ctx);
    this.requestRender();
  }

  private selectedMemory(): Memory | undefined {
    return this.memories[this.selected];
  }

  private toggleDisabled(memory: Memory): string {
    if (scopeOf(memory) !== "global") return "Only global memories can be disabled here";

    const disabled = !isGlobalMemoryDisabled(memorySettings, memory.id);
    setGlobalMemoryDisabled(this.ctx.cwd, memory.id, disabled);
    this.reload(memory.id);
    return `${disabled ? "Disabled" : "Enabled"} ${memoryKey(memory)} here`;
  }

  private async deleteMemory(id: string): Promise<string> {
    const removed = await removeMemory(this.ctx.cwd, id);
    this.expanded.delete(id);
    this.reload();
    return `Deleted ${memoryKey(removed)}`;
  }

  private async toggleType(memory: Memory): Promise<string> {
    const type: MemoryType = memory.type === "core" ? "regular" : "core";
    const updated = await updateMemory(this.ctx.cwd, memory.id, { type });
    this.reload(updated.id);
    return `Changed ${memoryKey(updated)} to ${type}`;
  }

  private async switchScope(memory: Memory): Promise<string> {
    const toScope: MemoryScope = scopeOf(memory) === "global" ? "local" : "global";
    const moved = await moveMemory(this.ctx.cwd, memory.id, toScope);
    if (this.expanded.delete(memory.id)) this.expanded.add(moved.id);
    this.reload(moved.id);
    return `Moved ${memoryKey(moved)} to ${SCOPE_LABELS[toScope]}`;
  }

  handleInput(data: string): void {
    if (this.pendingDeleteId) {
      if (matchesKey(data, "y") || data === "Y") {
        const id = this.pendingDeleteId;
        this.pendingDeleteId = undefined;
        void this.run(() => this.deleteMemory(id));
        return;
      }
      if (
        matchesKey(data, "n") ||
        data === "N" ||
        matchesKey(data, Key.escape) ||
        matchesKey(data, Key.ctrl("c"))
      ) {
        this.pendingDeleteId = undefined;
        this.message = "Delete cancelled";
        this.requestRender();
        return;
      }
      return;
    }

    if (matchesKey(data, Key.escape) || matchesKey(data, Key.ctrl("c")) || matchesKey(data, "q")) {
      this.onClose();
      return;
    }

    if (matchesKey(data, Key.up) || matchesKey(data, "k")) {
      this.selected = Math.max(0, this.selected - 1);
      this.message = undefined;
      this.requestRender();
      return;
    }

    if (matchesKey(data, Key.down) || matchesKey(data, "j")) {
      this.selected = Math.min(Math.max(0, this.memories.length - 1), this.selected + 1);
      this.message = undefined;
      this.requestRender();
      return;
    }

    if (matchesKey(data, Key.enter) || matchesKey(data, Key.space)) {
      const memory = this.selectedMemory();
      if (memory) {
        if (this.expanded.has(memory.id)) this.expanded.delete(memory.id);
        else this.expanded.add(memory.id);
        this.message = undefined;
        this.requestRender();
      }
      return;
    }

    if (matchesKey(data, "d")) {
      const memory = this.selectedMemory();
      if (memory) {
        this.pendingDeleteId = memory.id;
        this.message = undefined;
        this.requestRender();
      }
      return;
    }

    if (matchesKey(data, "r")) {
      void this.run(() => {
        this.reload();
        return "Reloaded memories";
      });
      return;
    }

    const memory = this.selectedMemory();
    if (!memory) return;
    if (matchesKey(data, "t")) void this.run(() => this.toggleType(memory));
    if (matchesKey(data, "x")) void this.run(() => this.toggleDisabled(memory));
    if (matchesKey(data, "s")) void this.run(() => this.switchScope(memory));
  }

  render(width: number): string[] {
    const th = this.theme;
    const lines: string[] = [];

    lines.push("");
    const title = th.fg("accent", " Memories ");
    const header =
      th.fg("borderMuted", "─".repeat(3)) +
      title +
      th.fg("borderMuted", "─".repeat(Math.max(0, width - 13)));
    lines.push(truncateToWidth(header, width));
    lines.push(
      truncateToWidth(
        `  ${th.fg("dim", "↑/↓/j/k select · Enter expand · t core/regular · s local/global · x disable/enable global · d delete · r reload · q close")}`,
        width,
      ),
    );
    lines.push("");

    if (this.memories.length === 0) {
      lines.push(
        truncateToWidth(
          `  ${th.fg("dim", "No memories yet. The agent will save them as you work.")}`,
          width,
        ),
      );
    }

    let previousGroup = "";
    for (const [index, memory] of this.memories.entries()) {
      const scope = scopeOf(memory);
      const group = `${scope === "global" ? "Global" : "Project"} · ${memory.type === "core" ? "Core" : "Regular"}`;
      if (group !== previousGroup) {
        if (previousGroup) lines.push("");
        const color = memory.type === "core" ? (s: string) => th.fg("accent", th.bold(s)) : (s: string) => th.fg("muted", s);
        lines.push(truncateToWidth(`  ${color(group)}`, width));
        previousGroup = group;
      }

      const selected = index === this.selected;
      const marker = selected ? th.fg("accent", ">") : " ";
      const key = memory.key ?? memory.id.split(":")[1]!.slice(0, 8);
      const disabled = scope === "global" && isGlobalMemoryDisabled(memorySettings, memory.id);
      const badges = th.fg("dim", `[${scope}${disabled ? " disabled" : ""} ${memory.type}]`);
      const label = `${marker} ${badges} ${th.bold(key)}`;
      const expanded = this.expanded.has(memory.id);

      if (expanded) {
        lines.push(truncateToWidth(`  ${label}`, width));
        lines.push(truncateToWidth(`      ${th.fg("dim", `id: ${memory.id}`)}`, width));
        lines.push(truncateToWidth(`      ${th.fg("dim", `saved: ${memory.timestamp}`)}`, width));
        for (const line of wrapTextWithAnsi(memory.content, Math.max(10, width - 6))) {
          lines.push(truncateToWidth(`      ${line}`, width));
        }
      } else {
        const previewWidth = Math.max(10, width - 8);
        const preview = truncateToWidth(memory.content, previewWidth);
        lines.push(truncateToWidth(`  ${label}  ${preview}`, width));
      }
    }

    lines.push("");
    if (this.pendingDeleteId) {
      const memory = this.selectedMemory();
      const name = memory ? memoryKey(memory) : this.pendingDeleteId;
      lines.push(truncateToWidth(`  ${th.fg("error", `Delete ${name}?`)} ${th.fg("dim", "y/N")}`, width));
    } else if (this.message) {
      lines.push(truncateToWidth(`  ${th.fg("muted", this.message)}`, width));
    }
    lines.push(
      truncateToWidth(
        `  ${th.fg("dim", `Total: ${this.memories.length}`)}`,
        width,
      ),
    );
    lines.push("");

    return lines;
  }
}

class MemoriesPreview {
  private section: string;
  private theme: Theme;
  private onClose: () => void;

  constructor(section: string, theme: Theme, onClose: () => void) {
    this.section = section;
    this.theme = theme;
    this.onClose = onClose;
  }

  invalidate(): void {}

  handleInput(data: string): void {
    if (matchesKey(data, Key.escape) || matchesKey(data, Key.ctrl("c")) || matchesKey(data, "q")) {
      this.onClose();
    }
  }

  render(width: number): string[] {
    const th = this.theme;
    const lines: string[] = [];

    lines.push("");
    const title = th.fg("accent", " Memories Prompt Preview ");
    const header =
      th.fg("borderMuted", "─".repeat(3)) +
      title +
      th.fg("borderMuted", "─".repeat(Math.max(0, width - 27)));
    lines.push(truncateToWidth(header, width));
    lines.push(truncateToWidth(`  ${th.fg("dim", "This is appended to the system prompt by the memories extension. · q close")}`, width));
    lines.push("");

    for (const rawLine of this.section.split("\n")) {
      if (rawLine.length === 0) {
        lines.push("");
        continue;
      }
      for (const line of wrapTextWithAnsi(rawLine, Math.max(10, width - 4))) {
        lines.push(truncateToWidth(`  ${line}`, width));
      }
    }

    lines.push("");
    return lines;
  }
}

// ═══════════════════════════════════════════════════════════════════════════════
// Extension entry point
// ═══════════════════════════════════════════════════════════════════════════════

function textResult(text: string) {
  return { content: [{ type: "text" as const, text }], details: undefined };
}

type ServiceRequest = {
  id: string;
  action: string;
  conversationText: string;
  model: ScanModel;
  reasoning?: ThinkingLevel;
};

// The handoff extension asks for these over pi.events.
const SERVICE_ACTIONS: Record<string, (ctx: ExtensionContext, request: ServiceRequest) => Promise<object>> = {
  list: async (ctx) => {
    reloadAll(ctx.cwd);
    return { memories: allMemories() };
  },
  "scan-text": async (ctx, { model, conversationText, reasoning }) => {
    const result = await scanConversationForMemories({ ctx, model, conversationText, reasoning });
    return result ?? { savedCount: 0, candidateCount: 0, cancelled: true };
  },
};

export default function (pi: ExtensionAPI) {
  // ── Session lifecycle ──────────────────────────────────────────────────

  let sessionCtx: ExtensionContext | undefined;

  pi.events.on("memories:request:v2", async (raw) => {
    const request = raw as ServiceRequest;
    const respond = (response: object) => pi.events.emit(`memories:response:${request.id}`, response);
    try {
      const action = SERVICE_ACTIONS[request.action];
      if (!action || !sessionCtx) throw new Error(`Cannot run memories action "${request.action}"`);
      respond({ ok: true, ...(await action(sessionCtx, request)) });
    } catch (error) {
      respond({ ok: false, error: (error as Error).message });
    }
  });

  pi.on("session_start", async (_event, ctx) => {
    sessionCtx = ctx;
    sessionNewCount = 0;
    reloadAll(ctx.cwd);
    refreshStatus(ctx);
  });

  pi.on("session_shutdown", (_event, ctx) => {
    if (ctx.hasUI) ctx.ui.setStatus("memories", undefined);
  });

  // ── Context injection ──────────────────────────────────────────────────

  pi.on("before_agent_start", async (event, ctx) => {
    // Reload to catch any external changes
    reloadAll(ctx.cwd);
    event.systemPromptOptions.sections.memories = buildMemoriesSection();
  });

  // ── Tools ──────────────────────────────────────────────────────────────

  pi.registerTool({
    exposure: "codemode",
    name: "save_memory",
    label: "Save Memory",
    description:
      "Save a high-confidence durable memory about the user — preferences, facts, " +
      "conventions, decisions, or hard-won lessons. Use without asking only when it meets the memory policy.",
    parameters: SaveParams,

    async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
      const memory = await addMemory(ctx, {
        content: params.content,
        key: params.key,
        type: params.type ?? "regular",
        scope: params.scope ?? "local",
      });
      return textResult(`Saved ${memory.type} memory [${SCOPE_LABELS[scopeOf(memory)]}]: "${memory.content}"`);
    },
  });

  pi.registerTool({
    exposure: "codemode",
    name: "list_memories",
    label: "List Memories",
    description: "List saved memories as a slim key/title index. Supports fuzzy search without returning full content.",
    parameters: ListParams,

    async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
      reloadAll(ctx.cwd);
      const { key, ...filters } = params;
      const { results, total } = selectMemories({ ...filters, keys: key ? [key] : undefined });
      return textResult(formatMemoryList(results, total));
    },
  });

  pi.registerTool({
    exposure: "codemode",
    name: "read_memories",
    label: "Read Memories",
    description: "Read full memory content by id, key/title/slug, or fuzzy query. Prefer exact keys; use query only when the key is unknown.",
    parameters: ReadParams,

    async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
      reloadAll(ctx.cwd);
      const { results, total } = selectMemories(params);
      return textResult(formatMemoryContent(results, total));
    },
  });

  pi.registerTool({
    exposure: "codemode",
    name: "delete_memory",
    label: "Delete Memory",
    description: "Delete a memory by its ID, or delete all memories matching a key. Use when the user asks to forget something or a memory is no longer accurate.",
    parameters: DeleteParams,

    async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
      if (params.id) {
        const removed = await removeMemory(ctx.cwd, params.id);
        refreshStatus(ctx);
        return textResult(`Deleted memory: "${removed.content}"`);
      }
      if (!params.key) throw new Error("Provide either an id or a key to delete.");

      reloadAll(ctx.cwd);
      const scope = params.scope ?? "both";
      const matches = storedMemories().filter(
        (memory) => memory.key === params.key && (scope === "both" || scopeOf(memory) === scope),
      );
      if (matches.length === 0) throw new Error(`No memories found with key "${params.key}".`);

      for (const memory of matches) await removeMemory(ctx.cwd, memory.id);
      refreshStatus(ctx);
      const summaries = matches.map((memory) => `"${memory.content}"`).join(", ");
      return textResult(`Deleted ${matches.length} memories with key "${params.key}": ${summaries}`);
    },
  });

  pi.registerTool({
    exposure: "codemode",
    name: "update_memory",
    label: "Update Memory",
    description: "Update the content, key, or type of an existing memory. Use when a preference changes or a memory needs correcting.",
    parameters: UpdateParams,

    async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
      const changes: MemoryChanges = {};
      if (params.content !== undefined) changes.content = params.content.trim();
      if (params.key !== undefined) changes.key = params.key.trim() || undefined;
      if (params.type !== undefined) changes.type = params.type;

      const memory = await updateMemory(ctx.cwd, params.id, changes);
      refreshStatus(ctx);
      return textResult(`Updated ${memory.type} memory [${SCOPE_LABELS[scopeOf(memory)]}]: "${memory.content}"`);
    },
  });

  // ── Command: /memories ─────────────────────────────────────────────────

  pi.registerCommand("memories", {
    description: "Browse, expand, delete, disable, and preview saved memories",
    handler: async (args, ctx) => {
      reloadAll(ctx.cwd);
      const memories = storedMemories();
      const mode = args.trim();

      if (!ctx.hasUI) return;

      if (mode === "preview") {
        const section = buildMemoriesSection();
        if (ctx.mode !== "tui") {
          ctx.ui.notify(section, "info");
          return;
        }

        await ctx.ui.custom<void>((_tui, theme, _kb, done) => {
          return new MemoriesPreview(section, theme, () => done());
        });
        return;
      }

      if (ctx.mode !== "tui") {
        // RPC mode: show text summary
        const s = stats();
        const disabledSuffix = s.disabled > 0 ? `, ${s.disabled} disabled here` : "";
        const lines = [
          `${s.total} active memories (${s.core} core, ${s.regular} regular)${disabledSuffix}`,
          ...memories.map((m) => {
            const scope = scopeOf(m);
            const disabled = scope === "global" && isGlobalMemoryDisabled(memorySettings, m.id);
            const typeStr = m.type === "core" ? " [core]" : "";
            return `  [${SCOPE_LABELS[scope]}${disabled ? " disabled" : ""}]${typeStr} ${m.id.slice(0, 28)}…: ${m.content}`;
          }),
        ];
        ctx.ui.notify(lines.join("\n"), "info");
        return;
      }

      await ctx.ui.custom<void>((tui, theme, _kb, done) => {
        return new MemoriesList({
          memories,
          theme,
          ctx,
          requestRender: () => tui.requestRender(),
          onClose: () => done(),
        });
      });
    },
  });

  // ── Command: /memory add|scan|disable|enable ──────────────────────────

  pi.registerCommand("memory", {
    description:
      "Memory utilities. Usage: /memory add [--global] [--core] [--key <k>] <content> | /memory scan | /memory disable [--dry-run] <id-or-key> | /memory enable [--dry-run] <id-or-key>",
    handler: async (args, ctx) => {
      const command = args.trim();

      const toggleMatch = command.match(/^(disable|enable)(?:\s+(.+))?$/);
      if (toggleMatch) {
        const disabled = toggleMatch[1] === "disable";
        const toggleArgs = (toggleMatch[2] ?? "").split(/\s+/).filter(Boolean);
        const dryRun = toggleArgs.includes("--dry-run");
        const identifiers = toggleArgs.filter((arg) => arg !== "--dry-run");

        if (identifiers.length !== 1) {
          ctx.ui.notify(
            `Usage: /memory ${disabled ? "disable" : "enable"} [--dry-run] <global-memory-id-or-key>`,
            "error",
          );
          return;
        }

        reloadAll(ctx.cwd);
        const matches = findGlobalMemories(identifiers[0]!);
        if (matches.length === 0) {
          ctx.ui.notify(`No global memory found with id or key "${identifiers[0]}"`, "error");
          return;
        }
        if (matches.length > 1) {
          ctx.ui.notify(`Multiple global memories have key "${identifiers[0]}"; use an exact memory ID`, "error");
          return;
        }

        const memory = matches[0]!;
        let change;
        try {
          change = setGlobalMemoryDisabled(ctx.cwd, memory.id, disabled, { dryRun });
        } catch (error) {
          ctx.ui.notify(`Could not update memory settings: ${(error as Error).message}`, "error");
          return;
        }
        const action = disabled ? "disable" : "enable";
        const verb = change.changed ? (disabled ? "Disabled" : "Enabled") : (disabled ? "Already disabled" : "Already enabled");
        const suffix = dryRun ? " (dry-run; no changes written)" : "";
        ctx.ui.notify(`${dryRun ? `Would ${action}` : verb} ${memoryKey(memory)} here${suffix}`, "info");
        if (!dryRun) {
          reloadAll(ctx.cwd);
          refreshStatus(ctx);
        }
        return;
      }

      if (command === "scan") {
        if (ctx.mode !== "tui") {
          ctx.ui.notify("/memory scan requires interactive mode", "error");
          return;
        }
        if (!ctx.model) {
          ctx.ui.notify("No model selected", "error");
          return;
        }

        const messages = getScanMessages(ctx.sessionManager.getBranch());
        if (messages.length === 0) {
          ctx.ui.notify("No conversation to scan", "error");
          return;
        }

        const thinking = pi.getThinkingLevel();
        const result = await scanConversationForMemories({
          ctx,
          model: ctx.model,
          conversationText: serializeConversation(convertToLlm(messages)),
          reasoning: thinking === "off" ? undefined : thinking,
        });

        if (result === null) {
          ctx.ui.notify("Cancelled", "info");
          return;
        }
        if (result.savedCount > 0) {
          ctx.ui.notify(`Saved ${result.savedCount} memor${result.savedCount === 1 ? "y" : "ies"}`, "info");
        } else if (result.candidateCount > 0) {
          ctx.ui.notify("No memories saved", "info");
        } else {
          ctx.ui.notify("No memory candidates found", "info");
        }
        return;
      }

      if (!args.startsWith("add ")) {
        ctx.ui.notify(
          "Usage: /memory add [--global] [--core] [--key <k>] <content> | /memory scan | /memory disable [--dry-run] <id-or-key> | /memory enable [--dry-run] <id-or-key>",
          "error",
        );
        return;
      }

      // Simple arg parsing
      let rest = args.slice(4).trim(); // remove "add "
      let scope: MemoryScope = "local";
      let type: MemoryType = "regular";
      let key: string | undefined;

      while (rest.startsWith("--")) {
        const spaceIdx = rest.indexOf(" ");
        const flag = spaceIdx === -1 ? rest : rest.slice(0, spaceIdx);
        const after = spaceIdx === -1 ? "" : rest.slice(spaceIdx + 1);

        if (flag === "--global") {
          scope = "global";
          rest = after;
        } else if (flag === "--core") {
          type = "core";
          rest = after;
        } else if (flag === "--key") {
          const nextSpace = after.indexOf(" ");
          key = nextSpace === -1 ? after : after.slice(0, nextSpace);
          rest = nextSpace === -1 ? "" : after.slice(nextSpace + 1);
        } else {
          break;
        }
      }

      const content = rest.trim();
      if (!content) {
        ctx.ui.notify("Content is required", "error");
        return;
      }

      await addMemory(ctx, { content, key, type, scope });

      ctx.ui.notify(`Saved: "${content}"`, "info");
    },
  });
}
