import type { MemoryScope } from "./types.ts";

export const SCOPE_LABELS: Record<MemoryScope, string> = { global: "global", local: "project" };

export const MEMORY_SAVE_GUIDELINES = [
  "The memory system primarily remembers the user and durable assistant behavior, not repository state.",
  "Save only high-confidence information that changes future assistant behavior and is not available in code, repository instructions, canonical project docs, skills, or git history.",
  "Treat repository-declared canonical sources as authoritative, including RULES.md, AGENTS.md, append instruction files, skill files, and architecture, bug, roadmap, or plan documents when present; never duplicate them.",
  "Project rules belong in RULES.md or AGENTS.md; architecture, product, and roadmap decisions belong in project docs; reusable framework gotchas belong in skills; resolved defects belong in bug documentation.",
  "Never save architecture descriptions, implementation plans or status, file paths, source-code recipes, build instructions, temporary decisions, resolved bug histories, or duplicated project rules.",
  "Memories must be extremely concise — one short sentence at most.",
  'Use type "core" only for global user preferences or facts that should affect every project; use "regular" for rare project-specific exceptions that are not documented elsewhere.',
  'Use scope "global" for user-wide facts and "local" for project-specific facts.',
  "Check existing memories and canonical project sources before saving. Do not create duplicates.",
  "If the correct destination is unclear, do not save a memory.",
];

export const MEMORY_SCAN_SYSTEM_PROMPT = `You are a conservative memory curation assistant. Given conversation history, the memories extension's save policy, and existing memories, propose only high-confidence durable memories worth saving.

Rules:
- Follow the provided memory save policy exactly; it is the source of truth.
- This scan has no direct repository access. Do not claim to have verified a canonical source unless that evidence appears in the supplied conversation.
- The repository is not the memory system. Reject project rules, architecture, product decisions, implementation recipes, plans, bug histories, build instructions, and facts already available in canonical files.
- Prefer [] over a weak candidate. Most conversations should produce no memory.
- Output ONLY a valid JSON array. No preamble, no explanation, no markdown — just the JSON array.
- Each object in the array must have: content, key, type, scope, and rationale.
- content must be one concise sentence.
- key must be a short kebab-case slug.
- type must be "core" or "regular".
- scope must be "global" or "local".
- Do not propose duplicates or near-duplicates of existing memories.
- If there are no strong candidates, output [].`;

export const SEARCH_STOPWORDS = new Set([
  "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "did", "do",
  "does", "for", "from", "had", "has", "have", "how", "i", "if", "in", "is", "it",
  "me", "my", "of", "on", "or", "our", "that", "the", "their", "this", "to", "was",
  "we", "were", "what", "when", "where", "why", "with", "you", "your", "should", "about", "only",
  "one", "thing", "stuff", "issue",
]);

export const SEARCH_TECH_TOKENS = new Set(["db", "go", "hx", "id", "js", "ui", "ux", "x"]);
