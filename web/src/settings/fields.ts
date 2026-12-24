// The settings the app edits, with the server's ranges (server/store/settings.cpp
// check_leaf). The server validates again; these give inputs their limits.
// The model settings (sampler, max_tokens, context_mode, drafter,
// kv_precision, reasoning_effort, vision) are the served profile's, and
// their choices come from the served model (generalGroups).

import { effortChoices, hasCap, imageMaxTokens, kvChoices, modeNames, type ModelInfo } from "../api/model";

export type Field =
  | { path: string; label: string; help?: string; kind: "number" | "int"; min: number; max: number; step?: number; effect?: Effect }
  | { path: string; label: string; help?: string; kind: "select"; options: string[]; effect?: Effect }
  | { path: string; label: string; help?: string; kind: "effort"; effect?: Effect; options?: string[]; numeric?: boolean }
  | { path: string; label: string; help?: string; kind: "drafter" | "bool" | "text" | "url"; effect?: Effect; max?: number };

/** What saving a change does besides storing it. */
export type Effect = "mode switch" | "engine restart" | "live" | "reindex";

export const EFFORTS = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];

export interface Group { title: string; note?: string; fields: Field[] }

/** The General tab for the served model: its modes, KV precisions, efforts, drafter and image cap. */
export function generalGroups(m: ModelInfo | undefined): Group[] {
  return GENERAL.map((g) => ({
    ...g,
    fields: g.fields
      .filter((f) => (f.path !== "drafter" || hasCap(m, "drafter")) && (f.path !== "vision.max_image_tokens" || hasCap(m, "vision")))
      .map((f): Field => {
        if ((f.path === "context_mode" || f.path === "api.context_mode") && f.kind === "select") return { ...f, options: modeNames(m) };
        if (f.path === "kv_precision" && f.kind === "select") return { ...f, options: kvChoices(m) };
        if (f.path === "vision.max_image_tokens" && f.kind === "int") return { ...f, max: imageMaxTokens(m) };
        if (f.kind === "effort") return { ...f, options: effortChoices(m), numeric: m ? m.reasoning.numeric : true };
        return f;
      }),
  })).filter((g) => g.fields.length);
}

export const GENERAL: Group[] = [
  {
    title: "Sampling defaults",
    note: "Used by every chat unless a request overrides them.",
    fields: [
      { path: "sampler.temperature", label: "Temperature", kind: "number", min: 0, max: 5, step: 0.05 },
      { path: "sampler.top_p", label: "Top p", kind: "number", min: 0.01, max: 1, step: 0.01 },
      { path: "sampler.top_k", label: "Top k", help: "0: off", kind: "int", min: 0, max: 32 },
      { path: "sampler.min_p", label: "Min p", kind: "number", min: 0, max: 1, step: 0.01 },
      { path: "sampler.repeat_penalty", label: "Repeat penalty", kind: "number", min: 0.5, max: 3, step: 0.05 },
      { path: "sampler.presence_penalty", label: "Presence penalty", kind: "number", min: -2, max: 2, step: 0.05 },
      { path: "sampler.frequency_penalty", label: "Frequency penalty", kind: "number", min: -2, max: 2, step: 0.05 },
      { path: "sampler.penalty_last_n", label: "Penalty window", help: "tokens", kind: "int", min: 0, max: 8192 },
      { path: "max_tokens", label: "Max output tokens", kind: "int", min: 16, max: 131072 },
    ],
  },
  {
    title: "Reasoning effort",
    fields: [
      { path: "reasoning_effort.adhoc", label: "Ad hoc chats", kind: "effort" },
      { path: "reasoning_effort.project", label: "Project chats", kind: "effort" },
      { path: "reasoning_effort.think_harder", label: "Think harder", kind: "effort" },
    ],
  },
  {
    title: "Engine",
    note: "Changing these reloads the engine through the queue, after the running turn.",
    fields: [
      { path: "context_mode", label: "Context mode", help: "default for new chats", kind: "select", options: ["32k", "64k", "128k"], effect: "mode switch" },
      { path: "drafter", label: "MTP drafter", kind: "drafter", effect: "mode switch" },
      { path: "kv_precision", label: "KV precision", kind: "select", options: ["auto", "f16", "q8_0"], effect: "engine restart" },
    ],
  },
  {
    title: "Telemetry",
    fields: [
      { path: "telemetry.live_fps", label: "Live frame rate", help: "frames a second on /api/live; applies at once", kind: "int", min: 1, max: 120, effect: "live" },
      { path: "telemetry.tier_b_every", label: "Tier B every", help: "tokens; 0: off", kind: "int", min: 0, max: 4096, effect: "engine restart" },
    ],
  },
  {
    title: "Images",
    fields: [{ path: "vision.max_image_tokens", label: "Max tokens per image", kind: "int", min: 1, max: 4096 }],
  },
  {
    title: "Agents (OpenAI API)",
    note: "Requests to /v1/chat/completions, e.g. from VS Code. They switch the engine up to this mode, never down.",
    fields: [
      { path: "api.context_mode", label: "Agent context mode", kind: "select", options: ["32k", "64k", "128k"] },
      { path: "api.reasoning_effort", label: "Agent reasoning effort", help: "when a request names none", kind: "effort" },
      { path: "api.max_tokens", label: "Agent max output tokens", help: "when a request names none", kind: "int", min: 16, max: 131072 },
    ],
  },
];

export const RETRIEVAL: Group[] = [
  {
    title: "Retrieval",
    fields: [
      { path: "retrieval.auto", label: "Retrieve before every project turn", kind: "bool" },
      { path: "retrieval.dense_k", label: "Dense candidates", kind: "int", min: 1, max: 400 },
      { path: "retrieval.sparse_k", label: "Sparse candidates", kind: "int", min: 1, max: 400 },
      { path: "retrieval.fuse_keep", label: "Kept after fusion", kind: "int", min: 1, max: 200 },
      { path: "retrieval.rerank_keep", label: "Kept after reranking", kind: "int", min: 1, max: 50 },
      { path: "retrieval.rerank_max_tokens", label: "Rerank passage tokens", kind: "int", min: 32, max: 4096 },
      { path: "retrieval.min_score", label: "Minimum rerank score", kind: "number", min: 0, max: 1, step: 0.01 },
      { path: "retrieval.context_tokens", label: "Context tokens", kind: "int", min: 256, max: 65536 },
      { path: "retrieval.ef_search", label: "HNSW ef_search", kind: "int", min: 10, max: 1000 },
      { path: "retrieval.follow_up_words", label: "Follow-up words", help: "a short follow-up joins the previous question below this many words", kind: "int", min: 0, max: 100 },
      { path: "retrieval.ts_config", label: "Text search language", kind: "select", options: ["english", "simple"], effect: "reindex" },
      { path: "retrieval.query_instruction", label: "Query instruction", kind: "text", max: 1000 },
    ],
  },
  {
    title: "Chunking",
    note: "Applies to documents indexed from now on. Re-index a project to rechunk what is there.",
    fields: [
      { path: "retrieval.chunk_tokens", label: "Chunk tokens", kind: "int", min: 64, max: 4096, effect: "reindex" },
      { path: "retrieval.chunk_overlap", label: "Chunk overlap", kind: "int", min: 0, max: 1024, effect: "reindex" },
    ],
  },
  {
    title: "Agent and context budget",
    fields: [
      { path: "agent.max_tool_rounds", label: "Max tool rounds", kind: "int", min: 0, max: 32 },
      { path: "agent.tool_result_tokens", label: "Tool result tokens", kind: "int", min: 256, max: 32768 },
      { path: "agent.summary_tokens", label: "Summary tokens", kind: "int", min: 128, max: 8192 },
      { path: "budget.system_tools", label: "System and tools budget", kind: "int", min: 512, max: 16384 },
      { path: "budget.retrieved", label: "Retrieved budget", kind: "int", min: 1024, max: 65536 },
    ],
  },
  {
    title: "Table queries",
    fields: [
      { path: "table_query.statement_timeout_ms", label: "Statement timeout", help: "ms", kind: "int", min: 100, max: 60000 },
      { path: "table_query.max_rows", label: "Max rows", kind: "int", min: 1, max: 1000 },
    ],
  },
];

export const WEB: Group[] = [
  {
    title: "Web search",
    fields: [
      { path: "web_search.base_url", label: "Service URL", kind: "url" },
      { path: "web_search.max_results", label: "Results per search", kind: "int", min: 1, max: 10 },
      { path: "web_search.timeout_ms", label: "Timeout", help: "ms", kind: "int", min: 1000, max: 120000 },
      { path: "web_search.fetch_max_chars", label: "Characters per fetched page", kind: "int", min: 1000, max: 200000 },
    ],
  },
];

export const ALL_FIELDS = [...GENERAL, ...RETRIEVAL, ...WEB].flatMap((g) => g.fields);

type Obj = Record<string, unknown>;

export function getPath(o: unknown, path: string): unknown {
  return path.split(".").reduce<unknown>((v, k) => (v && typeof v === "object" ? (v as Obj)[k] : undefined), o);
}

export function setPath<T extends Obj>(o: T, path: string, value: unknown): T {
  const keys = path.split(".");
  const out = structuredClone(o);
  let cur: Obj = out;
  for (const k of keys.slice(0, -1)) cur = (cur[k] ??= {}) as Obj;
  cur[keys.at(-1)!] = value;
  return out;
}

/** The nested patch of the fields whose value differs between the two. */
export function diffPatch(orig: Obj, draft: Obj, paths = ALL_FIELDS.map((f) => f.path)): Obj {
  let patch: Obj = {};
  for (const p of paths) {
    const a = getPath(orig, p);
    const b = getPath(draft, p);
    if (b !== undefined && a !== b) patch = setPath(patch, p, b);
  }
  return patch;
}

/** Range check before sending, with the server's wording. Null when valid. */
export function fieldError(f: Field, v: unknown): string | null {
  if (f.kind === "number" || f.kind === "int") {
    if (typeof v !== "number" || !Number.isFinite(v)) return "a number is needed";
    if (f.kind === "int" && !Number.isInteger(v)) return "must be an integer";
    if (v < f.min || v > f.max) return `must be in [${f.min}, ${f.max}]`;
  }
  if (f.kind === "url" && !/^(https:\/\/|http:\/\/127\.0\.0\.1|http:\/\/localhost)/.test(String(v))) return "must be an https:// URL";
  if (f.kind === "effort" && f.options) {
    const ok = (typeof v === "string" && f.options.includes(v)) || (typeof v === "number" && f.numeric !== false && v >= 0 && v <= 0.99);
    if (!ok) return `must be ${f.options.join(", ")}${f.numeric !== false ? " or a number in [0, 0.99]" : ""}`;
  }
  if (f.kind === "select" && v !== undefined && !f.options.includes(String(v))) return `must be ${f.options.join(", ")}`;
  if (f.kind === "text" && f.max !== undefined && String(v).length > f.max) return `at most ${f.max} characters`;
  return null;
}
