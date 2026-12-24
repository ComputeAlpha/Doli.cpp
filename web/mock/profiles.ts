// The two model profiles the mock can serve (qwen4_spec 4): Inkling 2 Mini
// replays the recorded fixtures (which predate openapi 1.1.0, so the model
// fields are added here); Qwen4 35B-A3B is synthesised from them, with
// version 2 telemetry from frames2.ts. Pick one with DOLI_MOCK_MODEL or the
// `doli_mock_model` cookie (Playwright sets it per test).

import { v2Tokens } from "./frames2.ts";

type Json = Record<string, unknown>;
const clone = <T>(v: T): T => structuredClone(v);

export type ProfileId = "inkling-2-mini" | "qwen4-35b-a3b";
export const INKLING: ProfileId = "inkling-2-mini";
export const QWEN4: ProfileId = "qwen4-35b-a3b";

export function profileId(x: string | null | undefined): ProfileId {
  return x && /qwen/i.test(x) ? QWEN4 : INKLING;
}

export interface Profile {
  id: ProfileId;
  label: string;
  modes: { name: string; max_ctx: number; kv?: string }[];
  defaultMode: string;
  kv: string[];
  efforts: string[];
  numeric: boolean;
  imageMax: number;
  visits: number;
  experts: number;
  layers: number;
  loop: boolean;
  drafter: boolean;
}

export const PROFILES: Record<ProfileId, Profile> = {
  [INKLING]: {
    id: INKLING, label: "Inkling 2 Mini",
    modes: [{ name: "32k", max_ctx: 32768 }, { name: "64k", max_ctx: 65536 }, { name: "128k", max_ctx: 131072 }],
    defaultMode: "64k", kv: ["auto", "f16", "q8_0"], efforts: ["none", "minimal", "low", "medium", "high", "xhigh", "max"], numeric: true,
    imageMax: 4096, visits: 48, experts: 128, layers: 24, loop: true, drafter: true,
  },
  [QWEN4]: {
    id: QWEN4, label: "Qwen4 35B-A3B",
    modes: [{ name: "64k", max_ctx: 65536, kv: "f16" }, { name: "256k", max_ctx: 262144, kv: "q8_0" }, { name: "1m", max_ctx: 1048576, kv: "nvfp4" }],
    defaultMode: "256k", kv: ["auto"], efforts: ["off", "low", "high", "xhigh"], numeric: false,
    imageMax: 2116, visits: 40, experts: 256, layers: 40, loop: false, drafter: true,
  },
};

export const profileList = () => Object.values(PROFILES).map((p) => ({ id: p.id, label: p.label }));

/** GET /api/system `model` (ModelInfo) for a profile in a mode. */
export function modelInfo(p: Profile, _mode: string): Json {
  const q = p.id === QWEN4;
  return {
    id: p.id, label: p.label,
    architecture: q ? "qwen4exp" : "inkling2_loop",
    file: q ? "/home/doli/models/qwen4/Qwen4-35B-A3B-Q4_K_M.gguf" : "/home/doli/models/Inkling-2-Mini-UD-Q4_K_M.gguf",
    quant: q ? "Q4_K_M" : "UD-Q4_K_M",
    chat_format: q ? "qwen4" : "inkling2",
    configuration: "dual",
    modes: clone(p.modes), default_mode: p.defaultMode, kv_precisions: [...p.kv],
    reasoning: { values: [...p.efforts], numeric: p.numeric, default: "high", off: p.efforts[0] },
    capabilities: {
      vision: true, drafter: p.drafter, structured_output: q, rewind: q, parked_sessions: q, tool_calls: true,
      reasoning: { option: "reasoning_effort", values: [...p.efforts], default: "high" },
    },
    layout: q
      ? { layers: 40, visits: 40, experts: 256, experts_used: 8, attention_layers: [3, 7, 11, 15, 19, 23, 27, 31, 35, 39], stages: QWEN4_STAGES }
      : { layers: 24, visits: 48, experts: 128, experts_used: 8, attention_layers: [5, 11, 17, 23], loop: { start: 6, end: 18, passes: 3 } },
    image: q
      ? { max_tokens: 2116, patch: 16, merge: 2, pixels_per_token: 32, min_tokens: 4, oversize: "resized", resize: "nearest" }
      : { max_tokens: 4096, patch: 20, merge: 2, pixels_per_token: 40, oversize: "resized", resize: "pad" },
    loop: p.loop,
    from_engine: true,
    vscode_entry: vscodeEntry(p),
    profiles: profileList(),
  };
}

/** server/gen/model_info.cpp vscode_entry: the API mode (the largest) and output cap. */
function vscodeEntry(p: Profile): Json {
  const q = p.id !== INKLING;
  const window = p.modes.at(-1)?.max_ctx ?? 0;
  const out = Math.min(q ? 32768 : 8192, window / 2);
  return {
    id: p.id, name: `Doli ${p.label}`, url: "http://127.0.0.1:8420/v1/chat/completions", apiType: "chat-completions",
    streaming: true, toolCalling: true, vision: true, contextWindow: window, maxInputTokens: window - out, maxOutputTokens: out,
    thinking: true, supportsReasoningEffort: q ? ["high", "off", "low", "xhigh"] : ["medium", ...EFFORT_NAMES.filter((e) => e !== "medium")], reasoningEffortFormat: "chat-completions",
    ...(q ? { editTools: ["find-replace"] } : {}),
  };
}

const EFFORT_NAMES = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];

/** The served profile's settings: Qwen4 defaults (server/store/settings.cpp defaults()). */
export function profileSettings(p: Profile, inkling: Json): Json {
  if (p.id === INKLING) return clone(inkling);
  const s = clone(inkling);
  s.sampler = { ...(s.sampler as Json), top_k: 20, top_p: 0.95 };
  s.max_tokens = 16384;
  s.context_mode = "256k";
  s.drafter = null;
  s.kv_precision = "auto";
  s.reasoning_effort = { adhoc: "low", project: "high", think_harder: "xhigh" };
  s.vision = { max_image_tokens: 2116 };
  s.api = { context_mode: p.modes.at(-1)?.name ?? "256k", reasoning_effort: "high", max_tokens: 32768 };
  return s;
}

/** The llm status and hello of a Qwen4 engine, from Inkling's recorded ones. */
export function qwen4System(system: Json): void {
  const llm = system.llm as Json;
  Object.assign(llm, {
    models: ["Qwen4-35B-A3B-Q4_K_M.gguf", "mtp-Qwen4-35B-A3B-Q8_0.gguf", "mmproj-Qwen4-35B-A3B-F16.gguf"],
    mode: "256k", max_ctx: 262144, drafter: true, eos: 151645,
    drafter_stats: { rounds: 4120, acceptance: 0.71, best_length: 2, pays: true },
    session_cache: { snapshots: 3, snapshot_bytes: 412_000_000, parked: 1, parked_bytes: 1_250_000_000 },
  });
  delete llm.global_kv;
  // The Qwen4 placement plan is laid out by stages, not Inkling's core/edge plan (openapi StagePlan).
  llm.plan = QWEN4_PLAN;
  const engines = system.engines as Record<string, Json>;
  const hello = engines.llm!.hello as Json;
  Object.assign(hello, { models: llm.models, mode: "256k", max_ctx: 262144, drafter: true, eos: 151645 });
}

/** Qwen4's placement on both cards (the shape of the engine's status plan; values as Q3 measured). */
const QWEN4_STAGES: Json[] = [
  { device: 1, name: "TITAN V", layers: [0, 16], head: false, budget_mib: 11_430, fixed_mib: 2_480, resident_experts: 4_352, margin_mib: 442 },
  { device: 0, name: "NVIDIA GeForce RTX 3080 Ti", layers: [17, 39], head: true, budget_mib: 11_280, fixed_mib: 3_610, resident_experts: 4_425, margin_mib: 310 },
];
const QWEN4_PLAN: Json = {
  stages: QWEN4_STAGES,
  resident_per_layer: Array.from({ length: 40 }, (_, l) => (l <= 16 ? 256 : 192)),
  host_experts: 1_463, host_expert_mib: 2_468, resident_decode_share: 0.857, usage: "generated",
};

const CLASSES = ["reasoning", "answer", "tool_call"] as const;
const classOf = (i: number) => (i % 20 < 12 ? "reasoning" : i % 20 < 19 ? "answer" : "tool_call");

function filter(kind = "chat"): Json {
  return { run_id: null, chat_id: null, project_id: null, from: null, to: null, kind, model_id: QWEN4, limit: 1000 };
}

/** /api/analytics/experts for Qwen4: 40 × 256 counts per class. */
export function qwen4Experts(runs = 6): Json {
  const toks = v2Tokens(960, { seed: 11 });
  const all = new Array<number>(40 * 256).fill(0);
  const per: Record<string, number[]> = Object.fromEntries(CLASSES.map((c) => [c, new Array<number>(40 * 256).fill(0)]));
  const tokens: Record<string, number> = { all: toks.length, reasoning: 0, answer: 0, tool_call: 0 };
  toks.forEach((t, i) => {
    const c = classOf(i);
    tokens[c]!++;
    t.experts.forEach((row, v) => row.forEach((e) => { all[v * 256 + e]!++; per[c]![v * 256 + e]!++; }));
  });
  return { runs, visits: 40, experts: 256, tokens, classes: { all, ...per }, filter: filter() };
}

const mean = (rows: number[][]) => rows.length ? rows[0]!.map((_, k) => rows.reduce((a, r) => a + r[k]!, 0) / rows.length) : [];

/** loop_stats / /api/analytics/loop for Qwen4 (frame_version 2). */
export function qwen4LoopStats(n = 480, seed = 13, hostRows = false): Json {
  const toks = v2Tokens(n, { seed, hostRows });
  const tb = toks.filter((t) => t.residNorm);
  const cold = mean(toks.map((t) => t.cold));
  const coldTotal = cold.reduce((a, b) => a + b, 0);
  const classes: Json = {};
  for (const c of CLASSES) {
    const xs = toks.filter((_, i) => classOf(i) === c);
    classes[c] = { frames: xs.length, cold_per_visit: mean(xs.map((t) => t.cold)) };
  }
  return {
    frame_version: 2, frames: toks.length, tier_b_frames: tb.length,
    router_entropy: mean(toks.map((t) => t.routerEntropy)),
    resid_norm: mean(tb.map((t) => t.residNorm!)),
    tiers: { cold_per_visit: cold, vram_share: 1 - coldTotal / (40 * 8), cold_per_token: coldTotal, classes },
    qsa: {
      layers: 10, heads: 16, bins: ["4k", "32k", "256k", "1m"],
      select: mean(tb.map((t) => t.qsaSelect!.flat())),
      attn_entropy: mean(tb.map((t) => t.attnEntropy!.flat())),
      host_rows: mean(toks.map((t) => t.qsaHostRows)),
      kv_rows_vram: tb.length ? tb.reduce((a, t) => a + t.kvRowsVram, 0) / tb.length : 0,
      kv_rows_host: tb.length ? tb.reduce((a, t) => a + t.kvRowsHost, 0) / tb.length : 0,
    },
  };
}

export function qwen4Loop(runs = 6): Json {
  return { runs, ...qwen4LoopStats(), filter: filter() };
}

const V2_MS = { stage1: 9.21, hop_stage12: 0.2, stage2: 5.68, head: 0.6, cpu_experts: 0.45, mtp_draft: 0.24, sample: 0.1 };

export function qwen4Throughput(base: Json): Json {
  const total = Object.values(V2_MS).reduce((a, b) => a + b, 0);
  return {
    ...clone(base),
    ms_per_token: { ...V2_MS },
    gpu_share: Object.fromEntries(Object.entries(V2_MS).filter(([k]) => k !== "sample").map(([k, v]) => [k, v / total])),
    wall_ms_per_token: 11.9, tokens_per_s: 84.0,
    speculative: { rounds: 820, drafted: 1640, accepted: 1164, acceptance: 0.71 },
    spill: { t2_layers_mean: 0, kv_host_blocks_max: 0, cold_experts_per_token: 13.4 },
    filter: filter(),
  };
}

/** A Qwen4 run's aggregates (Run.aggregates). */
export function qwen4Aggregates(base: Json): Json {
  const a = clone(base);
  const tb = a.throughput_breakdown as Json;
  a.loop_stats = qwen4LoopStats(236, 17);
  a.throughput_breakdown = {
    ...tb, ms_per_token: { ...V2_MS }, wall_ms_per_token: 11.9,
    speculative: { rounds: 120, drafted: 240, accepted: 171 }, spill: { t2_layers_mean: 0, kv_host_blocks_max: 0, cold_experts_per_token: 13.4 },
  };
  return a;
}

/** Coactivation for a Qwen4 layer (visit = layer, pass 0), from synthetic routing. */
export function qwen4Coactivation(layer: number, top: number, runs = 6): Json {
  const toks = v2Tokens(480, { seed: 19 });
  const experts = new Array<number>(256).fill(0);
  const pairs = new Map<string, number>();
  for (const t of toks) {
    const row = t.experts[layer]!;
    for (const e of row) experts[e]!++;
    for (let i = 0; i < row.length; i++) for (let j = i + 1; j < row.length; j++) {
      const [a, b] = row[i]! < row[j]! ? [row[i]!, row[j]!] : [row[j]!, row[i]!];
      pairs.set(`${a},${b}`, (pairs.get(`${a},${b}`) ?? 0) + 1);
    }
  }
  const list = [...pairs.entries()].sort((x, y) => y[1] - x[1]).slice(0, top).map(([k, c]) => [...k.split(",").map(Number), c]);
  return { visit: layer, layer, pass: 0, runs, frames: toks.length, experts, pairs: list, filter: filter() };
}
