// The served model (GET /api/system `model`, openapi 1.1.0, qwen4_spec 4):
// its context modes, KV precisions, reasoning efforts, capabilities and
// shape. Every choice the app offers comes from here instead of assuming
// Inkling 2 Mini. The helpers are pure (unit tested) and fall back to
// Inkling's values when the server predates the field.

import { useQuery } from "@tanstack/react-query";
import { api, type Schemas } from "./client";
import { keys } from "./queries";

export type ModelInfo = Schemas["ModelInfo"];
type Obj = Record<string, unknown>;

export const INKLING = "inkling-2-mini";
export const QWEN4 = "qwen4-35b-a3b";

/** Inkling's values, for a server without `model` (before openapi 1.1.0). */
const FALLBACK_MODES = [
  { name: "32k", max_ctx: 32_768 },
  { name: "64k", max_ctx: 65_536 },
  { name: "128k", max_ctx: 131_072 },
];
const FALLBACK_EFFORTS = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];

/** The served model from /api/system; undefined while loading or on an older server. */
export function useModel(): ModelInfo | undefined {
  const q = useQuery({
    queryKey: keys.system,
    queryFn: ({ signal }) => api("get", "/api/system", { signal }),
    refetchInterval: 30_000,
    staleTime: 10_000,
    select: (s) => s.model,
  });
  return q.data;
}

/** "32k" → 32768, "1m" → 1048576 (the server's spelled_ctx). */
export function spelledCtx(name: string): number {
  const m = /^(\d+)([km])$/i.exec(name);
  if (!m) return 0;
  return Number(m[1]) * (m[2]!.toLowerCase() === "k" ? 1024 : 1024 * 1024);
}

export function modes(m: ModelInfo | undefined): { name: string; max_ctx: number; kv?: string | undefined }[] {
  return m?.modes.length ? m.modes : FALLBACK_MODES;
}

export function modeNames(m: ModelInfo | undefined): Schemas["ContextMode"][] {
  return modes(m).map((x) => x.name as Schemas["ContextMode"]);
}

/** Tokens a mode holds; the name's spelling when the model does not list it. */
export function modeCtx(m: ModelInfo | undefined, name: string): number {
  return modes(m).find((x) => x.name === name)?.max_ctx || spelledCtx(name);
}

/** The next larger mode of the served model, for a context overflow. */
export function nextMode(m: ModelInfo | undefined, current: string): Schemas["ContextMode"] | undefined {
  const ctx = modeCtx(m, current);
  return modes(m)
    .filter((x) => x.max_ctx > ctx)
    .sort((a, b) => a.max_ctx - b.max_ctx)[0]?.name as Schemas["ContextMode"] | undefined;
}

export function kvChoices(m: ModelInfo | undefined): string[] {
  return m?.kv_precisions.length ? m.kv_precisions : ["auto", "f16", "q8_0"];
}

export function effortChoices(m: ModelInfo | undefined): string[] {
  return m?.reasoning.values.length ? m.reasoning.values : FALLBACK_EFFORTS;
}

/** A number in [0, 0.99] is an effort too (Inkling). */
export function effortNumeric(m: ModelInfo | undefined): boolean {
  return m ? m.reasoning.numeric : true;
}

/**
 * Whether the engine has a capability. Before the engine is ready the server
 * knows only the profile (capabilities `{}`), so unknown means yes; the
 * server still refuses what the engine cannot do.
 */
export function hasCap(m: ModelInfo | undefined, name: "vision" | "drafter" | "structured_output" | "rewind" | "parked_sessions" | "tool_calls" | "reasoning"): boolean {
  const v = (m?.capabilities as Obj | undefined)?.[name];
  if (v === undefined || v === null) return true;
  if (typeof v === "object") return true; // reasoning: {option, values, default}
  return !!v;
}

/** Most tokens one image may take (the image geometry's, else the profile's settings range). */
export function imageMaxTokens(m: ModelInfo | undefined): number {
  const v = (m?.image as Obj | null | undefined)?.max_tokens;
  if (typeof v === "number" && v > 0) return v;
  return m?.id === QWEN4 ? 2116 : 4096;
}

/** The model's shape for the routing views: layer visits, experts, routed experts per visit, loop. */
export interface Shape {
  visits: number;
  experts: number;
  topk: number;
  layers: number;
  loop: boolean;
  /** Telemetry frame version of this model: 1 Inkling, 2 Qwen4. */
  version: 1 | 2;
}

export const SHAPE_V1: Shape = { visits: 48, experts: 128, topk: 8, layers: 24, loop: true, version: 1 };
export const SHAPE_V2: Shape = { visits: 40, experts: 256, topk: 8, layers: 40, loop: false, version: 2 };

export function shapeOfVersion(version: number): Shape {
  return version === 2 ? SHAPE_V2 : SHAPE_V1;
}

/** From hello.layout when the engine reported it, else from the profile. */
export function shapeOf(m: ModelInfo | undefined): Shape {
  if (!m) return SHAPE_V1;
  const base = m.loop || m.id === INKLING ? SHAPE_V1 : m.id === QWEN4 ? SHAPE_V2 : m.loop === false ? SHAPE_V2 : SHAPE_V1;
  const l = (m.layout ?? {}) as Obj;
  const n = (k: string, d: number) => (typeof l[k] === "number" && (l[k] as number) > 0 ? (l[k] as number) : d);
  return {
    visits: n("visits", base.visits),
    experts: n("experts", base.experts),
    topk: n("experts_used", base.topk),
    layers: n("layers", base.layers),
    loop: m.loop,
    version: m.loop ? 1 : base.version,
  };
}

/** A profile id's label, from the server's list of profiles. */
export function modelLabel(m: ModelInfo | undefined, id: string | null | undefined): string {
  if (!id) return "—";
  if (m?.id === id) return m.label;
  return m?.profiles.find((p) => p.id === id)?.label ?? id;
}

/** A short form for tables: "Inkling 2 Mini" → "Inkling", "Qwen4 35B-A3B" → "Qwen4". */
export function shortLabel(m: ModelInfo | undefined, id: string | null | undefined): string {
  if (!id) return "—";
  return modelLabel(m, id).split(" ")[0] ?? id;
}
