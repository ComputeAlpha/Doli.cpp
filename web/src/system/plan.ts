// The placement plan (docs/contracts/telemetry.md "Placement plan") as bar
// segments and a layer map, for the System screen.

export interface PlanDevice {
  index: number; name: string; sm: number; free_mib: number; reserved_mib: number; weights_mib: number; head_mib: number;
  kv_mib: number; scratch_mib: number; staging_mib: number; total_mib: number; margin_mib: number; layers: number[]; t2_expert_layers: number[];
}
export interface Plan {
  mode: string; feasible: boolean; reason?: string; head: "edge" | "core"; core: PlanDevice; edge: PlanDevice;
  t2: { kv_mib: number; experts_mib: number; pcie_mib_per_token: number; kv_host_blocks: number[] }; t3: string;
}

export interface Segment { key: string; label: string; mib: number }

export const SEGMENTS: [keyof PlanDevice, string][] = [
  ["reserved_mib", "reserved"],
  ["weights_mib", "weights"],
  ["head_mib", "output head"],
  ["kv_mib", "KV cache"],
  ["scratch_mib", "scratch"],
  ["staging_mib", "staging"],
];

/**
 * Segments of one card's memory, left to right: memory other processes held
 * when the plan was made (total − free), the plan's parts, then the margin.
 */
export function deviceSegments(d: PlanDevice, memoryTotalMib: number | undefined): Segment[] {
  const out: Segment[] = [];
  const other = memoryTotalMib !== undefined ? Math.max(0, memoryTotalMib - d.free_mib) : 0;
  if (other > 0) out.push({ key: "other", label: "in use elsewhere", mib: other });
  for (const [k, label] of SEGMENTS) {
    const mib = d[k] as number;
    if (mib > 0) out.push({ key: k.replace("_mib", ""), label, mib });
  }
  if (d.margin_mib > 0) out.push({ key: "margin", label: "margin", mib: d.margin_mib });
  return out;
}

export type LayerHome = { device: "core" | "edge" | "both" | "none"; hostExperts: boolean; loops: boolean };

/** Where each of the 24 layers lives. Layers 6–17 run three times per token (the loop). */
export function layerMap(p: Plan, layers = 24): LayerHome[] {
  const same = p.core.index === p.edge.index;
  return Array.from({ length: layers }, (_, l) => {
    const onCore = p.core.layers.includes(l);
    const onEdge = !same && p.edge.layers.includes(l);
    return {
      device: onCore && onEdge ? "both" : onCore ? "core" : onEdge ? "edge" : "none",
      hostExperts: p.core.t2_expert_layers.includes(l) || p.edge.t2_expert_layers.includes(l),
      loops: l >= 6 && l <= 17,
    };
  });
}

/** Qwen4's plan (qwen4 spec 6): one stage per card, a layer range each, experts by usage. */
export interface StagePlan {
  stages: { device: number; name: string; layers: [number, number]; head: boolean; budget_mib: number; fixed_mib: number; resident_experts: number; margin_mib: number }[];
  resident_per_layer?: number[];
  host_experts: number;
  host_expert_mib: number;
  resident_decode_share: number;
  usage?: string;
}

export function isStagePlan(v: unknown): v is StagePlan {
  return typeof v === "object" && v !== null && Array.isArray((v as { stages?: unknown }).stages) && "resident_decode_share" in v;
}

export function isPlan(v: unknown): v is Plan {
  return typeof v === "object" && v !== null && "core" in v && "edge" in v && "feasible" in v;
}
