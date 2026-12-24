// Token timeline model: the stacked stage times per token, binned to the
// canvas width (max per bin, so slow tokens are never averaged away).

import type { Frames } from "../telemetry/frames";

export const STAGE_COLORS = ["#3a3a3a", "#00e5ff", "#00b8d4", "#008ba3", "#3d5afe", "#d500f9", "#ffe600"];
export const STAGE_NAMES = ["prefix", "pass 1", "pass 2", "pass 3", "suffix", "head", "sampling"];
/** Frame version 2 (Qwen4): stage 1, stage 2, head, CPU experts, MTP drafts, reserved, sampling. */
export const STAGE_COLORS_V2 = ["#00e5ff", "#00ff9c", "#d500f9", "#7c4dff", "#00b8d4", "#3a3a3a", "#ffe600"];
export const STAGE_NAMES_V2 = ["stage 1", "stage 2", "head", "cpu experts", "mtp draft", "reserved", "sampling"];

export function stageColors(version: number): string[] {
  return version === 2 ? STAGE_COLORS_V2 : STAGE_COLORS;
}
export function stageNames(version: number): string[] {
  return version === 2 ? STAGE_NAMES_V2 : STAGE_NAMES;
}
export const HOP_COLOR = "#ff8a00";

export interface Bin {
  /** First and last token index (into the frames) in this bin. */
  from: number;
  to: number;
  /** The slowest token of the bin: its stage times and hops. */
  worst: number;
  stages: number[];
  hop: number;
  total: number;
  speculative: boolean;
  tierB: boolean;
  spill: boolean;
}

export function tokenMs(f: Frames, i: number): { stages: number[]; hop: number; total: number } {
  const stages = Array.from({ length: 7 }, (_, s) => f.stageMs[i * 7 + s]!);
  const hop = f.hopMs[i * 2]! + f.hopMs[i * 2 + 1]!;
  return { stages, hop, total: stages.reduce((a, b) => a + b, 0) + hop };
}

export function binTimeline(f: Frames, columns: number): Bin[] {
  const n = f.count;
  if (!n || columns <= 0) return [];
  const per = Math.max(1, Math.ceil(n / columns));
  const bins: Bin[] = [];
  for (let from = 0; from < n; from += per) {
    const to = Math.min(n - 1, from + per - 1);
    let worst = from;
    let worstMs = -1;
    let speculative = false, tierB = false, spill = false;
    for (let i = from; i <= to; i++) {
      const t = tokenMs(f, i).total;
      if (t > worstMs) { worstMs = t; worst = i; }
      if (f.flags[i]! & 2) speculative = true;
      if (f.flags[i]! & 1) tierB = true;
      if (f.t2Layers[i]! > 0 || f.kvHostBlocks[i]! > 0) spill = true;
    }
    const { stages, hop, total } = tokenMs(f, worst);
    bins.push({ from, to, worst, stages, hop, total, speculative, tierB, spill });
  }
  return bins;
}

/** A y-axis top that ignores the rare outlier (99th percentile, at least the median × 2). */
export function scaleTop(bins: Bin[]): number {
  if (!bins.length) return 1;
  const t = bins.map((b) => b.total).sort((a, b) => a - b);
  const p99 = t[Math.min(t.length - 1, Math.floor(t.length * 0.99))]!;
  const med = t[Math.floor(t.length / 2)]!;
  return Math.max(p99, med * 2, 1) * 1.05;
}
