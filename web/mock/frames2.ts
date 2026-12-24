// Synthetic version 2 token frames (Qwen4 35B-A3B, docs/contracts/telemetry.md,
// engine/telemetry/frame.h TokenFrameV2) for mock mode and tests: no Qwen4
// trace is recorded in docs/contracts/fixtures yet. Deterministic from the
// seed; the values are plausible, not measured.

export const V2 = {
  size: 2000, visits: 40, topk: 8, experts: 256, qsaLayers: 10, qsaHeads: 16, bins: 4,
  off: {
    expert: 72, gate: 392, routerEntropy: 1032, cold: 1112, qsaHostRows: 1152, residNorm: 1192,
    attnEntropy: 1352, qsaSelect: 1672, kvRowsVram: 1752, kvRowsHost: 1760, kvRows: 1992,
  },
} as const;

/** IEEE half from a float (round to nearest; tiny values flush to zero; enough for telemetry). */
export function toHalf(x: number): number {
  const f = new Float32Array([x]);
  const u = new Uint32Array(f.buffer)[0]!;
  const sign = (u >>> 16) & 0x8000;
  const exp = ((u >>> 23) & 0xff) - 127 + 15;
  const mant = u & 0x7fffff;
  if (exp <= 0) return sign;
  if (exp >= 31) return sign | 0x7c00;
  return (sign | (exp << 10)) + ((mant + 0x1000) >> 13);
}

function rng(seed: number) {
  let s = (seed * 2654435761) >>> 0 || 1;
  return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
}

export interface V2Options {
  /** Position of the first frame. */
  pos0?: number;
  seed?: number;
  tierBEvery?: number;
  /** In `1m`, QSA reads selected rows from host RAM. */
  hostRows?: boolean;
  /** Rounds of `drafts` tokens are draft-and-verify rounds (0: never). */
  drafts?: number;
}

/** One synthetic token's values, shared by the binary frames and the live JSON frames. */
export interface V2Token {
  pos: number; token: number; next: number; flags: number;
  mtp: { len: number; accepted: number; row: number };
  kvHostBlocks: number; stageMs: number[]; hopMs: number[]; roundMs: number;
  experts: number[][]; gates: number[][]; routerEntropy: number[]; cold: number[]; qsaHostRows: number[];
  residNorm: number[] | null; attnEntropy: number[][] | null; qsaSelect: number[][] | null;
  kvRowsVram: number; kvRowsHost: number; kvRows: number;
}

export function v2Tokens(n: number, o: V2Options = {}): V2Token[] {
  const { pos0 = 512, seed = 7, tierBEvery = 16, hostRows = false, drafts = 3 } = o;
  const rnd = rng(seed);
  // Each layer favours a band of experts, so the heat map has structure.
  const band = Array.from({ length: V2.visits }, (_, v) => Math.floor((v * 53 + 17) % V2.experts));
  let token = 1000 + Math.floor(rnd() * 5000);
  const out: V2Token[] = [];
  for (let i = 0; i < n; i++) {
    const tierB = tierBEvery > 0 && i % tierBEvery === 0;
    const spec = drafts > 0 && i % drafts !== 0;
    const pos = pos0 + i;
    const next = 1000 + Math.floor(rnd() * 5000);
    const stageMs = [8.5 + rnd() * 1.5, 5.2 + rnd(), 0.55 + rnd() * 0.1, 0.3 + rnd() * 0.3, spec ? 0.35 : 0, 0, 0.08 + rnd() * 0.04];
    const experts: number[][] = [], gates: number[][] = [], routerEntropy: number[] = [], cold: number[] = [];
    for (let v = 0; v < V2.visits; v++) {
      const chosen = new Set<number>();
      while (chosen.size < V2.topk) chosen.add((band[v]! + Math.floor(rnd() * rnd() * 96)) % V2.experts);
      let rest = 1;
      const g = [...chosen].map((_, k) => {
        const x = k === V2.topk - 1 ? rest : rest * (0.25 + rnd() * 0.2);
        rest -= x;
        return x;
      });
      experts.push([...chosen]);
      gates.push(g);
      routerEntropy.push(2.6 + rnd() * 1.4);
      // Middle layers spill more experts out of VRAM.
      cold.push(Math.min(8, Math.floor(0.15 + 0.6 * Math.sin((Math.PI * v) / V2.visits) + rnd() * 0.9)));
    }
    const qsaHostRows = Array.from({ length: V2.qsaLayers }, () => (hostRows ? 200 + Math.floor(rnd() * 400) : 0));
    let residNorm: number[] | null = null, attnEntropy: number[][] | null = null, qsaSelect: number[][] | null = null;
    let kvRowsVram = 0, kvRowsHost = 0;
    if (tierB) {
      residNorm = Array.from({ length: V2.visits }, (_, v) => 20 + v * 3.5 + rnd() * 4);
      attnEntropy = Array.from({ length: V2.qsaLayers }, (_, q) => Array.from({ length: V2.qsaHeads }, (_, h) => 1 + ((h * 7 + q * 3) % 11) * 0.35 + rnd() * 0.5));
      qsaSelect = Array.from({ length: V2.qsaLayers }, (_, q) => {
        const near = 0.45 + rnd() * 0.25 - q * 0.015;
        const mid = (1 - near) * (0.5 + rnd() * 0.2);
        const far = (1 - near - mid) * (pos > 32768 ? 0.7 : 0.3);
        return [near, mid, far, Math.max(0, 1 - near - mid - far)];
      });
      const rows = (pos + 1) * V2.qsaLayers;
      kvRowsVram = hostRows ? Math.floor(rows * 0.4) : rows;
      kvRowsHost = rows - kvRowsVram;
    }
    out.push({
      pos, token, next, flags: (tierB ? 1 : 0) | (spec ? 2 : 0),
      mtp: { len: spec ? 2 : 0, accepted: spec ? (rnd() < 0.7 ? 2 : 1) : 0, row: spec ? i % drafts : 0 },
      kvHostBlocks: hostRows ? 12 : 0, stageMs, hopMs: [0.18 + rnd() * 0.05, 0], roundMs: stageMs.reduce((a, x) => a + x, 0) + 0.4,
      experts, gates, routerEntropy, cold, qsaHostRows, residNorm, attnEntropy, qsaSelect, kvRowsVram, kvRowsHost, kvRows: pos + 1,
    });
    token = next;
  }
  return out;
}

/** `n` version 2 frames, consecutive positions from `pos0`. */
export function encodeV2Frames(n: number, o: V2Options = {}): ArrayBuffer {
  const buf = new ArrayBuffer(n * V2.size);
  const dv = new DataView(buf);
  const bytes = new Uint8Array(buf);
  v2Tokens(n, o).forEach((t, i) => {
    const b = i * V2.size;
    dv.setUint32(b, 0x464c4f44, true);
    dv.setUint16(b + 4, 2, true);
    dv.setUint16(b + 6, t.flags, true);
    dv.setBigInt64(b + 8, BigInt(t.pos), true);
    dv.setInt32(b + 16, t.token, true);
    dv.setInt32(b + 20, t.next, true);
    bytes[b + 24] = t.mtp.len;
    bytes[b + 25] = t.mtp.accepted;
    bytes[b + 26] = t.mtp.row;
    bytes[b + 27] = 0;
    dv.setUint16(b + 28, t.kvHostBlocks, true);
    dv.setUint16(b + 30, 1, true); // model tag: Qwen4 35B-A3B
    t.stageMs.forEach((v, s) => dv.setFloat32(b + 32 + s * 4, v, true));
    dv.setFloat32(b + 60, t.hopMs[0]!, true);
    dv.setFloat32(b + 64, t.hopMs[1]!, true);
    dv.setFloat32(b + 68, t.roundMs, true);
    for (let v = 0; v < V2.visits; v++) {
      for (let k = 0; k < V2.topk; k++) {
        bytes[b + V2.off.expert + v * V2.topk + k] = t.experts[v]![k]!;
        dv.setUint16(b + V2.off.gate + (v * V2.topk + k) * 2, toHalf(t.gates[v]![k]!), true);
      }
      dv.setUint16(b + V2.off.routerEntropy + v * 2, toHalf(t.routerEntropy[v]!), true);
      bytes[b + V2.off.cold + v] = t.cold[v]!;
    }
    t.qsaHostRows.forEach((x, q) => dv.setUint32(b + V2.off.qsaHostRows + q * 4, x, true));
    if (t.residNorm) t.residNorm.forEach((x, v) => dv.setFloat32(b + V2.off.residNorm + v * 4, x, true));
    if (t.attnEntropy) t.attnEntropy.forEach((row, q) => row.forEach((x, h) => dv.setUint16(b + V2.off.attnEntropy + (q * V2.qsaHeads + h) * 2, toHalf(x), true)));
    if (t.qsaSelect) t.qsaSelect.forEach((row, q) => row.forEach((x, k) => dv.setUint16(b + V2.off.qsaSelect + (q * V2.bins + k) * 2, toHalf(x), true)));
    if (t.flags & 1) {
      dv.setBigInt64(b + V2.off.kvRowsVram, BigInt(t.kvRowsVram), true);
      dv.setBigInt64(b + V2.off.kvRowsHost, BigInt(t.kvRowsHost), true);
    }
    dv.setBigInt64(b + V2.off.kvRows, BigInt(t.kvRows), true);
  });
  return buf;
}

/** The same tokens as /api/live JSON frames (LiveFrame, version 2). */
export function v2LiveFrames(n: number, o: V2Options = {}): Record<string, unknown>[] {
  return v2Tokens(n, o).map((t) => ({
    version: 2, pos: t.pos, token: t.token, next: t.next, flags: t.flags, mtp: t.mtp, t2_layers: 0, kv_host_blocks: t.kvHostBlocks,
    stage_ms: t.stageMs, hop_ms: t.hopMs, round_ms: t.roundMs, experts: t.experts, gates: t.gates, router_entropy: t.routerEntropy,
    cold: t.cold, qsa_host_rows: t.qsaHostRows,
    ...(t.residNorm ? { resid_norm: t.residNorm, attn_entropy: t.attnEntropy, qsa_select: t.qsaSelect, kv_rows_vram: t.kvRowsVram, kv_rows_host: t.kvRowsHost } : {}),
    kv_rows: t.kvRows, skipped: 0,
  }));
}
