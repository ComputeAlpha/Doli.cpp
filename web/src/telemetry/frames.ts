// Decoder for token frames (docs/contracts/telemetry.md, 2,000 bytes,
// little-endian, no padding). Version 1 is Inkling 2 Mini (48 layer visits,
// the loop); version 2 is Qwen4 35B-A3B (40 visits, cold experts, QSA). The
// header is the same in both. Produces columnar typed arrays so views can
// draw thousands of tokens without per-token objects. Runs in a Web Worker
// (frames.worker.ts) for large ranges; pure, so it is unit tested.

export const FRAME_SIZE = 2000;
export const FRAME_MAGIC = 0x464c4f44; // "DOLF"
/** The frame versions this app reads. */
export const FRAME_VERSIONS = [1, 2] as const;
export const TOPK = 8;
/** Version 1 layer visits (kept for older callers; use `visitsOf`). */
export const VISITS = 48;
export const QSA_LAYERS = 10;
export const QSA_HEADS = 16;
/** Distance bins of qsa_select (the analytics name them "4k", "32k", "256k", "1m": the last is beyond 256K). */
export const QSA_BINS = ["4k", "32k", "256k", "1m"] as const;
/** Stage names by frame version (stage_ms[7]; index 6 is host sampling in both). */
export const STAGES_V1 = ["prefix", "pass 1", "pass 2", "pass 3", "suffix", "head", "sampling"] as const;
export const STAGES_V2 = ["stage 1", "stage 2", "head", "cpu experts", "mtp draft", "reserved", "sampling"] as const;
export const STAGES = STAGES_V1;

export function stagesOf(version: number): readonly string[] {
  return version === 2 ? STAGES_V2 : STAGES_V1;
}

export function visitsOf(version: number): number {
  return version === 2 ? 40 : 48;
}

/** QSA (sparse attention) layers of Qwen4: 3, 7, ..., 39. */
export function qsaLayer(q: number): number {
  return q * 4 + 3;
}

/**
 * Visit index → [layer, pass]. Version 1: visits 0–5 are layers 0–5; 6–41
 * layers 6–17 three times; 42–47 layers 18–23. Version 2: one visit per layer.
 */
export function visitLayer(v: number, version = 1): { layer: number; pass: 0 | 1 | 2 | 3 } {
  if (version === 2) return { layer: v, pass: 0 };
  if (v < 6) return { layer: v, pass: 0 };
  if (v < 42) return { layer: 6 + ((v - 6) % 12), pass: (1 + Math.floor((v - 6) / 12)) as 1 | 2 | 3 };
  return { layer: v - 24, pass: 0 };
}

export interface Frames {
  count: number;
  /** Index of the first frame in the run. */
  start: number;
  /** Frame version: 1 Inkling, 2 Qwen4. */
  version: number;
  /** Layer visits per token (48 or 40). */
  visits: number;
  flags: Uint16Array;
  pos: Float64Array;
  token: Int32Array;
  next: Int32Array;
  mtpLen: Uint8Array;
  mtpAccepted: Uint8Array;
  mtpRow: Uint8Array;
  t2Layers: Uint8Array;
  kvHostBlocks: Uint16Array;
  /** count × 7 (names: stagesOf(version)) */
  stageMs: Float32Array;
  /** count × 2 */
  hopMs: Float32Array;
  roundMs: Float32Array;
  /** count × visits × 8 */
  experts: Uint8Array;
  /** count × visits × 8 */
  gates: Float32Array;
  /** count × visits */
  routerEntropy: Float32Array;
  /** count × visits (Tier B; 0 when not valid) */
  residNorm: Float32Array;
  /** Version 1: count × 24, pass 1→2 for 12 core layers, then pass 2→3. Empty in version 2. */
  loopDelta: Float32Array;
  /** Version 2: count × 40, experts of each visit's top-8 not resident in VRAM. Empty in version 1. */
  cold: Uint8Array;
  /** Version 2: count × 10, selected K/V rows read from host RAM per QSA layer. */
  qsaHostRows: Uint32Array;
  /** Version 2 (Tier B): count × 10 × 4, share of selected blocks within 4K, 32K, 256K, beyond. */
  qsaSelect: Float32Array;
  /** Version 2 (Tier B): count × 10 × 16, attention entropy per QSA layer and head (nats). */
  attnEntropy: Float32Array;
  /** Version 2 (Tier B): K/V positions in VRAM and in host RAM, summed over QSA layers. */
  kvRowsVram: Float64Array;
  kvRowsHost: Float64Array;
  kvRows: Float64Array;
}

const f16tab = new Float32Array(65536);
for (let h = 0; h < 65536; h++) {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const m = h & 0x3ff;
  f16tab[h] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
}
export function f16(h: number): number {
  return f16tab[h & 0xffff]!;
}

export class FrameError extends Error {}

/** Empty columns for `n` frames of `version`. */
export function allocFrames(n: number, version: number, start = 0): Frames {
  const V = visitsOf(version);
  const v2 = version === 2;
  return {
    count: n, start, version, visits: V,
    flags: new Uint16Array(n), pos: new Float64Array(n), token: new Int32Array(n), next: new Int32Array(n),
    mtpLen: new Uint8Array(n), mtpAccepted: new Uint8Array(n), mtpRow: new Uint8Array(n), t2Layers: new Uint8Array(n), kvHostBlocks: new Uint16Array(n),
    stageMs: new Float32Array(n * 7), hopMs: new Float32Array(n * 2), roundMs: new Float32Array(n),
    experts: new Uint8Array(n * V * TOPK), gates: new Float32Array(n * V * TOPK),
    routerEntropy: new Float32Array(n * V), residNorm: new Float32Array(n * V),
    loopDelta: new Float32Array(v2 ? 0 : n * 24),
    cold: new Uint8Array(v2 ? n * V : 0),
    qsaHostRows: new Uint32Array(v2 ? n * QSA_LAYERS : 0),
    qsaSelect: new Float32Array(v2 ? n * QSA_LAYERS * QSA_BINS.length : 0),
    attnEntropy: new Float32Array(v2 ? n * QSA_LAYERS * QSA_HEADS : 0),
    kvRowsVram: new Float64Array(n), kvRowsHost: new Float64Array(n),
    kvRows: new Float64Array(n),
  };
}

export function decodeFrames(buf: ArrayBuffer, start = 0, frameSize = FRAME_SIZE): Frames {
  if (frameSize !== FRAME_SIZE) throw new FrameError(`frame size ${frameSize}, expected ${FRAME_SIZE}`);
  if (buf.byteLength % frameSize) throw new FrameError(`${buf.byteLength} bytes is not a whole number of frames`);
  const n = buf.byteLength / frameSize;
  const dv = new DataView(buf);
  const version = n ? dv.getUint16(4, true) : 1;
  if (!(FRAME_VERSIONS as readonly number[]).includes(version)) throw new FrameError(`frame ${start}: version ${version}, this app reads ${FRAME_VERSIONS.join(" and ")}`);
  const out = allocFrames(n, version, start);
  const V = out.visits;
  const bytes = new Uint8Array(buf);
  for (let i = 0; i < n; i++) {
    const o = i * frameSize;
    const magic = dv.getUint32(o, true);
    if (magic !== FRAME_MAGIC) throw new FrameError(`frame ${start + i}: bad magic 0x${magic.toString(16)}`);
    const ver = dv.getUint16(o + 4, true);
    if (ver !== version) throw new FrameError(`frame ${start + i}: version ${ver} among version ${version} frames`);
    const flags = dv.getUint16(o + 6, true);
    out.flags[i] = flags;
    out.pos[i] = Number(dv.getBigInt64(o + 8, true));
    out.token[i] = dv.getInt32(o + 16, true);
    out.next[i] = dv.getInt32(o + 20, true);
    out.mtpLen[i] = bytes[o + 24]!;
    out.mtpAccepted[i] = bytes[o + 25]!;
    out.mtpRow[i] = bytes[o + 26]!;
    out.t2Layers[i] = bytes[o + 27]!;
    out.kvHostBlocks[i] = dv.getUint16(o + 28, true);
    for (let s = 0; s < 7; s++) out.stageMs[i * 7 + s] = dv.getFloat32(o + 32 + s * 4, true);
    out.hopMs[i * 2] = dv.getFloat32(o + 60, true);
    out.hopMs[i * 2 + 1] = dv.getFloat32(o + 64, true);
    out.roundMs[i] = dv.getFloat32(o + 68, true);
    out.experts.set(bytes.subarray(o + 72, o + 72 + V * TOPK), i * V * TOPK);
    if (version === 1) {
      for (let k = 0; k < V * TOPK; k++) out.gates[i * V * TOPK + k] = f16tab[dv.getUint16(o + 456 + k * 2, true)]!;
      for (let v = 0; v < V; v++) out.routerEntropy[i * V + v] = f16tab[dv.getUint16(o + 1224 + v * 2, true)]!;
      if (flags & 1) {
        for (let v = 0; v < V; v++) out.residNorm[i * V + v] = dv.getFloat32(o + 1320 + v * 4, true);
        for (let k = 0; k < 24; k++) out.loopDelta[i * 24 + k] = dv.getFloat32(o + 1512 + k * 4, true);
      }
    } else {
      // TokenFrameV2 (engine/telemetry/frame.h asserts these offsets).
      for (let k = 0; k < V * TOPK; k++) out.gates[i * V * TOPK + k] = f16tab[dv.getUint16(o + 392 + k * 2, true)]!;
      for (let v = 0; v < V; v++) out.routerEntropy[i * V + v] = f16tab[dv.getUint16(o + 1032 + v * 2, true)]!;
      out.cold.set(bytes.subarray(o + 1112, o + 1112 + V), i * V);
      for (let q = 0; q < QSA_LAYERS; q++) out.qsaHostRows[i * QSA_LAYERS + q] = dv.getUint32(o + 1152 + q * 4, true);
      if (flags & 1) {
        for (let v = 0; v < V; v++) out.residNorm[i * V + v] = dv.getFloat32(o + 1192 + v * 4, true);
        for (let k = 0; k < QSA_LAYERS * QSA_HEADS; k++) out.attnEntropy[i * QSA_LAYERS * QSA_HEADS + k] = f16tab[dv.getUint16(o + 1352 + k * 2, true)]!;
        for (let k = 0; k < QSA_LAYERS * QSA_BINS.length; k++) out.qsaSelect[i * QSA_LAYERS * QSA_BINS.length + k] = f16tab[dv.getUint16(o + 1672 + k * 2, true)]!;
        out.kvRowsVram[i] = Number(dv.getBigInt64(o + 1752, true));
        out.kvRowsHost[i] = Number(dv.getBigInt64(o + 1760, true));
      }
    }
    out.kvRows[i] = Number(dv.getBigInt64(o + 1992, true));
  }
  return out;
}

/** Every typed array of a Frames, for transfer out of a worker. */
export function transferables(f: Frames): ArrayBuffer[] {
  return Object.values(f).filter((v): v is ArrayBufferView => ArrayBuffer.isView(v)).map((v) => v.buffer as ArrayBuffer);
}

export function concatFrames(parts: Frames[]): Frames {
  if (parts.length === 1) return parts[0]!;
  const count = parts.reduce((n, p) => n + p.count, 0);
  const first = parts[0]!;
  if (parts.some((p) => p.version !== first.version)) throw new FrameError("ranges of different frame versions");
  const out = { count, start: first.start, version: first.version, visits: first.visits } as Frames;
  for (const k of Object.keys(first) as (keyof Frames)[]) {
    const v = first[k];
    if (!ArrayBuffer.isView(v)) continue;
    const C = v.constructor as new (n: number) => typeof v & { set(a: ArrayLike<number>, o: number): void; length: number };
    const per = first.count ? (v as unknown as { length: number }).length / first.count : 0;
    const arr = new C(count * per);
    let o = 0;
    for (const p of parts) {
      const a = p[k] as unknown as ArrayLike<number> & { length: number };
      arr.set(a, o);
      o += a.length;
    }
    (out as unknown as Record<string, unknown>)[k] = arr;
  }
  return out;
}
