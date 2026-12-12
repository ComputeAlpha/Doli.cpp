// Decoder for Tier A token frames (docs/contracts/telemetry.md, version 1,
// 2,000 bytes, little-endian, no padding). Produces columnar typed arrays so
// views can draw thousands of tokens without per-token objects. Runs in a
// Web Worker (frames.worker.ts) for large ranges; pure, so it is unit tested.

export const FRAME_SIZE = 2000;
export const FRAME_MAGIC = 0x464c4f44; // "DOLF"
export const FRAME_VERSION = 1;
export const VISITS = 48;
export const TOPK = 8;
export const STAGES = ["prefix", "pass 1", "pass 2", "pass 3", "suffix", "head", "sampling"] as const;

/** Visit index → [layer, pass]. Visits 0–5: layers 0–5; 6–41: layers 6–17 three times; 42–47: layers 18–23. */
export function visitLayer(v: number): { layer: number; pass: 0 | 1 | 2 | 3 } {
  if (v < 6) return { layer: v, pass: 0 };
  if (v < 42) return { layer: 6 + ((v - 6) % 12), pass: (1 + Math.floor((v - 6) / 12)) as 1 | 2 | 3 };
  return { layer: v - 24, pass: 0 };
}

export interface Frames {
  count: number;
  /** Index of the first frame in the run. */
  start: number;
  flags: Uint16Array;
  pos: Float64Array;
  token: Int32Array;
  next: Int32Array;
  mtpLen: Uint8Array;
  mtpAccepted: Uint8Array;
  mtpRow: Uint8Array;
  t2Layers: Uint8Array;
  kvHostBlocks: Uint16Array;
  /** count × 7 */
  stageMs: Float32Array;
  /** count × 2 */
  hopMs: Float32Array;
  roundMs: Float32Array;
  /** count × 48 × 8 */
  experts: Uint8Array;
  /** count × 48 × 8 */
  gates: Float32Array;
  /** count × 48 */
  routerEntropy: Float32Array;
  /** count × 48 (Tier B; 0 when not valid) */
  residNorm: Float32Array;
  /** count × 24: pass 1→2 for 12 core layers, then pass 2→3 */
  loopDelta: Float32Array;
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

export function decodeFrames(buf: ArrayBuffer, start = 0, frameSize = FRAME_SIZE): Frames {
  if (frameSize !== FRAME_SIZE) throw new FrameError(`frame size ${frameSize}, expected ${FRAME_SIZE}`);
  if (buf.byteLength % frameSize) throw new FrameError(`${buf.byteLength} bytes is not a whole number of frames`);
  const n = buf.byteLength / frameSize;
  const dv = new DataView(buf);
  const out: Frames = {
    count: n, start,
    flags: new Uint16Array(n), pos: new Float64Array(n), token: new Int32Array(n), next: new Int32Array(n),
    mtpLen: new Uint8Array(n), mtpAccepted: new Uint8Array(n), mtpRow: new Uint8Array(n), t2Layers: new Uint8Array(n), kvHostBlocks: new Uint16Array(n),
    stageMs: new Float32Array(n * 7), hopMs: new Float32Array(n * 2), roundMs: new Float32Array(n),
    experts: new Uint8Array(n * VISITS * TOPK), gates: new Float32Array(n * VISITS * TOPK),
    routerEntropy: new Float32Array(n * VISITS), residNorm: new Float32Array(n * VISITS), loopDelta: new Float32Array(n * 24),
    kvRows: new Float64Array(n),
  };
  const bytes = new Uint8Array(buf);
  for (let i = 0; i < n; i++) {
    const o = i * frameSize;
    const magic = dv.getUint32(o, true);
    if (magic !== FRAME_MAGIC) throw new FrameError(`frame ${start + i}: bad magic 0x${magic.toString(16)}`);
    const version = dv.getUint16(o + 4, true);
    if (version !== FRAME_VERSION) throw new FrameError(`frame ${start + i}: version ${version}, this app reads ${FRAME_VERSION}`);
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
    out.experts.set(bytes.subarray(o + 72, o + 72 + VISITS * TOPK), i * VISITS * TOPK);
    for (let k = 0; k < VISITS * TOPK; k++) out.gates[i * VISITS * TOPK + k] = f16tab[dv.getUint16(o + 456 + k * 2, true)]!;
    for (let v = 0; v < VISITS; v++) out.routerEntropy[i * VISITS + v] = f16tab[dv.getUint16(o + 1224 + v * 2, true)]!;
    if (flags & 1) {
      for (let v = 0; v < VISITS; v++) out.residNorm[i * VISITS + v] = dv.getFloat32(o + 1320 + v * 4, true);
      for (let k = 0; k < 24; k++) out.loopDelta[i * 24 + k] = dv.getFloat32(o + 1512 + k * 4, true);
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
  const out = { count, start: first.start } as Frames;
  for (const k of Object.keys(first) as (keyof Frames)[]) {
    const v = first[k];
    if (!ArrayBuffer.isView(v)) continue;
    const C = v.constructor as new (n: number) => typeof v & { set(a: ArrayLike<number>, o: number): void; length: number };
    const per = (v as unknown as { length: number }).length / first.count;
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
