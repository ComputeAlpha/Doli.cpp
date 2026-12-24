// The routing grid's data: layer visits × experts (Inkling 48 × 128, Qwen4
// 40 × 256; the model's layout says). `live` holds a
// decaying intensity per cell, bumped by each token's routed experts and
// gate weights; `heat` counts every routing seen, for the history view.
// Packed for a texture: row = expert, column = visit, one byte.

export const VISITS = 48;
export const EXPERTS = 128;
export const TOPK = 8;

export interface TokenRouting {
  /** visits × top-k expert ids, flattened. */
  experts: ArrayLike<number>;
  /** matching gate weights. */
  gates: ArrayLike<number>;
}

export class GridModel {
  readonly live: Float32Array;
  readonly heat: Float32Array;
  readonly bytes: Uint8Array;
  tokens = 0;

  constructor(readonly visits = VISITS, readonly experts = EXPERTS, readonly topk = TOPK) {
    this.live = new Float32Array(visits * experts);
    this.heat = new Float32Array(visits * experts);
    this.bytes = new Uint8Array(visits * experts);
  }

  /** Add one token. Gates are scaled to the token's largest so every token lights fully. */
  push(t: TokenRouting) {
    const { visits: V, experts: E, topk: K } = this;
    let max = 0;
    for (let k = 0; k < V * K; k++) max = Math.max(max, t.gates[k] ?? 0);
    for (let v = 0; v < V; v++) {
      for (let k = 0; k < K; k++) {
        const e = t.experts[v * K + k];
        if (e === undefined || e < 0 || e >= E) continue;
        const i = e * V + v;
        const g = max ? t.gates[v * K + k]! / max : 1;
        this.live[i] = Math.max(this.live[i]!, 0.35 + 0.65 * g);
        this.heat[i]! += 1;
      }
    }
    this.tokens++;
  }

  /** Fade the live layer; `dt` seconds, half-life `half` seconds. */
  decay(dt: number, half = 0.35) {
    const f = Math.pow(0.5, dt / half);
    for (let i = 0; i < this.live.length; i++) this.live[i]! *= f;
  }

  reset() {
    this.live.fill(0);
    this.heat.fill(0);
    this.tokens = 0;
  }

  /** Bytes for the texture: live intensity, or heat as a share of the busiest cell (square-root scaled). */
  pack(mode: "live" | "heat"): Uint8Array {
    if (mode === "live") {
      for (let i = 0; i < this.live.length; i++) this.bytes[i] = Math.min(255, this.live[i]! * 255) | 0;
    } else {
      let max = 0;
      for (let i = 0; i < this.heat.length; i++) max = Math.max(max, this.heat[i]!);
      for (let i = 0; i < this.heat.length; i++) this.bytes[i] = max ? (Math.sqrt(this.heat[i]! / max) * 255) | 0 : 0;
    }
    return this.bytes;
  }
}

/** Visit → column group: 0 prefix (0–5), 1–3 loop passes (6–41), 4 suffix (42–47). */
export function visitGroup(v: number): number {
  return v < 6 ? 0 : v < 42 ? 1 + Math.floor((v - 6) / 12) : 4;
}

/** A token with random routing, for benchmarks and demos (deterministic from `seed`). */
export function syntheticToken(seed: number, VISITS = 48, EXPERTS = 128): TokenRouting {
  let s = seed * 2654435761 >>> 0;
  const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  const experts = new Int16Array(VISITS * TOPK);
  const gates = new Float32Array(VISITS * TOPK);
  for (let v = 0; v < VISITS; v++) {
    const base = Math.floor(rnd() * 96);
    for (let k = 0; k < TOPK; k++) {
      experts[v * TOPK + k] = (base + Math.floor(rnd() * 32) + k * 3) % EXPERTS;
      gates[v * TOPK + k] = rnd() * (1 - k * 0.1);
    }
  }
  return { experts, gates };
}
