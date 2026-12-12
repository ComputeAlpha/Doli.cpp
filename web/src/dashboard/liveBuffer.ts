// The live feed as a rolling window of decoded frames, in the same columnar
// shape as stored run frames, so every view draws either source the same way.

import type { Schemas } from "../api/client";
import { TOPK, VISITS, type Frames } from "../telemetry/frames";

type LiveFrame = Schemas["LiveFrame"];

export const LIVE_WINDOW = 600;

export function framesFromLive(list: LiveFrame[]): Frames {
  const n = list.length;
  const f: Frames = {
    count: n, start: 0,
    flags: new Uint16Array(n), pos: new Float64Array(n), token: new Int32Array(n), next: new Int32Array(n),
    mtpLen: new Uint8Array(n), mtpAccepted: new Uint8Array(n), mtpRow: new Uint8Array(n), t2Layers: new Uint8Array(n), kvHostBlocks: new Uint16Array(n),
    stageMs: new Float32Array(n * 7), hopMs: new Float32Array(n * 2), roundMs: new Float32Array(n),
    experts: new Uint8Array(n * VISITS * TOPK), gates: new Float32Array(n * VISITS * TOPK),
    routerEntropy: new Float32Array(n * VISITS), residNorm: new Float32Array(n * VISITS), loopDelta: new Float32Array(n * 24), kvRows: new Float64Array(n),
  };
  list.forEach((x, i) => {
    f.flags[i] = x.flags ?? 0;
    f.pos[i] = x.pos;
    f.token[i] = x.token;
    f.next[i] = x.next ?? -1;
    const m = (x.mtp ?? {}) as { len?: number; accepted?: number; row?: number };
    f.mtpLen[i] = m.len ?? 0;
    f.mtpAccepted[i] = m.accepted ?? 0;
    f.mtpRow[i] = m.row ?? 0;
    f.t2Layers[i] = x.t2_layers ?? 0;
    f.kvHostBlocks[i] = x.kv_host_blocks ?? 0;
    (x.stage_ms ?? []).slice(0, 7).forEach((v, k) => (f.stageMs[i * 7 + k] = v));
    (x.hop_ms ?? []).slice(0, 2).forEach((v, k) => (f.hopMs[i * 2 + k] = v));
    f.roundMs[i] = x.round_ms ?? 0;
    x.experts.slice(0, VISITS).forEach((row, v) => row.slice(0, TOPK).forEach((e, k) => (f.experts[(i * VISITS + v) * TOPK + k] = e)));
    (x.gates ?? []).slice(0, VISITS).forEach((row, v) => row.slice(0, TOPK).forEach((g, k) => (f.gates[(i * VISITS + v) * TOPK + k] = g)));
    (x.router_entropy ?? []).slice(0, VISITS).forEach((v, k) => (f.routerEntropy[i * VISITS + k] = v));
    (x.resid_norm ?? []).slice(0, VISITS).forEach((v, k) => (f.residNorm[i * VISITS + k] = v));
    const ld = x.loop_delta ?? [];
    (ld[0] ?? []).slice(0, 12).forEach((v, k) => (f.loopDelta[i * 24 + k] = v));
    (ld[1] ?? []).slice(0, 12).forEach((v, k) => (f.loopDelta[i * 24 + 12 + k] = v));
    f.kvRows[i] = x.kv_rows ?? 0;
  });
  return f;
}

/** A rolling window of live frames; `version` changes on every push. */
export class LiveWindow {
  private list: LiveFrame[] = [];
  private cache: Frames | null = null;
  version = 0;
  skipped = 0;
  received = 0;
  push(f: LiveFrame) {
    this.list.push(f);
    if (this.list.length > LIVE_WINDOW) this.list.shift();
    this.skipped += f.skipped;
    this.received++;
    this.cache = null;
    this.version++;
  }
  frames(): Frames {
    return (this.cache ??= framesFromLive(this.list));
  }
  /** About how many real tokens one shown frame stands for. */
  sampling(): number {
    return this.received ? (this.received + this.skipped) / this.received : 1;
  }
}
