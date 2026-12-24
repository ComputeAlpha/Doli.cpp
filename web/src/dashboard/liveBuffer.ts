// The live feed as a rolling window of decoded frames, in the same columnar
// shape as stored run frames, so every view draws either source the same way.

import type { Schemas } from "../api/client";
import { allocFrames, QSA_BINS, QSA_HEADS, QSA_LAYERS, TOPK, type Frames } from "../telemetry/frames";

type LiveFrame = Schemas["LiveFrame"];

export const LIVE_WINDOW = 600;

/** A live frame's version: given since openapi 1.1.0; before, every frame was version 1. */
export function liveVersion(x: LiveFrame): number {
  return x.version ?? (x.experts.length === 40 ? 2 : 1);
}

/** Decodes the frames of the newest frame's version (a model change restarts the window). */
export function framesFromLive(all: LiveFrame[]): Frames {
  const version = all.length ? liveVersion(all.at(-1)!) : 1;
  const list = all.filter((x) => liveVersion(x) === version);
  const n = list.length;
  const f = allocFrames(n, version);
  const V = f.visits;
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
    x.experts.slice(0, V).forEach((row, v) => row.slice(0, TOPK).forEach((e, k) => (f.experts[(i * V + v) * TOPK + k] = e)));
    (x.gates ?? []).slice(0, V).forEach((row, v) => row.slice(0, TOPK).forEach((g, k) => (f.gates[(i * V + v) * TOPK + k] = g)));
    (x.router_entropy ?? []).slice(0, V).forEach((v, k) => (f.routerEntropy[i * V + k] = v));
    (x.resid_norm ?? []).slice(0, V).forEach((v, k) => (f.residNorm[i * V + k] = v));
    if (version === 1) {
      const ld = x.loop_delta ?? [];
      (ld[0] ?? []).slice(0, 12).forEach((v, k) => (f.loopDelta[i * 24 + k] = v));
      (ld[1] ?? []).slice(0, 12).forEach((v, k) => (f.loopDelta[i * 24 + 12 + k] = v));
    } else {
      (x.cold ?? []).slice(0, V).forEach((v, k) => (f.cold[i * V + k] = v));
      (x.qsa_host_rows ?? []).slice(0, QSA_LAYERS).forEach((v, k) => (f.qsaHostRows[i * QSA_LAYERS + k] = v));
      const B = QSA_BINS.length;
      (x.qsa_select ?? []).slice(0, QSA_LAYERS).forEach((row, q) => row.slice(0, B).forEach((v, k) => (f.qsaSelect[(i * QSA_LAYERS + q) * B + k] = v)));
      (x.attn_entropy ?? []).slice(0, QSA_LAYERS).forEach((row, q) => row.slice(0, QSA_HEADS).forEach((v, h) => (f.attnEntropy[(i * QSA_LAYERS + q) * QSA_HEADS + h] = v)));
      f.kvRowsVram[i] = x.kv_rows_vram ?? 0;
      f.kvRowsHost[i] = x.kv_rows_host ?? 0;
    }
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
