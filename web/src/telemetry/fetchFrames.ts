// GET /api/runs/{id}/frames in ranges, decoded off the main thread
// (frontend.md §6). Refuses frame versions this build does not read.

import { errorFrom } from "../api/client";
import { concatFrames, FRAME_VERSIONS, type Frames } from "./frames";
import type { DecodeReply, DecodeRequest } from "./frames.worker";

let worker: Worker | null = null;
let seq = 0;
const pending = new Map<number, (r: DecodeReply) => void>();

function decodeInWorker(buf: ArrayBuffer, start: number, frameSize: number): Promise<Frames> {
  if (!worker) {
    worker = new Worker(new URL("./frames.worker.ts", import.meta.url), { type: "module" });
    worker.onmessage = (e: MessageEvent<DecodeReply>) => {
      pending.get(e.data.id)?.(e.data);
      pending.delete(e.data.id);
    };
  }
  const id = ++seq;
  return new Promise((resolve, reject) => {
    pending.set(id, (r) => (r.ok ? resolve(r.frames) : reject(new Error(r.error))));
    worker!.postMessage({ id, buf, start, frameSize } satisfies DecodeRequest, [buf]);
  });
}

export interface RunFrames {
  frames: Frames | null;
  total: number;
  /** Set when the run has no trace file (404 no_trace). */
  noTrace: boolean;
}

const PAGE = 16384;

export async function fetchRunFrames(runId: number, opts: { signal?: AbortSignal; max?: number; onProgress?: (loaded: number, total: number) => void } = {}): Promise<RunFrames> {
  const parts: Frames[] = [];
  let start = 0;
  let total = Infinity;
  const max = opts.max ?? 200_000;
  while (start < Math.min(total, max)) {
    const init: RequestInit = opts.signal ? { signal: opts.signal } : {};
    const r = await fetch(`/api/runs/${runId}/frames?start=${start}&count=${Math.min(PAGE, max - start)}`, init);
    if (r.status === 404) {
      const e = await errorFrom(r);
      if (e.code === "no_trace") return { frames: null, total: 0, noTrace: true };
      throw e;
    }
    if (!r.ok) throw await errorFrom(r);
    const version = Number(r.headers.get("X-Frame-Version"));
    if (!(FRAME_VERSIONS as readonly number[]).includes(version)) throw new Error(`Frame version ${version}; this app reads versions ${FRAME_VERSIONS.join(" and ")}`);
    const size = Number(r.headers.get("X-Frame-Size"));
    const count = Number(r.headers.get("X-Frame-Count"));
    total = Number(r.headers.get("X-Frame-Total"));
    const buf = await r.arrayBuffer();
    if (count === 0) break;
    parts.push(await decodeInWorker(buf, start, size));
    start += count;
    opts.onProgress?.(start, total);
  }
  return { frames: parts.length ? concatFrames(parts) : null, total: Number.isFinite(total) ? total : 0, noTrace: false };
}
