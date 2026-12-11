import { useQuery } from "@tanstack/react-query";
import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api/client";
import { MiniBars } from "../runs/MiniBars";
import type { Frames } from "../telemetry/frames";
import type { Scope } from "./DashboardPage";
import { useGl } from "./gl";
import { createHeatmap, RAMP_VIOLET } from "./heatmap";

const COLS = 240;

/**
 * Tier B tokens only (the loop change is measured every Nth token). Returns,
 * per pass pair, a 12-row × COLS byte image (newest token on the right), each
 * layer scaled to its own maximum unless `shared`.
 */
export function loopImages(f: Frames | null, shared: boolean): { a: Uint8Array; b: Uint8Array; tokens: number; max: number[] } {
  const a = new Uint8Array(COLS * 12), b = new Uint8Array(COLS * 12);
  const rows: number[] = [];
  if (f) for (let i = 0; i < f.count; i++) if (f.flags[i]! & 1) rows.push(i);
  const take = rows.slice(-COLS);
  const max = new Array<number>(24).fill(0);
  for (const i of take) for (let k = 0; k < 24; k++) max[k] = Math.max(max[k]!, f!.loopDelta[i * 24 + k]!);
  const all = Math.max(1e-9, ...max);
  // Each token spans COLS / n columns, so a short run still fills the width.
  const n = take.length;
  take.forEach((i, j) => {
    const c0 = Math.floor((j * COLS) / n), c1 = Math.max(c0 + 1, Math.floor(((j + 1) * COLS) / n));
    for (let l = 0; l < 12; l++) {
      const d12 = f!.loopDelta[i * 24 + l]!, d23 = f!.loopDelta[i * 24 + 12 + l]!;
      const va = Math.round((d12 / (shared ? all : Math.max(1e-9, max[l]!))) * 255);
      const vb = Math.round((d23 / (shared ? all : Math.max(1e-9, max[12 + l]!))) * 255);
      for (let c = c0; c < c1; c++) { a[l * COLS + c] = va; b[l * COLS + c] = vb; }
    }
  });
  return { a, b, tokens: take.length, max };
}

export function LoopPanel({ frames, scope, live }: { frames: Frames | null; scope: Scope; live: boolean }) {
  const [shared, setShared] = useState(false);
  const canvas = useRef<HTMLCanvasElement>(null);
  const img = useMemo(() => loopImages(frames, shared), [frames, shared]);
  const means = useQuery({
    queryKey: ["analytics", "loop", scope],
    queryFn: ({ signal }) => api("get", "/api/analytics/loop", { query: scope, signal }),
    staleTime: 30_000,
  });
  const { handle, lost } = useGl(canvas, {
    init: (regl) => ({ a: createHeatmap(regl, COLS, 12), b: createHeatmap(regl, COLS, 12), regl }),
    draw: (s, regl, w, h, dpr) => {
      regl.clear({ color: [0, 0, 0, 1] });
      const gap = 10 * dpr;
      const hh = (h - gap) / 2;
      s.a.upload(img.a);
      s.b.upload(img.b);
      s.a.draw({ w, h, x: 0, y: 0, width: w, height: hh, groups: [COLS], gap: 0, ramp: RAMP_VIOLET, lines: true });
      s.b.draw({ w, h, x: 0, y: hh + gap, width: w, height: hh, groups: [COLS], gap: 0, ramp: RAMP_VIOLET, lines: true });
    },
  }, false);
  useEffect(() => handle.current.invalidate());
  const ld = (means.data?.loop_delta ?? {}) as { pass12?: number[]; pass23?: number[] };
  return (
    <section className="card dash-panel" aria-label="Loop view">
      <header className="dash-head">
        <h2 className="section-title">Loop</h2>
        <label className="small muted"><input type="checkbox" checked={shared} onChange={(e) => setShared(e.target.checked)} /> one scale for all layers</label>
        <span className="spacer" />
        <span className="small muted mono">{img.tokens} Tier B tokens{live ? " (live, sampled)" : ""}</span>
      </header>
      <p className="small muted dash-note">How much each core layer's output changes between passes, token by token (newest on the right). Rows: layers 6–17, top to bottom.</p>
      <div className="loop-rows">
        <div className="loop-labels small muted" aria-hidden><span>pass 1 → 2</span><span>pass 2 → 3</span></div>
        <canvas ref={canvas} className="loop-canvas" role="img" aria-label="Loop change per core layer over the token timeline" />
      </div>
      {!img.tokens ? <p className="muted small">No Tier B tokens in this source yet.</p> : null}
      {ld.pass12 ? (
        <div>
          <h3 className="small dash-sub">Mean over {means.data?.runs} runs ({means.data?.tier_b_frames} Tier B tokens)</h3>
          <MiniBars label="Mean loop change by core layer" labels={(k) => `L${k + 6}`} height={44}
            series={[{ name: "pass 1 → 2", values: ld.pass12, color: "#d500f9" }, ...(ld.pass23 ? [{ name: "pass 2 → 3", values: ld.pass23, color: "#7c4dff" }] : [])]} />
        </div>
      ) : null}
      {lost ? <p className="danger small">{lost}</p> : null}
    </section>
  );
}
