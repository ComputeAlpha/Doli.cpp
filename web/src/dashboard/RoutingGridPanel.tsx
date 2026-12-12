import { useQuery } from "@tanstack/react-query";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, type Schemas } from "../api/client";
import { useLive } from "../stores/live";
import { visitLayer, type Frames } from "../telemetry/frames";
import { useGl } from "./gl";
import { EXPERTS, GridModel, VISITS } from "./gridModel";
import { createHeatmap, RAMP_CYAN, RAMP_GREEN } from "./heatmap";
import { columnAt, columnLayout, VISIT_GROUPS } from "./layout";
import type { Scope, Source } from "./DashboardPage";

const GAP = 8;
const CLASSES = ["all", "answer", "reasoning", "tool_call"] as const;
type Mode = "live" | "history";

/** Analytics counts are visit-major (v × 128 + e); the texture is expert-major (e × 48 + v). */
export function historyBytes(counts: number[]): Uint8Array {
  const out = new Uint8Array(VISITS * EXPERTS);
  let max = 0;
  for (const c of counts) max = Math.max(max, c);
  for (let v = 0; v < VISITS; v++) for (let e = 0; e < EXPERTS; e++) {
    const c = counts[v * EXPERTS + e] ?? 0;
    out[e * VISITS + v] = max ? Math.round(Math.sqrt(c / max) * 255) : 0;
  }
  return out;
}

export function RoutingGridPanel({ source, frames, scope, onFps }: { source: Source; frames: Frames | null; scope: Scope; onFps?: (n: number) => void }) {
  const [mode, setMode] = useState<Mode>("live");
  const [cls, setCls] = useState<(typeof CLASSES)[number]>("all");
  const [playing, setPlaying] = useState(false);
  const [hover, setHover] = useState<{ v: number; e: number; x: number; y: number } | null>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const model = useRef(new GridModel());
  const lastTick = useRef(performance.now());

  const history = useQuery({
    queryKey: ["analytics", "experts", scope],
    queryFn: ({ signal }) => api("get", "/api/analytics/experts", { query: scope, signal }),
    enabled: mode === "history",
    staleTime: 30_000,
  });
  const histCounts = (history.data?.classes as Record<string, number[]> | undefined)?.[cls];
  const histBytes = useMemo(() => (histCounts ? historyBytes(histCounts) : null), [histCounts]);

  const animate = mode === "live" && (source.kind === "live" || playing);
  const { handle, lost } = useGl(canvas, {
    init: (regl) => ({ hm: createHeatmap(regl, VISITS, EXPERTS), regl }),
    draw: (s, regl, w, h, dpr) => {
      const now = performance.now();
      if (mode === "live") {
        model.current.decay((now - lastTick.current) / 1000);
        s.hm.upload(model.current.pack("live"));
      } else if (histBytes) s.hm.upload(histBytes);
      lastTick.current = now;
      regl.clear({ color: [0, 0, 0, 1] });
      s.hm.draw({ w, h, x: 0, y: 0, width: w, height: h, groups: VISIT_GROUPS, gap: GAP * dpr, ramp: mode === "live" ? RAMP_CYAN : RAMP_GREEN, lines: true });
    },
  }, animate);

  // Live tokens go straight into the model; no React state per frame.
  const onFrame = useCallback((f: Schemas["LiveFrame"]) => {
    if (source.kind !== "live") return;
    const ex = new Int16Array(VISITS * 8).fill(-1);
    const g = new Float32Array(VISITS * 8);
    f.experts.forEach((row, v) => row.forEach((e, k) => (ex[v * 8 + k] = e)));
    (f.gates ?? []).forEach((row, v) => row.forEach((x, k) => (g[v * 8 + k] = x)));
    model.current.push({ experts: ex, gates: g });
  }, [source.kind]);
  useLive(source.kind === "live" ? onFrame : undefined);

  // Playback of a stored run at about 30 tokens a second.
  useEffect(() => {
    model.current.reset();
    setPlaying(false);
  }, [source]);
  useEffect(() => {
    if (!playing || !frames) return;
    let i = 0;
    const t = setInterval(() => {
      if (i >= frames.count) { setPlaying(false); return; }
      model.current.push({ experts: frames.experts.subarray(i * 384, i * 384 + 384), gates: frames.gates.subarray(i * 384, i * 384 + 384) });
      i++;
    }, 33);
    return () => clearInterval(t);
  }, [playing, frames]);

  useEffect(() => { handle.current.invalidate(); }, [histBytes, mode, handle]);
  useEffect(() => {
    if (!onFps) return;
    const t = setInterval(() => onFps(handle.current.fps()), 1000);
    return () => clearInterval(t);
  }, [onFps, handle]);

  const onMove = (ev: React.MouseEvent) => {
    const r = canvas.current!.getBoundingClientRect();
    const x = ev.clientX - r.left, y = ev.clientY - r.top;
    const v = columnAt(columnLayout(r.width, VISIT_GROUPS, GAP), x);
    const e = Math.floor((y / r.height) * EXPERTS);
    setHover(v === null || e < 0 || e >= EXPERTS ? null : { v, e, x, y });
  };
  const hv = hover ? visitLayer(hover.v) : null;
  const value = hover ? (mode === "live" ? model.current.live[hover.e * VISITS + hover.v]! : histCounts?.[hover.v * EXPERTS + hover.e] ?? 0) : 0;
  const tokens = (history.data?.tokens as Record<string, number> | undefined)?.[cls];

  return (
    <section className="card dash-panel routing-panel" aria-label="Routing grid">
      <header className="dash-head">
        <h2 className="section-title">Routing grid</h2>
        <div className="seg" role="group" aria-label="Routing grid mode">
          <button aria-pressed={mode === "live"} onClick={() => setMode("live")}>{source.kind === "live" ? "Live" : "Playback"}</button>
          <button aria-pressed={mode === "history"} onClick={() => setMode("history")}>History</button>
        </div>
        {mode === "history" ? (
          <select className="input" aria-label="Token class" value={cls} onChange={(e) => setCls(e.target.value as typeof cls)}>
            {CLASSES.map((c) => <option key={c} value={c}>{c.replace("_", " ")}</option>)}
          </select>
        ) : null}
        {mode === "live" && source.kind === "run" ? (
          <button className="btn" disabled={!frames} onClick={() => { model.current.reset(); setPlaying(!playing); }}>{playing ? "Stop" : "Play run"}</button>
        ) : null}
        <span className="spacer" />
        <span className="small muted mono">
          {mode === "history" ? (history.data ? `${history.data.runs} runs · ${tokens ?? "?"} tokens` : history.isError ? "" : "loading…") : `${model.current.tokens} tokens shown`}
        </span>
      </header>
      {history.isError && mode === "history" ? <p className="danger small">{history.error.message}</p> : null}
      <div className="grid-axes">
        <div className="grid-groups small muted" aria-hidden>
          <span style={{ flex: 6 }}>0–5</span><span style={{ flex: 12 }}>loop · pass 1</span><span style={{ flex: 12 }}>pass 2</span><span style={{ flex: 12 }}>pass 3</span><span style={{ flex: 6 }}>18–23</span>
        </div>
        <div className="grid-canvas-wrap">
          <span className="axis-y small muted" aria-hidden>experts 0 → 127</span>
          <canvas ref={canvas} className="routing-canvas" role="img"
            aria-label={`Routing grid, ${mode === "live" ? "live" : "history"}: 48 layer visits by 128 experts`}
            onMouseMove={onMove} onMouseLeave={() => setHover(null)} />
          {hover && hv ? (
            <div className="dash-tip mono small" style={{ left: Math.min(hover.x + 12, (canvas.current?.clientWidth ?? 400) - 190), top: hover.y + 12 }}>
              visit {hover.v} · layer {hv.layer}{hv.pass ? ` · pass ${hv.pass}` : ""}<br />
              expert {hover.e} · {mode === "live" ? `${Math.round(value * 100)} %` : `${value} times`}
            </div>
          ) : null}
        </div>
      </div>
      {lost ? <p className="danger small">{lost}</p> : null}
    </section>
  );
}
