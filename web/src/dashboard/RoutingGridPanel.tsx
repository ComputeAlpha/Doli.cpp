import { useQuery } from "@tanstack/react-query";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, type Schemas } from "../api/client";
import { useLive } from "../stores/live";
import type { Shape } from "../api/model";
import { visitLayer, type Frames } from "../telemetry/frames";
import { useGl } from "./gl";
import { GridModel } from "./gridModel";
import { createHeatmap, RAMP_CYAN, RAMP_GREEN } from "./heatmap";
import { columnAt, columnLayout, visitGroups } from "./layout";
import type { Scope, Source } from "./DashboardPage";

const GAP = 8;
const CLASSES = ["all", "answer", "reasoning", "tool_call"] as const;
type Mode = "live" | "history";

/** Analytics counts are visit-major (v × experts + e); the texture is expert-major (e × visits + v). */
export function historyBytes(counts: number[], VISITS = 48, EXPERTS = 128): Uint8Array {
  const out = new Uint8Array(VISITS * EXPERTS);
  let max = 0;
  for (const c of counts) max = Math.max(max, c);
  for (let v = 0; v < VISITS; v++) for (let e = 0; e < EXPERTS; e++) {
    const c = counts[v * EXPERTS + e] ?? 0;
    out[e * VISITS + v] = max ? Math.round(Math.sqrt(c / max) * 255) : 0;
  }
  return out;
}

/** The panel for one shape; remounted (new texture) when the shape changes. */
export function RoutingGridPanel(p: { source: Source; frames: Frames | null; scope: Scope; shape: Shape; onFps?: (n: number) => void }) {
  return <RoutingGrid key={`${p.shape.visits}x${p.shape.experts}`} {...p} />;
}

function RoutingGrid({ source, frames, scope, shape, onFps }: { source: Source; frames: Frames | null; scope: Scope; shape: Shape; onFps?: ((n: number) => void) | undefined }) {
  const { visits: VISITS, experts: EXPERTS, topk: TOPK } = shape;
  const groups = useMemo(() => visitGroups(VISITS, shape.loop), [VISITS, shape.loop]);
  const [mode, setMode] = useState<Mode>("live");
  const [cls, setCls] = useState<(typeof CLASSES)[number]>("all");
  const [playing, setPlaying] = useState(false);
  const [hover, setHover] = useState<{ v: number; e: number; x: number; y: number } | null>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const model = useRef(new GridModel(VISITS, EXPERTS, TOPK));
  const lastTick = useRef(performance.now());

  const history = useQuery({
    queryKey: ["analytics", "experts", scope],
    queryFn: ({ signal }) => api("get", "/api/analytics/experts", { query: scope, signal }),
    enabled: mode === "history",
    staleTime: 30_000,
  });
  // The response says its shape (another model's runs would not fit the grid).
  const histShapeOk = !history.data || ((history.data.visits ?? VISITS) === VISITS && (history.data.experts ?? EXPERTS) === EXPERTS);
  const histCounts = histShapeOk ? (history.data?.classes as Record<string, number[]> | undefined)?.[cls] : undefined;
  const histBytes = useMemo(() => (histCounts ? historyBytes(histCounts, VISITS, EXPERTS) : null), [histCounts, VISITS, EXPERTS]);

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
      s.hm.draw({ w, h, x: 0, y: 0, width: w, height: h, groups, gap: GAP * dpr, ramp: mode === "live" ? RAMP_CYAN : RAMP_GREEN, lines: true });
    },
  }, animate);

  // Live tokens go straight into the model; no React state per frame.
  const onFrame = useCallback((f: Schemas["LiveFrame"]) => {
    if (source.kind !== "live") return;
    if (f.experts.length !== VISITS) return; // another model's frame
    const ex = new Int16Array(VISITS * TOPK).fill(-1);
    const g = new Float32Array(VISITS * TOPK);
    f.experts.forEach((row, v) => row.slice(0, TOPK).forEach((e, k) => (ex[v * TOPK + k] = e)));
    (f.gates ?? []).slice(0, VISITS).forEach((row, v) => row.slice(0, TOPK).forEach((x, k) => (g[v * TOPK + k] = x)));
    model.current.push({ experts: ex, gates: g });
  }, [source.kind, VISITS, TOPK]);
  useLive(source.kind === "live" ? onFrame : undefined);

  // Playback of a stored run at about 30 tokens a second.
  useEffect(() => {
    model.current.reset();
    setPlaying(false);
  }, [source]);
  useEffect(() => {
    if (!playing || !frames || frames.visits !== VISITS) return;
    const per = VISITS * TOPK;
    let i = 0;
    const t = setInterval(() => {
      if (i >= frames.count) { setPlaying(false); return; }
      model.current.push({ experts: frames.experts.subarray(i * per, i * per + per), gates: frames.gates.subarray(i * per, i * per + per) });
      i++;
    }, 33);
    return () => clearInterval(t);
  }, [playing, frames, VISITS, TOPK]);

  useEffect(() => { handle.current.invalidate(); }, [histBytes, mode, handle]);
  useEffect(() => {
    if (!onFps) return;
    const t = setInterval(() => onFps(handle.current.fps()), 1000);
    return () => clearInterval(t);
  }, [onFps, handle]);

  const onMove = (ev: React.MouseEvent) => {
    const r = canvas.current!.getBoundingClientRect();
    const x = ev.clientX - r.left, y = ev.clientY - r.top;
    const v = columnAt(columnLayout(r.width, groups, GAP), x);
    const e = Math.floor((y / r.height) * EXPERTS);
    setHover(v === null || e < 0 || e >= EXPERTS ? null : { v, e, x, y });
  };
  const hv = hover ? visitLayer(hover.v, shape.version) : null;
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
      {!histShapeOk && mode === "history" ? <p className="warn small">The history is {history.data?.visits} × {history.data?.experts}, another model's shape than this grid ({VISITS} × {EXPERTS}).</p> : null}
      <div className="grid-axes">
        <div className="grid-groups small muted" aria-hidden>
          {shape.loop && VISITS === 48 ? (
            <><span style={{ flex: 6 }}>0–5</span><span style={{ flex: 12 }}>loop · pass 1</span><span style={{ flex: 12 }}>pass 2</span><span style={{ flex: 12 }}>pass 3</span><span style={{ flex: 6 }}>18–23</span></>
          ) : groups.length > 1 ? (
            groups.map((g, k) => <span key={k} style={{ flex: g }}>{k === 0 ? `layers 0–${g - 1}` : `${k * g}–${k * g + g - 1}`}</span>)
          ) : <span style={{ flex: 1 }}>layers 0–{VISITS - 1}</span>}
        </div>
        <div className="grid-canvas-wrap">
          <span className="axis-y small muted" aria-hidden>experts 0 → {EXPERTS - 1}</span>
          <canvas ref={canvas} className="routing-canvas" role="img"
            aria-label={`Routing grid, ${mode === "live" ? "live" : "history"}: ${VISITS} layer visits by ${EXPERTS} experts`}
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
