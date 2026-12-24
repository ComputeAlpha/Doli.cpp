import { useQuery } from "@tanstack/react-query";
import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api/client";
import type { Scope } from "./DashboardPage";
import { graphLayout } from "./forceLayout";
import { useGl } from "./gl";
import type { Shape } from "../api/model";

export function ExpertGraphPanel({ scope, shape }: { scope: Scope; shape: Shape }) {
  const EXPERTS = shape.experts;
  const [layer, setLayer] = useState(8);
  const [pass, setPass] = useState(2);
  const [hover, setHover] = useState<number | null>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const loops = shape.loop && layer >= 6 && layer <= 17;
  const q = useQuery({
    queryKey: ["analytics", "coactivation", scope, layer, loops ? pass : 0],
    queryFn: ({ signal }) => api("get", "/api/analytics/coactivation", { query: { ...scope, layer, pass: loops ? pass : 0, top: 200 }, signal }),
    staleTime: 30_000,
  });
  const data = q.data;
  const edges = useMemo(() => (data?.pairs ?? []).map((p) => [p[0]!, p[1]!, p[2]!] as [number, number, number]), [data]);
  const counts = useMemo(() => data?.experts ?? [], [data]);
  const pos = useMemo(() => graphLayout(EXPERTS, edges, counts), [EXPERTS, edges, counts]);
  const maxCount = Math.max(1, ...counts);
  const maxW = Math.max(1, ...edges.map((e) => e[2]));
  const neighbours = useMemo(() => {
    const m = new Map<number, { e: number; w: number }[]>();
    for (const [a, b, w] of edges) {
      m.set(a, [...(m.get(a) ?? []), { e: b, w }]);
      m.set(b, [...(m.get(b) ?? []), { e: a, w }]);
    }
    return m;
  }, [edges]);

  const { handle, lost } = useGl(canvas, {
    init: (regl) => {
      const lineBuf = regl.buffer({ usage: "dynamic", type: "float", length: 4 });
      const nodeBuf = regl.buffer({ usage: "dynamic", type: "float", length: 4 });
      const lines = regl({
        vert: "precision mediump float; attribute vec2 p; attribute vec4 c; varying vec4 vc; void main(){ vc = c; gl_Position = vec4(p, 0.0, 1.0); }",
        frag: "precision mediump float; varying vec4 vc; void main(){ gl_FragColor = vec4(vc.rgb * vc.a, vc.a); }",
        attributes: { p: { buffer: lineBuf, stride: 24, offset: 0 }, c: { buffer: lineBuf, stride: 24, offset: 8 } },
        primitive: "lines", count: regl.prop<{ count: number }, "count">("count"),
        blend: { enable: true, func: { src: "one", dst: "one minus src alpha" } }, depth: { enable: false },
      });
      const nodes = regl({
        vert: "precision mediump float; attribute vec2 p; attribute vec4 c; attribute float s; varying vec4 vc; void main(){ vc = c; gl_PointSize = s; gl_Position = vec4(p, 0.0, 1.0); }",
        frag: "precision mediump float; varying vec4 vc; void main(){ vec2 d = gl_PointCoord - 0.5; float r = length(d); if (r > 0.5) discard; float a = vc.a * smoothstep(0.5, 0.42, r); gl_FragColor = vec4(vc.rgb * a, a); }",
        attributes: { p: { buffer: nodeBuf, stride: 28, offset: 0 }, c: { buffer: nodeBuf, stride: 28, offset: 8 }, s: { buffer: nodeBuf, stride: 28, offset: 24 } },
        primitive: "points", count: regl.prop<{ count: number }, "count">("count"),
        blend: { enable: true, func: { src: "one", dst: "one minus src alpha" } }, depth: { enable: false },
      });
      return { regl, lineBuf, nodeBuf, lines, nodes };
    },
    draw: (s, regl, w, h, dpr) => {
      regl.clear({ color: [0, 0, 0, 1] });
      const X = (i: number) => (pos[i * 2]! * 2 - 1) * 0.95;
      const Y = (i: number) => (1 - pos[i * 2 + 1]! * 2) * 0.92;
      const L = new Float32Array(edges.length * 12);
      edges.forEach(([a, b, wt], k) => {
        const on = hover === null || hover === a || hover === b;
        const al = (0.08 + 0.6 * (wt / maxW)) * (on ? 1 : 0.15) * (hover !== null && on ? 1.6 : 1);
        const c = hover !== null && on ? [0, 0.898, 1, Math.min(1, al)] : [0.6, 0.6, 0.6, al];
        L.set([X(a), Y(a), ...c, X(b), Y(b), ...c], k * 12);
      });
      s.lineBuf({ data: L });
      s.lines({ count: edges.length * 2 });
      const N = new Float32Array(EXPERTS * 7);
      const near = hover !== null ? new Set([hover, ...(neighbours.get(hover) ?? []).map((x) => x.e)]) : null;
      for (let i = 0; i < EXPERTS; i++) {
        const c = counts[i] ?? 0;
        const size = (3 + 13 * Math.sqrt(c / maxCount)) * dpr;
        const dim = near && !near.has(i) ? 0.25 : 1;
        const col = i === hover ? [1, 1, 1, 1] : c ? [0, 1, 0.612, 0.9 * dim] : [0.35, 0.35, 0.35, 0.6 * dim];
        N.set([X(i), Y(i), ...col, size], i * 7);
      }
      s.nodeBuf({ data: N });
      s.nodes({ count: EXPERTS });
      void w; void h;
    },
  }, false);
  useEffect(() => handle.current.invalidate());

  const onMove = (e: React.MouseEvent) => {
    const r = canvas.current!.getBoundingClientRect();
    const mx = (e.clientX - r.left) / r.width, my = (e.clientY - r.top) / r.height;
    let best = -1, bd = Infinity;
    for (let i = 0; i < EXPERTS; i++) {
      const x = ((pos[i * 2]! * 2 - 1) * 0.95 + 1) / 2, y = (1 - (1 - pos[i * 2 + 1]! * 2) * 0.92) / 2;
      const dd = Math.hypot((x - mx) * r.width, (y - my) * r.height);
      if (dd < bd) { bd = dd; best = i; }
    }
    setHover(bd < 14 ? best : null);
  };
  const top = hover !== null ? [...(neighbours.get(hover) ?? [])].sort((a, b) => b.w - a.w).slice(0, 6) : [];
  return (
    <section className="card dash-panel" aria-label="Expert graph">
      <header className="dash-head">
        <h2 className="section-title">Expert graph</h2>
        <label className="small muted">Layer{" "}
          <select className="input" aria-label="Layer" value={layer} onChange={(e) => setLayer(Number(e.target.value))}>
            {Array.from({ length: shape.layers }, (_, l) => <option key={l} value={l}>{l}</option>)}
          </select>
        </label>
        {loops ? (
          <div className="seg" role="group" aria-label="Pass">
            {[1, 2, 3].map((p) => <button key={p} aria-pressed={pass === p} onClick={() => setPass(p)}>pass {p}</button>)}
          </div>
        ) : null}
        <span className="spacer" />
        <span className="small muted mono">{data ? `visit ${data.visit} · ${data.frames} tokens · ${edges.length} pairs` : q.isError ? "" : "loading…"}</span>
      </header>
      {q.isError ? <p className="danger small">{q.error.message}</p> : null}
      <div className="grid-canvas-wrap">
        <canvas ref={canvas} className="graph-canvas" role="img" aria-label={`Experts of layer ${layer}${loops ? ` pass ${pass}` : ""}, linked by how often they are chosen together`}
          onMouseMove={onMove} onMouseLeave={() => setHover(null)} />
        {hover !== null ? (
          <div className="dash-tip mono small" style={{ left: 8, top: 8 }}>
            expert {hover} · chosen {counts[hover] ?? 0} times
            {top.length ? <><br />most often with {top.map((x) => `${x.e} (${x.w})`).join(", ")}</> : null}
          </div>
        ) : null}
      </div>
      <p className="small muted dash-note">Node size: how often the expert is chosen. Lines: the pairs chosen together most often for this layer visit (up to 200). Experts without such a pair sit on the outer ring, busiest first.</p>
      {lost ? <p className="danger small">{lost}</p> : null}
    </section>
  );
}
