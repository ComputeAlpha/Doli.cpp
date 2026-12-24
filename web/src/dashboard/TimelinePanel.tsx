import { useEffect, useMemo, useRef, useState } from "react";
import { binTimeline, scaleTop, tokenMs, type Bin } from "../runs/timeline";
import type { Frames } from "../telemetry/frames";
import { useGl } from "./gl";
import { hex, RectBatch, rectCommand } from "./rects";
import type { PlanInfo } from "./DashboardPage";

const MARK_H = 12;

/** Stack order follows execution: edge prefix, hop, core passes, hop, edge suffix, head, host sampling. */
export function stackOf(b: Bin, plan: PlanInfo, version = 1) {
  if (version === 2) {
    // Qwen4: the two pipeline stages (stage 1 on the first card), the hand-off, head, CPU experts, drafts, sampling.
    const [s1, s2, head, cpu, mtp, , sample] = b.stages as [number, number, number, number, number, number, number];
    return [
      { v: s1, c: hex(plan.coreColor, 1), name: "stage 1" },
      { v: b.hop, c: hex("#ff8a00"), name: "hop" },
      { v: s2, c: hex(plan.edgeColor, 0.85), name: "stage 2" },
      { v: head, c: hex(plan.edgeColor, 0.4), name: "head" },
      { v: cpu, c: hex("#7c4dff"), name: "cpu experts" },
      { v: mtp, c: hex("#00b8d4", 0.6), name: "mtp draft" },
      { v: sample, c: hex("#ffe600"), name: "sampling" },
    ];
  }
  const [prefix, p1, p2, p3, suffix, head, sample] = b.stages as [number, number, number, number, number, number, number];
  const core = plan.coreColor, edge = plan.edgeColor;
  const headColor = plan.head === "core" ? core : edge;
  return [
    { v: prefix, c: hex(edge, 0.55), name: "prefix" },
    { v: b.hop / 2, c: hex("#ff8a00"), name: "hop" },
    { v: p1, c: hex(core, 1), name: "pass 1" },
    { v: p2, c: hex(core, 0.8), name: "pass 2" },
    { v: p3, c: hex(core, 0.6), name: "pass 3" },
    { v: b.hop / 2, c: hex("#ff8a00"), name: "hop" },
    { v: suffix, c: hex(edge, 0.75), name: "suffix" },
    { v: head, c: hex(headColor, 0.4), name: "head" },
    { v: sample, c: hex("#ffe600"), name: "sampling" },
  ];
}

export function TimelinePanel({ frames, plan, live }: { frames: Frames | null; plan: PlanInfo; live: boolean }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [width, setWidth] = useState(800);
  const [hover, setHover] = useState<{ b: Bin; x: number } | null>(null);
  const bins = useMemo(() => (frames ? binTimeline(frames, Math.max(50, Math.floor(width))) : []), [frames, width]);
  const top = useMemo(() => scaleTop(bins), [bins]);
  const { handle, lost } = useGl(canvas, {
    init: (regl) => ({ draw: rectCommand(regl), batch: new RectBatch(), regl }),
    draw: (s, regl, w, h, dpr) => {
      regl.clear({ color: [0, 0, 0, 1] });
      const b = s.batch;
      b.reset();
      const H = h - MARK_H * dpr;
      // Grid every 5 ms.
      for (let ms = 5; ms < top; ms += 5) {
        const y = H - (ms / top) * H;
        b.add(0, y, w, y + dpr, w, h, [1, 1, 1, ms % 10 ? 0.04 : 0.08]);
      }
      const cw = w / Math.max(1, bins.length);
      const bw = Math.max(1, cw - (cw > 3 * dpr ? dpr : 0));
      bins.forEach((bin, k) => {
        const x = k * cw;
        let y = H;
        for (const seg of stackOf(bin, plan, frames?.version)) {
          const hh = (seg.v / top) * H;
          if (hh <= 0) continue;
          b.add(x, Math.max(0, y - hh), x + bw, y, w, h, seg.c);
          y -= hh;
        }
        if (bin.total > top) b.add(x, 0, x + bw, 2 * dpr, w, h, hex("#ff4d5e"));
        const f = frames!;
        let accepted = false;
        for (let i = bin.from; i <= bin.to; i++) if ((f.flags[i]! & 2) && f.mtpAccepted[i]! > 0) accepted = true;
        if (accepted) b.add(x, H + 2 * dpr, x + Math.max(bw, cw), H + 5 * dpr, w, h, hex("#00ff9c"));
        if (bin.spill) b.add(x, H + 7 * dpr, x + bw, H + 10 * dpr, w, h, hex("#ff8a00"));
      });
      if (hover) {
        const k = bins.indexOf(hover.b);
        b.add(k * cw, 0, k * cw + Math.max(dpr, bw), H, w, h, [1, 1, 1, 0.25]);
      }
      s.draw(b);
    },
  }, false);
  useEffect(() => handle.current.invalidate());
  const onMove = (e: React.MouseEvent) => {
    const r = canvas.current!.getBoundingClientRect();
    if (Math.abs(r.width - width) > 2) setWidth(r.width);
    const k = Math.floor(((e.clientX - r.left) / r.width) * bins.length);
    const b = bins[k];
    setHover(b ? { b, x: e.clientX - r.left } : null);
  };
  const t = hover && frames ? tokenMs(frames, hover.b.worst) : null;
  return (
    <section className="card dash-panel" aria-label="Token timeline">
      <header className="dash-head">
        <h2 className="section-title">Token timeline</h2>
        <span className="spacer" />
        <span className="small muted mono">{frames ? `${frames.count} tokens${live ? " (live, sampled)" : ""}` : "—"}{bins.length && frames && bins.length < frames.count ? ` · slowest of ${Math.ceil(frames.count / bins.length)} per column` : ""}</span>
      </header>
      <div className="grid-canvas-wrap">
        <canvas ref={canvas} className="timeline-gl" role="img" aria-label="Stage time per token, stacked in execution order and coloured by device"
          onMouseMove={onMove} onMouseLeave={() => setHover(null)} onMouseEnter={(e) => setWidth(e.currentTarget.getBoundingClientRect().width)} />
        {hover && t ? (
          <div className="dash-tip mono small" style={{ left: Math.min(hover.x + 12, (canvas.current?.clientWidth ?? 400) - 220), top: 8 }}>
            token {hover.b.worst + 1} · pos {frames!.pos[hover.b.worst]}<br />
            {t.total.toFixed(2)} ms · {frames!.version === 2 ? `stage 1 ${t.stages[0]!.toFixed(2)} · stage 2 ${t.stages[1]!.toFixed(2)}` : `core ${(t.stages[1]! + t.stages[2]! + t.stages[3]!).toFixed(2)}`} · hops {t.hop.toFixed(2)}
            {frames!.mtpLen[hover.b.worst] ? <><br />draft {frames!.mtpLen[hover.b.worst]}, accepted {frames!.mtpAccepted[hover.b.worst]}</> : null}
          </div>
        ) : null}
      </div>
      <div className="timeline-legend small muted">
        {frames?.version === 2 ? (
          <>
            <span><i style={{ background: plan.coreColor }} />stage 1</span>
            <span><i style={{ background: plan.edgeColor }} />stage 2, head</span>
            <span><i style={{ background: "#7c4dff" }} />CPU experts</span>
          </>
        ) : (
          <>
            <span><i style={{ background: plan.edgeColor }} />edge: prefix, suffix{plan.head === "edge" ? ", head" : ""}</span>
            <span><i style={{ background: plan.coreColor }} />core: passes 1–3{plan.head === "core" ? ", head" : ""}</span>
          </>
        )}
        <span><i style={{ background: "#ff8a00" }} />hand-offs</span>
        <span><i style={{ background: "#ffe600" }} />sampling</span>
        <span className="sep" />
        <span><i style={{ background: "#00ff9c" }} />drafts accepted</span>
        <span><i style={{ background: "#ff8a00" }} />host spill</span>
        <span className="sep" />
        <span>scale {top.toFixed(0)} ms</span>
      </div>
      {lost ? <p className="danger small">{lost}</p> : null}
    </section>
  );
}
