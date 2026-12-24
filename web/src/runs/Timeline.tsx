import { useEffect, useMemo, useRef, useState } from "react";
import type { Frames } from "../telemetry/frames";
import { binTimeline, HOP_COLOR, scaleTop, stageColors, stageNames } from "./timeline";

const H = 160;
const MARKS = 10;

/**
 * The run's tokens left to right, each a stack of its stage times (GPU
 * stages, host sampling, hand-offs). Long runs are binned to the width; a
 * bin draws its slowest token. Marks below: speculative tokens (green),
 * Tier B rows (white), host-memory spill (orange).
 */
export function Timeline({ frames, selected, onSelect }: { frames: Frames; selected: number | null; onSelect: (i: number) => void }) {
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [width, setWidth] = useState(800);
  const [hover, setHover] = useState<number | null>(null);

  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setWidth(Math.max(200, Math.floor(e!.contentRect.width))));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const bins = useMemo(() => binTimeline(frames, width), [frames, width]);
  const top = useMemo(() => scaleTop(bins), [bins]);
  const colW = width / Math.max(1, bins.length);
  const binOf = (i: number) => bins.findIndex((b) => i >= b.from && i <= b.to);

  useEffect(() => {
    const c = canvas.current;
    if (!c) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = width * dpr;
    c.height = (H + MARKS) * dpr;
    const g = c.getContext("2d");
    if (!g) return;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, width, H + MARKS);
    const w = Math.max(1, colW - (colW > 3 ? 1 : 0));
    bins.forEach((b, k) => {
      const x = k * colW;
      let y = H;
      const colors = stageColors(frames.version);
      const parts = [...b.stages.map((v, s) => [v, colors[s]!] as const), [b.hop, HOP_COLOR] as const];
      for (const [v, color] of parts) {
        const h = (v / top) * H;
        if (h <= 0) continue;
        g.fillStyle = color;
        g.fillRect(x, Math.max(0, y - h), w, Math.min(h, y));
        y -= h;
      }
      if (b.total > top) {
        g.fillStyle = "#ff4d5e";
        g.fillRect(x, 0, w, 2);
      }
      if (b.speculative) { g.fillStyle = "#00ff9c"; g.fillRect(x, H + 2, w, 2); }
      if (b.tierB) { g.fillStyle = "#ededed"; g.fillRect(x, H + 5, w, 2); }
      if (b.spill) { g.fillStyle = "#ff8a00"; g.fillRect(x, H + 8, w, 2); }
    });
    // Grid lines over the bars, so they stay readable where the bars are tall.
    const step = top > 60 ? 20 : top > 25 ? 10 : 5;
    g.font = "10px ui-monospace, monospace";
    for (let ms = step; ms < top; ms += step) {
      const y = Math.round(H - (ms / top) * H) + 0.5;
      g.strokeStyle = "rgba(0,0,0,0.55)";
      g.beginPath();
      g.moveTo(0, y);
      g.lineTo(width, y);
      g.stroke();
      const label = `${ms} ms`;
      g.fillStyle = "rgba(0,0,0,0.7)";
      g.fillRect(1, y - 12, g.measureText(label).width + 4, 11);
      g.fillStyle = "#8a8a8a";
      g.fillText(label, 3, y - 3);
    }
    const mark = (i: number | null, color: string) => {
      if (i === null) return;
      const k = binOf(i);
      if (k < 0) return;
      g.strokeStyle = color;
      g.lineWidth = 1;
      g.strokeRect(k * colW + 0.5, 0.5, Math.max(1, colW) - 1 || 1, H + MARKS - 1);
    };
    mark(hover, "rgba(237,237,237,0.5)");
    mark(selected, "#00e5ff");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [bins, top, width, colW, hover, selected]);

  const at = (e: React.MouseEvent) => {
    const r = (e.target as HTMLElement).getBoundingClientRect();
    const k = Math.min(bins.length - 1, Math.max(0, Math.floor((e.clientX - r.left) / colW)));
    return bins[k]?.worst ?? null;
  };
  const hb = hover !== null ? bins[binOf(hover)] : undefined;

  return (
    <div className="timeline">
      <div ref={wrap} className="timeline-canvas">
        <canvas
          ref={canvas}
          style={{ width, height: H + MARKS }}
          tabIndex={0}
          role="slider"
          aria-label="Token timeline"
          aria-valuemin={0}
          aria-valuemax={frames.count - 1}
          aria-valuenow={selected ?? 0}
          aria-valuetext={selected === null ? "no token selected" : `token ${selected + 1} of ${frames.count}`}
          onMouseMove={(e) => setHover(at(e))}
          onMouseLeave={() => setHover(null)}
          onClick={(e) => { const i = at(e); if (i !== null) onSelect(i); }}
          onKeyDown={(e) => {
            const cur = selected ?? 0;
            const by = e.shiftKey ? 10 : 1;
            if (e.key === "ArrowRight") { e.preventDefault(); onSelect(Math.min(frames.count - 1, cur + by)); }
            if (e.key === "ArrowLeft") { e.preventDefault(); onSelect(Math.max(0, cur - by)); }
            if (e.key === "Home") onSelect(0);
            if (e.key === "End") onSelect(frames.count - 1);
          }}
        />
        {hb && hover !== null ? (
          <div className="timeline-tip mono small" style={{ left: Math.min(width - 180, binOf(hover) * colW + 8) }}>
            {hb.from === hb.to ? `token ${hb.from + 1}` : `tokens ${hb.from + 1}–${hb.to + 1} (slowest ${hb.worst + 1})`}
            <br />
            {hb.total.toFixed(2)} ms
          </div>
        ) : null}
      </div>
      <div className="timeline-legend small muted">
        {stageNames(frames.version).map((n, i) => (n === "reserved" ? null : <span key={n}><i style={{ background: stageColors(frames.version)[i] }} />{n}</span>))}
        <span><i style={{ background: HOP_COLOR }} />hand-off</span>
        <span className="sep" />
        <span><i style={{ background: "#00ff9c" }} />speculative</span>
        <span><i style={{ background: "#ededed" }} />Tier B</span>
        <span><i style={{ background: "#ff8a00" }} />host spill</span>
        <span className="sep" />
        <span>{bins.length < frames.count ? `${frames.count} tokens, ${Math.ceil(frames.count / bins.length)} per column (slowest shown)` : `${frames.count} tokens`} · ←/→ to step</span>
      </div>
    </div>
  );
}
