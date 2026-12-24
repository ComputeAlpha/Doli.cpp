import { useMemo } from "react";
import type { Schemas } from "../api/client";
import { fmtInt } from "../format";
import { deviceSegments, type Plan } from "../system/plan";
import type { Frames } from "../telemetry/frames";

/** KV rows per token, and tokens that touched host memory. */
export function kvSeries(f: Frames | null, points = 300) {
  if (!f || !f.count) return { rows: [] as number[], spills: [] as number[], max: 0, spillCount: 0 };
  const step = Math.max(1, Math.ceil(f.count / points));
  const rows: number[] = [];
  const spills: number[] = [];
  let spillCount = 0;
  for (let i = 0; i < f.count; i++) {
    if (f.t2Layers[i]! > 0 || f.kvHostBlocks[i]! > 0) { spillCount++; if (!spills.length || spills.at(-1)! !== Math.floor(i / step)) spills.push(Math.floor(i / step)); }
    if (i % step === 0) rows.push(f.kvRows[i]!);
  }
  return { rows, spills, max: Math.max(...rows), spillCount };
}

export function MemoryPanel({ plan, devices, maxCtx, frames, live }: { plan: Plan | null; devices: Schemas["Device"][]; maxCtx: number | null; frames: Frames | null; live: boolean }) {
  const kv = useMemo(() => kvSeries(frames), [frames]);
  const kvMib = plan ? plan.core.kv_mib + (plan.core.index === plan.edge.index ? 0 : plan.edge.kv_mib) + plan.t2.kv_mib : 0;
  const perRow = maxCtx && kvMib ? kvMib / maxCtx : 0;
  const cards = plan ? (plan.core.index === plan.edge.index ? [["core + edge", plan.core]] as const : [["core", plan.core], ["edge", plan.edge]] as const) : [];
  const W = 560, H = 90;
  const cap = maxCtx ?? Math.max(1, kv.max);
  const x = (i: number) => (i / Math.max(1, kv.rows.length - 1)) * W;
  const y = (r: number) => H - (r / cap) * (H - 4);
  return (
    <section className="card dash-panel" aria-label="Memory">
      <header className="dash-head"><h2 className="section-title">Memory</h2></header>
      {cards.map(([role, d]) => {
        const dev = devices.find((x) => x.index === d.index);
        const total = dev?.memory_total_mib ?? d.free_mib + d.reserved_mib;
        const segs = deviceSegments(d, dev?.memory_total_mib);
        const used = dev ? (dev.memory_used_mib / total) * 100 : null;
        return (
          <div key={role} className="mem-card">
            <div className="small"><strong>{role}</strong> <span className="muted">{d.name}</span> <span className="mono muted">{dev ? `· ${fmtInt(Math.round(dev.memory_used_mib))} / ${fmtInt(Math.round(total))} MiB in use now` : ""}</span></div>
            <div className="plan-bar mem-bar" title="planned layout; the white line is memory in use now">
              {segs.map((s) => <div key={s.key} className={`seg-${s.key}`} style={{ flexGrow: s.mib }} title={`${s.label}: ${fmtInt(s.mib)} MiB`} />)}
              {used !== null ? <span className="mem-now" style={{ left: `${Math.min(100, used)}%` }} /> : null}
            </div>
          </div>
        );
      })}
      {plan ? (
        <p className="small muted mono">
          Tier 2 (host): {plan.t2.kv_mib + plan.t2.experts_mib ? `${fmtInt(plan.t2.kv_mib)} MiB KV, ${fmtInt(plan.t2.experts_mib)} MiB experts, ${plan.t2.pcie_mib_per_token.toFixed(1)} MiB/token over PCIe` : "unused"} · Tier 3: {plan.t3}
        </p>
      ) : <p className="muted small">No placement plan reported (the engine is not connected, or lays its model out by pipeline stages).</p>}
      <h3 className="small dash-sub">KV cache over the {live ? "live window" : "run"}</h3>
      {kv.rows.length ? (
        <figure className="scatter">
          <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="KV cache rows per token">
            <line x1={0} x2={W} y1={y(cap)} y2={y(cap)} stroke="#ff4d5e" strokeDasharray="3 3" strokeOpacity={0.6} />
            <polyline fill="rgba(0,255,156,0.08)" stroke="#00ff9c" strokeWidth={1.25}
              points={`0,${H} ${kv.rows.map((r, i) => `${x(i)},${y(r)}`).join(" ")} ${W},${H}`} />
            {kv.spills.map((i) => <rect key={i} x={x(i) - 1} y={H - 6} width={2} height={6} fill="#ff8a00"><title>host spill</title></rect>)}
          </svg>
          <figcaption className="small muted mono">
            {fmtInt(kv.rows.at(-1))} of {maxCtx ? fmtInt(maxCtx) : "?"} rows ({maxCtx ? Math.round(((kv.rows.at(-1) ?? 0) / maxCtx) * 100) : "?"} %)
            {perRow ? ` · ≈ ${fmtInt(Math.round((kv.rows.at(-1) ?? 0) * perRow))} of ${fmtInt(kvMib)} MiB` : ""}
            {" · "}{kv.spillCount ? <span className="warn">{kv.spillCount} tokens touched host memory</span> : "no spill"}
          </figcaption>
        </figure>
      ) : <p className="muted small">No tokens in this source yet.</p>}
    </section>
  );
}
