// Qwen4 views (qwen4_spec 12, frame version 2): where each token's routed
// experts were (VRAM or host: tier hits), and what the QSA layers selected
// (distance bins, attention entropy, rows read from host RAM in `1m`).
// Sources: the dashboard's frames (live window or a stored run) and the
// means over runs from /api/analytics/loop (frame_version 2).

import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import { fmtInt } from "../format";
import { MiniBars } from "../runs/MiniBars";
import { QSA_BINS, QSA_HEADS, QSA_LAYERS, qsaLayer, TOPK, type Frames } from "../telemetry/frames";
import type { Scope } from "./DashboardPage";

/** The version 2 parts of /api/analytics/loop (the contract types them as open objects). */
export interface TiersV2 {
  cold_per_visit?: number[];
  vram_share?: number;
  cold_per_token?: number;
  classes?: Record<string, { frames?: number; cold_per_visit?: number[] }>;
}
export interface QsaV2 {
  layers?: number;
  heads?: number;
  bins?: string[];
  select?: number[];
  attn_entropy?: number[];
  host_rows?: number[];
  kv_rows_vram?: number;
  kv_rows_host?: number;
}

export interface TierStats {
  tokens: number;
  /** Mean cold experts per visit. */
  coldPerVisit: number[];
  coldPerToken: number;
  /** Share of routed experts found in VRAM. */
  vramShare: number;
}

/** Tier hits over every token of a version 2 source. */
export function tierStats(f: Frames | null): TierStats | null {
  if (!f || f.version !== 2 || !f.count) return null;
  const V = f.visits;
  const per = new Array<number>(V).fill(0);
  let total = 0;
  for (let i = 0; i < f.count; i++)
    for (let v = 0; v < V; v++) {
      const c = f.cold[i * V + v]!;
      per[v]! += c;
      total += c;
    }
  return {
    tokens: f.count,
    coldPerVisit: per.map((x) => x / f.count),
    coldPerToken: total / f.count,
    vramShare: 1 - total / (f.count * V * TOPK),
  };
}

export interface QsaStats {
  /** Tier B tokens the selection and entropy are averaged over. */
  tierB: number;
  /** QSA layers × bins, row-major. */
  select: number[];
  /** QSA layers × heads, row-major. */
  attnEntropy: number[];
  /** Mean rows read from host RAM per QSA layer, over every token. */
  hostRows: number[];
  kvRowsVram: number;
  kvRowsHost: number;
}

export function qsaStats(f: Frames | null): QsaStats | null {
  if (!f || f.version !== 2 || !f.count) return null;
  const B = QSA_BINS.length;
  const select = new Array<number>(QSA_LAYERS * B).fill(0);
  const ent = new Array<number>(QSA_LAYERS * QSA_HEADS).fill(0);
  const host = new Array<number>(QSA_LAYERS).fill(0);
  let tierB = 0, kvV = 0, kvH = 0;
  for (let i = 0; i < f.count; i++) {
    for (let q = 0; q < QSA_LAYERS; q++) host[q]! += f.qsaHostRows[i * QSA_LAYERS + q]!;
    if (!(f.flags[i]! & 1)) continue;
    tierB++;
    for (let k = 0; k < QSA_LAYERS * B; k++) select[k]! += f.qsaSelect[i * QSA_LAYERS * B + k]!;
    for (let k = 0; k < QSA_LAYERS * QSA_HEADS; k++) ent[k]! += f.attnEntropy[i * QSA_LAYERS * QSA_HEADS + k]!;
    kvV = f.kvRowsVram[i]!;
    kvH = f.kvRowsHost[i]!;
  }
  const d = Math.max(1, tierB);
  return {
    tierB,
    select: select.map((x) => x / d),
    attnEntropy: ent.map((x) => x / d),
    hostRows: host.map((x) => x / f.count),
    kvRowsVram: kvV,
    kvRowsHost: kvH,
  };
}

export function useLoopAnalytics(scope: Scope) {
  return useQuery({
    queryKey: ["analytics", "loop", scope],
    queryFn: ({ signal }) => api("get", "/api/analytics/loop", { query: scope, signal }),
    staleTime: 30_000,
  });
}

/** "within 4K", "4K–32K", "32K–256K", "beyond 256K". */
export function binLabel(bins: readonly string[], k: number): string {
  const up = (x: string | undefined) => (x ?? "").toUpperCase();
  if (k === 0) return `within ${up(bins[0])}`;
  if (k === bins.length - 1) return `beyond ${up(bins[k - 1])}`;
  return `${up(bins[k - 1])}–${up(bins[k])}`;
}

const BIN_COLORS = ["#00ff9c", "#00e5ff", "#3d5afe", "#d500f9"];

export function TiersPanel({ frames, scope, live }: { frames: Frames | null; scope: Scope; live: boolean }) {
  const t = tierStats(frames);
  const means = useLoopAnalytics(scope);
  const m = means.data?.frame_version === 2 ? (means.data.tiers as TiersV2 | undefined) : undefined;
  const classes = Object.entries(m?.classes ?? {}).filter(([, c]) => c.cold_per_visit?.length);
  return (
    <section className="card dash-panel" aria-label="Tier hits">
      <header className="dash-head">
        <h2 className="section-title">Tier hits</h2>
        <span className="spacer" />
        <span className="small muted mono">{t ? `${fmtInt(t.tokens)} tokens${live ? " (live, sampled)" : ""}` : "—"}</span>
      </header>
      <p className="small muted dash-note">Routed experts not resident in VRAM (read from host memory or run on the CPU), per layer and token.</p>
      <div className="stat-tiles">
        <div className="tile"><div className="tile-value mono">{t ? `${(t.vramShare * 100).toFixed(1)} %` : "—"}</div><div className="tile-label small muted">experts found in VRAM</div></div>
        <div className="tile"><div className="tile-value mono">{t ? t.coldPerToken.toFixed(2) : "—"}</div><div className="tile-label small muted">cold experts per token</div></div>
        {typeof m?.vram_share === "number" ? (
          <div className="tile"><div className="tile-value mono">{(m.vram_share * 100).toFixed(1)} %</div><div className="tile-label small muted">in VRAM over {means.data?.runs} runs</div></div>
        ) : null}
      </div>
      {t || m?.cold_per_visit?.length ? (
        <MiniBars label="Cold experts per layer" labels={(k) => `L${k}`} height={56}
          series={[
            ...(t ? [{ name: live ? "live window" : "this run", values: t.coldPerVisit, color: "#ff8a00" }] : []),
            ...(m?.cold_per_visit?.length ? [{ name: `mean over ${means.data?.runs ?? 0} runs`, values: m.cold_per_visit, color: "#7c4dff" }] : []),
          ]} />
      ) : <p className="muted small">No Qwen4 tokens in this source yet.</p>}
      {classes.length ? (
        <table className="data-table compact">
          <thead><tr><th>Token class</th><th className="num">Tokens</th><th className="num">Cold per token</th></tr></thead>
          <tbody>
            {classes.map(([k, c]) => (
              <tr key={k}><td>{k.replace("_", " ")}</td><td className="num mono small">{fmtInt(c.frames)}</td><td className="num mono small">{(c.cold_per_visit ?? []).reduce((a, b) => a + b, 0).toFixed(2)}</td></tr>
            ))}
          </tbody>
        </table>
      ) : null}
    </section>
  );
}

/** Entropy cells, coloured black → violet → white by share of the largest. */
export function EntropyGrid({ values, heads, label }: { values: number[]; heads: number; label: string }) {
  const max = Math.max(1e-9, ...values);
  const rows = Math.floor(values.length / heads);
  return (
    <div className="qsa-entropy" role="img" aria-label={label} style={{ gridTemplateColumns: `40px repeat(${heads}, 1fr)` }}>
      {Array.from({ length: rows }, (_, q) => [
        <span key={`l${q}`} className="small muted mono">L{qsaLayer(q)}</span>,
        ...Array.from({ length: heads }, (_, h) => {
          const v = values[q * heads + h]!;
          const a = Math.max(0, v / max);
          const bg = a < 0.7
            ? `color-mix(in srgb, #d500f9 ${Math.round((a / 0.7) * 100)}%, #090909)`
            : `color-mix(in srgb, #ffffff ${Math.round(((a - 0.7) / 0.3) * 100)}%, #d500f9)`;
          return <i key={`${q}-${h}`} title={`layer ${qsaLayer(q)} · head ${h}: ${v.toFixed(2)} nats`} style={{ background: bg }} />;
        }),
      ])}
    </div>
  );
}

/** Selection share by distance bin, one stacked bar per QSA layer. */
export function SelectBars({ select, bins }: { select: number[]; bins: readonly string[] }) {
  const B = bins.length;
  const rows = Math.floor(select.length / B);
  return (
    <div className="qsa-select" role="img" aria-label="Selection share by distance per QSA layer">
      {Array.from({ length: rows }, (_, q) => {
        const row = select.slice(q * B, q * B + B);
        const sum = Math.max(1e-9, row.reduce((a, b) => a + b, 0));
        return (
          <div key={q} className="qsa-row">
            <span className="small muted mono">L{qsaLayer(q)}</span>
            <div className="stage-bar">
              {row.map((v, k) => (v > 0 ? (
                <div key={k} style={{ flexGrow: v, background: BIN_COLORS[k % BIN_COLORS.length] }} title={`layer ${qsaLayer(q)} · ${binLabel(bins, k)}: ${((v / sum) * 100).toFixed(1)} %`}>
                  {v / sum > 0.12 ? <span>{Math.round((v / sum) * 100)}%</span> : null}
                </div>
              ) : null))}
            </div>
          </div>
        );
      })}
      <div className="timeline-legend small muted">
        {bins.map((b, k) => <span key={b}><i style={{ background: BIN_COLORS[k % BIN_COLORS.length] }} />{binLabel(bins, k)}</span>)}
      </div>
    </div>
  );
}

export function QsaPanel({ frames, scope, live }: { frames: Frames | null; scope: Scope; live: boolean }) {
  const s = qsaStats(frames);
  const means = useLoopAnalytics(scope);
  const m = means.data?.frame_version === 2 ? (means.data.qsa as QsaV2 | undefined) : undefined;
  // This source's Tier B tokens, else the means over runs.
  const fromSource = !!s?.tierB;
  const select = fromSource ? s!.select : m?.select ?? [];
  const ent = fromSource ? s!.attnEntropy : m?.attn_entropy ?? [];
  const host = s?.hostRows ?? m?.host_rows ?? [];
  const kvV = fromSource ? s!.kvRowsVram : m?.kv_rows_vram ?? 0;
  const kvH = fromSource ? s!.kvRowsHost : m?.kv_rows_host ?? 0;
  const bins = m?.bins?.length === QSA_BINS.length ? m.bins : QSA_BINS;
  const heads = m?.heads ?? QSA_HEADS;
  const anyHost = host.some((x) => x > 0) || kvH > 0;
  return (
    <section className="card dash-panel" aria-label="QSA statistics">
      <header className="dash-head">
        <h2 className="section-title">Sparse attention (QSA)</h2>
        <span className="spacer" />
        <span className="small muted mono">
          {fromSource ? `${s!.tierB} Tier B tokens${live ? " (live, sampled)" : ""}` : m ? `mean over ${means.data?.runs ?? 0} runs (${fmtInt(means.data?.tier_b_frames)} Tier B tokens)` : "—"}
        </span>
      </header>
      <p className="small muted dash-note">Share of the indexer's selected blocks by distance from the token, per QSA layer (layers 3, 7, …, 39).</p>
      {select.length >= QSA_LAYERS * bins.length ? <SelectBars select={select} bins={bins} /> : <p className="muted small">No Tier B tokens in this source yet.</p>}
      {ent.length >= QSA_LAYERS * heads ? (
        <div>
          <h3 className="small dash-sub">Attention entropy per QSA layer and head <span className="muted">(nats)</span></h3>
          <EntropyGrid values={ent} heads={heads} label={`Attention entropy, ${QSA_LAYERS} QSA layers by ${heads} heads`} />
        </div>
      ) : null}
      <h3 className="small dash-sub">K/V rows</h3>
      <p className="small mono muted">
        {fmtInt(Math.round(kvV))} in VRAM · {fmtInt(Math.round(kvH))} in host RAM
        {anyHost ? "" : " · no host reads (only the 1m mode keeps K/V rows in host RAM)"}
      </p>
      {anyHost && host.length ? (
        <MiniBars label="Rows read from host RAM per QSA layer" labels={(k) => `L${qsaLayer(k)}`} height={44} format={(v) => v.toFixed(0)}
          series={[{ name: "host rows per token", values: host, color: "#ff8a00" }]} />
      ) : null}
    </section>
  );
}
