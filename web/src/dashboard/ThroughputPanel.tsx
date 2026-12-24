import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { api, type Schemas } from "../api/client";
import { fmtInt } from "../format";
import type { Scope } from "./DashboardPage";

type Run = Schemas["RunSummary"];
export const MODE_COLORS: Record<string, string> = { "32k": "#3d5afe", "64k": "#00e5ff", "128k": "#d500f9", "256k": "#00ff9c", "1m": "#ff8a00" };

/** ms_per_token keys in execution order: frame version 1 (Inkling) and 2 (Qwen4). */
const STAGE_KEYS: [string, string][] = [
  ["prefix", "#555"], ["pass1", "#00e5ff"], ["pass2", "#00b8d4"], ["pass3", "#008ba3"], ["suffix", "#3d5afe"],
  ["stage1", "#00e5ff"], ["hop_stage12", "#ff8a00"], ["stage2", "#00ff9c"],
  ["head", "#d500f9"], ["cpu_experts", "#7c4dff"], ["mtp_draft", "#00b8d4"], ["sample", "#ffe600"],
  ["hop_edge_core", "#ff8a00"], ["hop_core_edge", "#ff8a00"],
];

/** The stage keys a breakdown has, known ones in execution order, then any others; with colours. */
export function stageKeys(ms: Record<string, number>): { key: string; color: string }[] {
  const known = STAGE_KEYS.filter(([k]) => k in ms).map(([key, color]) => ({ key, color }));
  const other = Object.keys(ms).filter((k) => !STAGE_KEYS.some(([x]) => x === k)).map((key) => ({ key, color: "#888" }));
  return [...known, ...other];
}

interface Metric { key: string; label: string; unit: string; get: (r: Run) => number | null }
export const METRICS: Metric[] = [
  { key: "tps", label: "Decode", unit: "tok/s", get: (r) => r.decode_tps },
  { key: "ttft", label: "Time to first token", unit: "ms", get: (r) => r.ttft_ms },
  // The run list has no prefill timing; prompt tokens over TTFT is a lower bound (TTFT includes queueing).
  { key: "prefill", label: "Prefill (≈ prompt ÷ TTFT)", unit: "tok/s", get: (r) => (r.prompt_tokens && r.ttft_ms ? (r.prompt_tokens / r.ttft_ms) * 1000 : null) },
];

function Scatter({ runs, m, onPick }: { runs: Run[]; m: Metric; onPick: (id: number) => void }) {
  const W = 560, H = 110, L = 44, B = 16;
  const pts = runs.map((r) => ({ r, t: new Date(r.created_at).getTime(), v: m.get(r) })).filter((p): p is { r: Run; t: number; v: number } => p.v !== null && Number.isFinite(p.v));
  if (!pts.length) return <p className="muted small">No runs with {m.label.toLowerCase()} yet.</p>;
  const t0 = Math.min(...pts.map((p) => p.t)), t1 = Math.max(...pts.map((p) => p.t), t0 + 1);
  const sorted = pts.map((p) => p.v).sort((a, b) => a - b);
  const vmax = Math.max(sorted[Math.floor(sorted.length * 0.98)]! * 1.1, 1e-9);
  const x = (t: number) => L + ((t - t0) / (t1 - t0)) * (W - L - 6);
  const y = (v: number) => H - B - (Math.min(v, vmax) / vmax) * (H - B - 6);
  const med = sorted[Math.floor(sorted.length / 2)]!;
  return (
    <figure className="scatter">
      <figcaption className="small">{m.label} <span className="muted mono">median {med < 100 ? med.toFixed(1) : fmtInt(Math.round(med))} {m.unit}</span></figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label={`${m.label} per run over time`}>
        {[0, 0.5, 1].map((f) => (
          <g key={f}>
            <line x1={L} x2={W} y1={y(vmax * f)} y2={y(vmax * f)} stroke="#1a1a1a" />
            <text x={L - 4} y={y(vmax * f) + 3} textAnchor="end" className="axis-text">{vmax * f < 100 ? (vmax * f).toFixed(0) : fmtInt(Math.round(vmax * f))}</text>
          </g>
        ))}
        <text x={L} y={H - 3} className="axis-text">{new Date(t0).toLocaleDateString("en-GB", { day: "numeric", month: "short" })}</text>
        <text x={W} y={H - 3} textAnchor="end" className="axis-text">{new Date(t1).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" })}</text>
        {pts.map((p) => (
          <circle key={p.r.id} cx={x(p.t)} cy={y(p.v)} r={3} fill={MODE_COLORS[p.r.context_mode ?? ""] ?? "#888"} fillOpacity={0.85} className="pt" onClick={() => onPick(p.r.id)}>
            <title>{`run #${p.r.id} · ${p.r.context_mode ?? "?"} · ${p.v.toFixed(1)} ${m.unit}`}</title>
          </circle>
        ))}
      </svg>
    </figure>
  );
}

export function ThroughputPanel({ scope, modelId }: { scope: Scope; modelId?: string | undefined }) {
  const navigate = useNavigate();
  const [mode, setMode] = useState("");
  const runs = useQuery({
    queryKey: ["runs", "dashboard", scope.chat_id ?? null],
    queryFn: ({ signal }) => api("get", "/api/runs", { query: { kind: "chat", limit: 1000, ...(scope.chat_id ? { chat_id: scope.chat_id } : {}) }, signal }),
    refetchInterval: 30_000,
  });
  const agg = useQuery({
    queryKey: ["analytics", "throughput", scope],
    queryFn: ({ signal }) => api("get", "/api/analytics/throughput", { query: scope, signal }),
    staleTime: 30_000,
  });
  // The run list has no model filter: keep the served model's runs (null: before the model was recorded).
  const all = (runs.data?.runs ?? []).filter((r) => !modelId || r.model_id === null || r.model_id === modelId);
  const modes = [...new Set(all.map((r) => r.context_mode).filter(Boolean))] as string[];
  const shown = mode ? all.filter((r) => r.context_mode === mode) : all;
  const a = agg.data;
  const ms = (a?.ms_per_token ?? {}) as Record<string, number>;
  const stages = stageKeys(ms);
  const total = stages.reduce((n, s) => n + Math.max(0, ms[s.key] ?? 0), 0);
  const spec = (a?.speculative ?? {}) as { drafted?: number; accepted?: number; acceptance?: number };
  const spill = (a?.spill ?? {}) as { cold_experts_per_token?: number };
  const negHop = stages.map((s) => s.key).filter((k) => k.startsWith("hop") && (ms[k] ?? 0) < 0);
  return (
    <section className="card dash-panel" aria-label="Throughput">
      <header className="dash-head">
        <h2 className="section-title">Throughput</h2>
        <div className="seg" role="group" aria-label="Context mode filter">
          <button aria-pressed={mode === ""} onClick={() => setMode("")}>all</button>
          {modes.map((m) => <button key={m} aria-pressed={mode === m} onClick={() => setMode(m)}><i className="mode-dot" style={{ background: MODE_COLORS[m] }} />{m}</button>)}
        </div>
        <span className="spacer" />
        <span className="small muted mono">{shown.length} chat runs</span>
      </header>
      {runs.isError ? <p className="danger small">{runs.error.message}</p> : null}
      {METRICS.map((m) => <Scatter key={m.key} runs={shown} m={m} onPick={(id) => void navigate(`/runs/${id}`)} />)}
      {a ? (
        <div>
          <h3 className="small dash-sub">
            Where a token's time goes <span className="muted mono">({fmtInt(a.tokens)} tokens over {a.runs} runs · {a.tokens_per_s?.toFixed(1)} tok/s wall{spec.drafted ? ` · ${Math.round((spec.acceptance ?? 0) * 100)} % drafts accepted` : ""}{typeof spill.cold_experts_per_token === "number" ? ` · ${spill.cold_experts_per_token.toFixed(2)} cold experts per token` : ""})</span>
          </h3>
          <div className="stage-bar" role="img" aria-label="Milliseconds per token by stage">
            {stages.filter(({ key: k }) => (ms[k] ?? 0) > 0).map(({ key: k, color }) => (
              <div key={k} style={{ flexGrow: ms[k], background: color }} title={`${k}: ${ms[k]!.toFixed(3)} ms`}>
                {(ms[k] ?? 0) / total > 0.08 ? <span>{k} {ms[k]!.toFixed(2)}</span> : null}
              </div>
            ))}
          </div>
          {negHop.length ? <p className="warn small">Negative mean hand-off time ({negHop.map((k) => `${k} ${ms[k]!.toFixed(3)} ms`).join(", ")}): the cards' clock offset looks off; reported as measured.</p> : null}
        </div>
      ) : null}
    </section>
  );
}
