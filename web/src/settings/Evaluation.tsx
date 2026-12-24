import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Fragment, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { kvChoices, modeNames, useModel } from "../api/model";
import { api, type Schemas } from "../api/client";
import { toast } from "../components/toasts";
import { fmtAgo, fmtMs } from "../format";

type EvalResult = Schemas["EvalResult"];
type Config = Schemas["EvalConfig"];
type Obj = Record<string, unknown>;
type ConfigSummary = {
  config?: Obj; total?: number; passed?: number; rate?: number; skipped?: number; categories?: Record<string, { passed: number; total: number; rate: number }>;
  citation_precision?: number | null; expected_cited_rate?: number | null; tool_calls?: { calls?: number; errors?: number; validity?: number | null };
  ttft_ms_mean?: number | null; decode_tps_mean?: number | null;
};

const CATEGORIES = ["retrieval", "tool_use", "formatting", "refusal", "long", "multi_doc"];
const evalKey = ["evals"] as const;
const pct = (v: number | null | undefined) => (v === null || v === undefined ? "—" : `${Math.round(v * 100)} %`);

export function configName(c: Obj | Config | undefined, i: number): string {
  if (!c) return `config ${i + 1}`;
  const parts = [c.kv_precision && c.kv_precision !== "auto" ? `KV ${String(c.kv_precision)}` : null, c.context_mode ? String(c.context_mode) : null, (c as Obj).global_kv ? `global ${String((c as Obj).global_kv)}` : null];
  return parts.filter(Boolean).join(" · ") || "current settings";
}

export function Evaluation() {
  const [params, setParams] = useSearchParams();
  const runId = Number(params.get("run")) || null;
  const evals = useQuery({
    queryKey: evalKey,
    queryFn: ({ signal }) => api("get", "/api/evals", { signal }),
    refetchInterval: (q) => (q.state.data?.status.running ? 1500 : 15_000),
  });
  const open = (id: number | null) => setParams(id ? { tab: "evaluation", run: String(id) } : { tab: "evaluation" }, { replace: false });
  if (evals.isError) return <p className="danger">{evals.error.message}</p>;
  const e = evals.data;
  if (!e) return <div className="skeleton" style={{ height: 200 }} />;
  const byCat = CATEGORIES.map((c) => [c, e.set.cases.filter((x) => x.category === c).length] as const).filter(([, n]) => n);
  return (
    <div className="evaluation">
      <p className="small">
        <strong>{e.set.cases.length} cases</strong> <span className="muted">({byCat.map(([c, n]) => `${n} ${c.replace("_", " ")}`).join(", ")}) over the
          “{e.set.reference_project}” project ({e.set.documents} documents) · set {e.set.version}</span>
      </p>
      {e.status.running ? <Progress status={e.status} /> : null}
      {runId ? <RunView id={runId} setVersion={e.set.version} onBack={() => open(null)} /> : (
        <>
          <StartForm disabled={e.status.running} onStarted={open} cases={e.set.cases} />
          <section className="card" aria-label="Evaluation runs">
            <h2 className="section-title">Runs</h2>
            {e.runs.length ? (
              <table className="data-table compact">
                <thead><tr><th>Run</th><th>Started</th><th>Status</th><th>Results by configuration</th><th>Set</th></tr></thead>
                <tbody>
                  {e.runs.map((r) => (
                    <tr key={r.id} className="clickable" onClick={() => open(r.id)}>
                      <td className="mono"><button className="linkish" onClick={() => open(r.id)}>#{r.id}</button></td>
                      <td className="small" title={r.started_at}>{fmtAgo(r.started_at)}</td>
                      <td><span className={`status-badge ${r.status}`}>{r.status}</span></td>
                      <td className="small">
                        {((r.summary.configs ?? []) as ConfigSummary[]).map((c, i) => (
                          <span key={i} className="config-score">
                            {configName(c.config, i)}: <strong className={rateClass(c.rate)}>{c.passed}/{c.total}</strong>
                          </span>
                        ))}
                      </td>
                      <td className={`mono small${r.set_version !== e.set.version ? " warn" : " muted"}`} title={r.set_version !== e.set.version ? "an older version of the set" : undefined}>{r.set_version.slice(0, 8)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : <p className="muted small">No evaluation runs yet.</p>}
          </section>
        </>
      )}
    </div>
  );
}

const rateClass = (r: number | undefined) => (r === undefined ? "" : r >= 0.9 ? "ok" : r >= 0.7 ? "" : r >= 0.5 ? "warn" : "danger");

function Progress({ status }: { status: Schemas["EvalStatus"] }) {
  const qc = useQueryClient();
  const cancel = useMutation({
    mutationFn: () => api("post", "/api/evals/runs/{id}/cancel", { path: { id: status.run_id! } }),
    onSuccess: () => { toast("Cancelling after the current case"); void qc.invalidateQueries({ queryKey: evalKey }); },
    onError: (e) => toast(e.message, "error"),
  });
  const p = status.total ? (status.done ?? 0) / status.total : 0;
  return (
    <section className="card eval-progress spectrum-border" aria-label="Evaluation progress">
      <div className="row">
        <span className="small">
          Run <Link to={`/settings?tab=evaluation&run=${status.run_id ?? ""}`}>#{status.run_id}</Link> · {status.done ?? 0} of {status.total ?? "?"} cases
          {status.case ? <> · <span className="mono">{status.case}</span></> : null}
          {status.config !== undefined ? <> · configuration {status.config + 1}</> : null}
        </span>
        <span className="spacer" />
        <button className="btn danger" disabled={cancel.isPending || status.run_id === null} onClick={() => cancel.mutate()}>Cancel</button>
      </div>
      <div className="ingest-bar" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(p * 100)}>
        <div className="ingest-fill" style={{ width: `${p * 100}%` }} />
      </div>
      <p className="muted small">Chats wait while a case runs; the run restores the settings it found when it ends.</p>
    </section>
  );
}

function StartForm({ disabled, onStarted, cases }: { disabled: boolean; onStarted: (id: number) => void; cases: Schemas["EvalSet"]["cases"] }) {
  const model = useModel();
  const qc = useQueryClient();
  const present = CATEGORIES.filter((c) => cases.some((x) => x.category === c));
  const [cats, setCats] = useState<string[]>(present);
  const [configs, setConfigs] = useState<Config[]>([{}]);
  const n = cases.filter((c) => cats.includes(c.category)).length * configs.length;
  const start = useMutation({
    mutationFn: () => api("post", "/api/evals/runs", {
      body: { ...(cats.length < present.length ? { categories: cats } : {}), configs: configs.map((c) => Object.fromEntries(Object.entries(c).filter(([, v]) => v))) },
    }),
    onSuccess: (r) => { toast(`Evaluation run #${r.id} started`); void qc.invalidateQueries({ queryKey: evalKey }); onStarted(r.id); },
    onError: (e) => toast(e.message, "error"),
  });
  const setCfg = (i: number, c: Config) => setConfigs(configs.map((x, k) => (k === i ? c : x)));
  return (
    <form className="card eval-start" aria-label="Start an evaluation" onSubmit={(e) => { e.preventDefault(); start.mutate(); }}>
      <h2 className="section-title">New run</h2>
      <div className="row cat-picks">
        {present.map((c) => (
          <label key={c} className="small">
            <input type="checkbox" checked={cats.includes(c)} onChange={(e) => setCats(e.target.checked ? [...cats, c] : cats.filter((x) => x !== c))} /> {c.replace("_", " ")}
          </label>
        ))}
      </div>
      <div className="eval-configs">
        {configs.map((c, i) => (
          <div key={i} className="row eval-config">
            <span className="small muted">Configuration {i + 1}</span>
            <label className="small muted">KV{" "}
              <select className="input" value={c.kv_precision ?? "auto"} onChange={(e) => setCfg(i, { ...c, kv_precision: e.target.value as NonNullable<Config["kv_precision"]> })}>
                {kvChoices(model).map((k) => <option key={k} value={k}>{k}</option>)}
              </select>
            </label>
            <label className="small muted">Mode{" "}
              <select className="input" value={c.context_mode ?? ""} onChange={(e) => {
                const { context_mode: _m, ...rest } = c;
                setCfg(i, e.target.value ? { ...rest, context_mode: e.target.value as Schemas["ContextMode"] } : rest);
              }}>
                <option value="">current</option>{modeNames(model).map((m) => <option key={m}>{m}</option>)}
              </select>
            </label>
            {configs.length > 1 ? <button type="button" className="linkish small" onClick={() => setConfigs(configs.filter((_, k) => k !== i))}>remove</button> : null}
          </div>
        ))}
        {configs.length < 4 ? <button type="button" className="linkish small" onClick={() => setConfigs([...configs, {}])}>+ Add a configuration to compare</button> : null}
      </div>
      <div className="row">
        <span className="small muted">{n} cases to run{configs.length > 1 ? `, ${configs.length} configurations` : ""}. Other configurations restart the engine between them.</span>
        <span className="spacer" />
        <button className="btn primary" disabled={disabled || !cats.length || start.isPending}>{disabled ? "A run is in progress" : "Start"}</button>
      </div>
    </form>
  );
}

function RunView({ id, setVersion, onBack }: { id: number; setVersion: string; onBack: () => void }) {
  const run = useQuery({
    queryKey: [...evalKey, "run", id],
    queryFn: ({ signal }) => api("get", "/api/evals/runs/{id}", { path: { id }, signal }),
    refetchInterval: (q) => (q.state.data?.run.status === "running" ? 1500 : false),
  });
  const [failedOnly, setFailedOnly] = useState(false);
  const [open, setOpen] = useState<string | null>(null);
  if (run.isError) return <p className="danger">{run.error.message} <button className="linkish" onClick={onBack}>Back</button></p>;
  if (!run.data) return <div className="skeleton" style={{ height: 200 }} />;
  const { run: r, results } = run.data;
  const summaries = (r.summary.configs ?? []) as ConfigSummary[];
  const nConfigs = Math.max(summaries.length, ...results.map((x) => ((x.config.index as number | undefined) ?? 0) + 1));
  const caseNames = [...new Set(results.map((x) => x.case))];
  const cell = (c: string, i: number) => results.find((x) => x.case === c && ((x.config.index as number | undefined) ?? 0) === i);
  const shown = failedOnly ? caseNames.filter((c) => Array.from({ length: nConfigs }, (_, i) => cell(c, i)).some((x) => x && !x.passed)) : caseNames;
  const cfgOf = (i: number) => summaries[i]?.config ?? results.find((x) => x.config.index === i)?.config;
  return (
    <div className="eval-run">
      <div className="row">
        <button className="linkish small" onClick={onBack}>← All runs</button>
        <h2 className="eval-run-title">Run #{r.id} <span className={`status-badge ${r.status}`}>{r.status}</span></h2>
        <span className="muted small">started {fmtAgo(r.started_at)}{r.finished_at ? `, took ${fmtMs(new Date(r.finished_at).getTime() - new Date(r.started_at).getTime())}` : ""}</span>
        {r.set_version !== setVersion ? <span className="warn small">· ran an older version of the set</span> : null}
      </div>
      {r.error ? <p className="danger small">{r.error}</p> : null}
      {typeof r.summary.index_warning === "string" ? <p className="warn small">{r.summary.index_warning}</p> : null}
      {summaries.length ? (
        <table className="data-table compact eval-summary" aria-label="Summary">
          <thead><tr><th /> {summaries.map((s, i) => <th key={i} className="num">{configName(s.config, i)}</th>)}</tr></thead>
          <tbody>
            <tr><td>passed</td>{summaries.map((s, i) => <td key={i} className={`num mono ${rateClass(s.rate)}`}>{s.passed}/{s.total} · {pct(s.rate)}</td>)}</tr>
            {CATEGORIES.filter((c) => summaries.some((s) => s.categories?.[c])).map((c) => (
              <tr key={c}><td className="muted">{c.replace("_", " ")}</td>{summaries.map((s, i) => {
                const x = s.categories?.[c];
                return <td key={i} className={`num mono small ${rateClass(x?.rate)}`}>{x ? `${x.passed}/${x.total}` : "—"}</td>;
              })}</tr>
            ))}
            <tr><td className="muted">citation precision</td>{summaries.map((s, i) => <td key={i} className="num mono small">{pct(s.citation_precision)}</td>)}</tr>
            <tr><td className="muted">expected source cited</td>{summaries.map((s, i) => <td key={i} className="num mono small">{pct(s.expected_cited_rate)}</td>)}</tr>
            <tr><td className="muted">tool calls valid</td>{summaries.map((s, i) => <td key={i} className="num mono small">{pct(s.tool_calls?.validity)} <span className="muted">of {s.tool_calls?.calls ?? 0}</span></td>)}</tr>
            <tr><td className="muted">TTFT mean</td>{summaries.map((s, i) => <td key={i} className="num mono small">{fmtMs(s.ttft_ms_mean)}</td>)}</tr>
            <tr><td className="muted">decode mean</td>{summaries.map((s, i) => <td key={i} className="num mono small">{s.decode_tps_mean ? `${s.decode_tps_mean.toFixed(1)} tok/s` : "—"}</td>)}</tr>
          </tbody>
        </table>
      ) : null}
      <div className="row">
        <h3 className="small">Cases</h3>
        <label className="small"><input type="checkbox" checked={failedOnly} onChange={(e) => setFailedOnly(e.target.checked)} /> failed only</label>
      </div>
      <table className="data-table compact eval-results" aria-label="Results">
        <thead><tr><th>Case</th><th>Category</th>{Array.from({ length: nConfigs }, (_, i) => <th key={i}>{configName(cfgOf(i), i)}</th>)}</tr></thead>
        <tbody>
          {shown.map((c) => {
            const first = results.find((x) => x.case === c)!;
            return (
              <Fragment key={c}>
                <tr>
                  <td className="mono small">{c}</td>
                  <td className="small muted">{first.category.replace("_", " ")}</td>
                  {Array.from({ length: nConfigs }, (_, i) => {
                    const x = cell(c, i);
                    const k = `${c}|${i}`;
                    return (
                      <td key={i}>
                        {x ? (
                          <button className={`result-chip ${x.passed ? "pass" : "fail"}${open === k ? " open" : ""}`} aria-expanded={open === k} onClick={() => setOpen(open === k ? null : k)}>
                            {x.passed ? "pass" : "fail"}{x.score !== null && !x.passed ? ` ${Math.round(x.score * 100)}%` : ""}
                          </button>
                        ) : <span className="muted small">{r.status === "running" ? "…" : "—"}</span>}
                      </td>
                    );
                  })}
                </tr>
                {open?.startsWith(`${c}|`) ? (
                  <tr className="preview-row"><td colSpan={2 + nConfigs}><ResultDetail x={cell(c, Number(open.split("|")[1]))!} /></td></tr>
                ) : null}
              </Fragment>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function ResultDetail({ x }: { x: EvalResult }) {
  const d = x.details as Obj;
  const checks = (d.checks ?? []) as { check: string; ok: boolean; detail?: string }[];
  const tools = (d.tools ?? []) as string[];
  const cites = (d.citations ?? []) as { n?: number; path?: string }[];
  return (
    <div className="result-detail">
      <div>
        <h4 className="small">Checks</h4>
        <ul className="checks">
          {checks.map((c, i) => <li key={i} className={c.ok ? "ok" : "danger"}>{c.ok ? "✓" : "✗"} {c.check}{c.detail ? <span className="muted"> · {c.detail}</span> : null}</li>)}
        </ul>
        <dl className="kv">
          <dt>tools</dt><dd>{tools.length ? tools.join(", ") : "none"}</dd>
          <dt>citations</dt><dd>{cites.length ? cites.map((c) => c.path).join(", ") : "none"}</dd>
          <dt>TTFT</dt><dd>{fmtMs(d.ttft_ms as number | null)}</dd>
          <dt>total</dt><dd>{fmtMs(d.total_ms as number | null)}</dd>
          <dt>stop</dt><dd>{String(d.stop_reason ?? "—")}</dd>
          {typeof d.error === "string" ? (<><dt>error</dt><dd className="danger">{d.error}</dd></>) : null}
          <dt>run</dt><dd>{x.run_id !== null ? <Link to={`/runs/${x.run_id}`}>#{x.run_id}</Link> : "—"}{typeof d.chat_id === "number" ? <> · <Link to={`/chat/${d.chat_id}`}>chat {d.chat_id}</Link></> : null}</dd>
        </dl>
      </div>
      <div>
        <h4 className="small">Answer</h4>
        <pre className="result-answer">{x.answer || "(empty)"}</pre>
      </div>
    </div>
  );
}
