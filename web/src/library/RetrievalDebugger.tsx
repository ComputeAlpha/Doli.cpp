import { useMutation } from "@tanstack/react-query";
import { useState } from "react";
import { api, type Schemas } from "../api/client";
import { CitationPanel } from "../chat/CitationPanel";
import { fmtInt, fmtMs } from "../format";

type Passage = Schemas["Passage"];
type Result = Schemas["SearchResult"] & { context: string };

interface Column {
  key: string;
  title: string;
  hint: string;
  rows: Passage[];
  metric: (p: Passage) => string;
  rank: (p: Passage, i: number) => string;
}

function columns(r: Result): Column[] {
  const all = r.candidates ?? r.passages;
  const by = <T,>(f: (p: Passage) => T | null, desc = false) =>
    all.filter((p) => f(p) !== null).sort((a, b) => {
      const x = f(a) as unknown as number;
      const y = f(b) as unknown as number;
      return desc ? y - x : x - y;
    });
  const cols: Column[] = [
    { key: "dense", title: "Dense", hint: `vector search · ${fmtInt(r.dense_hits)} hits`, rows: by((p) => p.dense_rank), metric: (p) => (p.distance !== null ? `d ${p.distance.toFixed(3)}` : ""), rank: (p) => `#${p.dense_rank}` },
    { key: "sparse", title: "Sparse", hint: `full text · ${fmtInt(r.sparse_hits)} hits`, rows: by((p) => p.sparse_rank), metric: (p) => (p.text_rank !== null ? `ts ${p.text_rank.toFixed(3)}` : ""), rank: (p) => `#${p.sparse_rank}` },
    { key: "fused", title: "Fused", hint: `reciprocal rank fusion · ${fmtInt(r.candidates_count)} candidates`, rows: by((p) => p.rrf, true), metric: (p) => `rrf ${p.rrf.toFixed(4)}`, rank: (_p, i) => `#${i + 1}` },
  ];
  cols.push(
    r.reranked
      ? { key: "rerank", title: "Reranked", hint: `cross-encoder · best ${r.best_score?.toFixed(3) ?? "—"}`, rows: by((p) => p.score, true), metric: (p) => (p.score !== null ? p.score.toFixed(4) : ""), rank: (_p, i) => `#${i + 1}` }
      : { key: "rerank", title: "Reranked", hint: r.degraded ? `skipped: ${r.degraded}` : "reranker off", rows: [], metric: () => "", rank: () => "" },
  );
  return cols;
}

const STEPS = [
  ["embed_ms", "embed"],
  ["dense_ms", "dense"],
  ["sparse_ms", "sparse"],
  ["fetch_ms", "fetch"],
  ["rerank_ms", "rerank"],
] as const;

function Timings({ t }: { t: Schemas["RetrievalTimings"] }) {
  const total = t.total_ms || 1;
  return (
    <div className="timings" aria-label="Retrieval timings">
      <div className="timing-bar">
        {STEPS.map(([k, label]) => {
          const v = (t as Record<string, number | undefined>)[k];
          return v ? <span key={k} className={`seg-${label}`} style={{ width: `${Math.max(0.5, (v / total) * 100)}%` }} title={`${label} ${fmtMs(v)}`} /> : null;
        })}
      </div>
      <div className="mono small muted timing-legend">
        {STEPS.map(([k, label]) => {
          const v = (t as Record<string, number | undefined>)[k];
          return v !== undefined ? <span key={k}><i className={`seg-${label}`} /> {label} {fmtMs(v)}</span> : null;
        })}
        <span className="timing-total">total {fmtMs(t.total_ms)}</span>
      </div>
    </div>
  );
}

export function RetrievalDebugger({ projectId }: { projectId: number }) {
  const [query, setQuery] = useState("");
  const [k, setK] = useState("");
  const [rerank, setRerank] = useState(true);
  const [hover, setHover] = useState<string | null>(null);
  const [open, setOpen] = useState<Passage | null>(null);
  const search = useMutation({
    mutationFn: () =>
      api("post", "/api/projects/{id}/search", { path: { id: projectId }, body: { query: query.trim(), rerank, ...(k ? { k: Number(k) } : {}) } }) as Promise<Result>,
  });
  const r = search.data;
  const kept = new Set(r?.passages.map((p) => p.id));

  return (
    <div className={`debugger${open ? " with-panel" : ""}`}>
      <div className="debugger-main">
        <h2>Retrieval debugger</h2>
        <p className="muted small">Runs the project's hybrid retrieval as a chat would, and shows every candidate's place in each step.</p>
        <form
          className="search-form"
          onSubmit={(e) => {
            e.preventDefault();
            if (query.trim()) search.mutate();
          }}
        >
          <input className="input search-input" placeholder="A question, as a user would ask it" value={query} maxLength={4000} onChange={(e) => setQuery(e.target.value)} aria-label="Query" />
          <label className="ctl">
            <span className="muted small">Keep</span>
            <input className="input" type="number" min={1} max={50} placeholder="default" value={k} onChange={(e) => setK(e.target.value)} aria-label="Passages kept" style={{ width: 80 }} />
          </label>
          <label className="toggle"><input type="checkbox" checked={rerank} onChange={(e) => setRerank(e.target.checked)} /> Rerank</label>
          <button className={`btn primary${search.isPending ? " spectrum-border" : ""}`} type="submit" disabled={!query.trim() || search.isPending}>
            {search.isPending ? "Searching…" : "Search"}
          </button>
        </form>
        {search.isPending && rerank ? <div className="muted small">Reranking takes a few seconds on the CPU.</div> : null}
        {search.isError ? <div className="danger">{search.error.message}</div> : null}

        {r ? (
          <div className="search-result">
            <div className="mono small search-summary">
              <span>{fmtInt(r.passages.length)} kept</span>
              <span>{fmtInt(r.candidates_count)} candidates</span>
              <span>{r.reranked ? "reranked" : "not reranked"}</span>
              {r.degraded ? <span className="warn">degraded: {r.degraded}</span> : null}
            </div>
            <Timings t={r.timings} />
            <div className="rank-columns" onMouseLeave={() => setHover(null)}>
              {columns(r).map((c) => (
                <div key={c.key} className="rank-col panel">
                  <div className="rank-head">
                    <h3>{c.title}</h3>
                    <div className="muted small">{c.hint}</div>
                  </div>
                  <ol className="rank-rows">
                    {c.rows.map((p, i) => (
                      <li key={p.id}>
                        <button
                          className={`rank-row${kept.has(p.id) ? " kept" : ""}${hover === p.id ? " hover" : ""}`}
                          onMouseEnter={() => setHover(p.id)}
                          onFocus={() => setHover(p.id)}
                          onClick={() => setOpen(p)}
                          title={`${p.path} · ${p.heading_path.join(" › ")}`}
                        >
                          <span className="mono rank-n">{c.rank(p, i)}</span>
                          <span className="mono rank-id">[{p.id}]</span>
                          <span className="rank-where">{p.path.split("/").pop()} <span className="muted">{p.heading_path.at(-1)}</span></span>
                          <span className="mono muted rank-metric">{c.metric(p)}</span>
                        </button>
                      </li>
                    ))}
                    {!c.rows.length ? <li className="muted small">—</li> : null}
                  </ol>
                </div>
              ))}
            </div>
            <details className="context-block">
              <summary className="muted">The context block the model receives ({fmtInt(r.context.length)} characters)</summary>
              <pre className="mono">{r.context}</pre>
            </details>
          </div>
        ) : null}
      </div>
      {open ? <CitationPanel passage={open} onClose={() => setOpen(null)} /> : null}
    </div>
  );
}
