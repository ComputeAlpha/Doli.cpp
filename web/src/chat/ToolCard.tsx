import { useContext, useState } from "react";
import type { Schemas } from "../api/client";
import { Citations } from "./Markdown";
import { fmtInt, fmtMs, type ToolCard as Card } from "./turn";

type Passage = Schemas["Passage"];

const LABELS: Record<string, string> = {
  rag_search: "Search documents",
  doc_read: "Read document",
  doc_outline: "Document outline",
  doc_grep: "Search in document",
  table_query: "Query table",
  web_search: "Web search",
  web_fetch: "Fetch page",
};

function summary(c: Card): string {
  const a = c.arguments;
  if (a && typeof a === "object") {
    const o = a as Record<string, unknown>;
    for (const k of ["query", "sql", "url", "pattern", "path", "document", "name"]) if (typeof o[k] === "string") return o[k] as string;
    if (typeof o.document_id === "number") return `document ${o.document_id}${o.line_start ? `, lines ${o.line_start}–${o.line_end ?? ""}` : ""}`;
  }
  return c.valid ? "" : (c.raw ?? "invalid call");
}

function passagesOf(data: unknown): Passage[] {
  const p = data && typeof data === "object" ? (data as { passages?: unknown }).passages : undefined;
  return Array.isArray(p) ? (p as Passage[]) : [];
}

export function ToolCardView({ card, retrieval }: { card: Card; retrieval?: Schemas["EvStatus"] | undefined }) {
  const [open, setOpen] = useState(false);
  const { open: openPassage } = useContext(Citations);
  const r = card.result;
  const state = card.running ? "running" : !card.valid ? "invalid" : r ? (r.ok ? "ok" : "failed") : "pending";
  const passages = r ? passagesOf(r.data) : [];
  const title = card.auto ? "Automatic retrieval" : (LABELS[card.name] ?? card.name);

  return (
    <div className={`tool-card panel ${state}${card.running ? " spectrum-border" : ""}`}>
      <button type="button" className="tool-head" onClick={() => setOpen((o) => !o)} aria-expanded={open}>
        <span className={`dot ${state === "ok" ? "ok" : state === "running" || state === "pending" ? "" : "bad"}`} aria-hidden />
        <span className="tool-name">{title}</span>
        <span className="tool-arg mono">{summary(card)}</span>
        <span className="tool-meta mono muted">
          {card.running ? "running…" : r ? `${r.ok ? "" : (r.error ?? "error") + " · "}${fmtMs(r.ms)}${passages.length ? ` · ${passages.length} passages` : ""}` : state === "invalid" ? "invalid call" : ""}
        </span>
        <span className="chev" aria-hidden>{open ? "▾" : "▸"}</span>
      </button>
      {open ? (
        <div className="tool-body">
          {card.auto && retrieval?.state === "retrieved" ? (
            <div className="mono muted small">
              {fmtInt(retrieval.candidates)} candidates → {fmtInt(retrieval.passages)} passages · best score {retrieval.best_score?.toFixed(3) ?? "—"} ·
              embed {fmtMs(retrieval.timings?.embed_ms)} · rerank {fmtMs(retrieval.timings?.rerank_ms)} · total {fmtMs(retrieval.ms)}
              {retrieval.degraded ? <span className="warn"> · degraded: {retrieval.degraded}</span> : null}
            </div>
          ) : null}
          <div className="tool-section">
            <h3>Arguments</h3>
            <pre className="mono">{card.valid ? JSON.stringify(card.arguments, null, 2) : (card.raw ?? "")}</pre>
          </div>
          {passages.length ? (
            <div className="tool-section">
              <h3>Passages</h3>
              <ul className="passages">
                {passages.map((p) => (
                  <li key={p.id}>
                    <button type="button" className="passage-row" onClick={() => openPassage(p)}>
                      <span className="mono accent">[{p.id}]</span>
                      <span>{p.path}</span>
                      <span className="muted">{p.heading_path.at(-1)}</span>
                      <span className="mono muted">{p.score !== null ? p.score.toFixed(3) : `rrf ${p.rrf.toFixed(3)}`}</span>
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          ) : r ? (
            <div className="tool-section">
              <h3>Result{r.tokens ? ` · ${fmtInt(r.tokens)} tokens` : ""}</h3>
              <pre className="mono tool-result">{r.content}</pre>
            </div>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}
