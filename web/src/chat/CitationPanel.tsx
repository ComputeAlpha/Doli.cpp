import { useQuery } from "@tanstack/react-query";
import { useEffect, useRef } from "react";
import { Link } from "react-router-dom";
import { api, type Schemas } from "../api/client";

type Passage = Schemas["Passage"];

/** The source of a citation: the passage's lines in its document, with context. */
export function CitationPanel({ passage, onClose }: { passage: Passage; onClose: () => void }) {
  const doc = useQuery({
    queryKey: ["document", passage.document_id, "content"],
    queryFn: ({ signal }) => api("get", "/api/documents/{id}", { path: { id: passage.document_id }, query: { content: "true" }, signal }),
    staleTime: 60_000,
  });
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    ref.current?.querySelector(".src-line.hit")?.scrollIntoView({ block: "center" });
  }, [doc.data]);
  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [onClose]);

  const lines = (doc.data?.content ?? "").split("\n");
  const from = Math.max(1, passage.line_start - 6);
  const to = Math.min(lines.length, passage.line_end + 6);

  return (
    <aside className="cite-panel panel raised" aria-label="Citation source">
      <header>
        <div>
          <div className="mono accent">[{passage.id}]</div>
          <div className="cite-title">{passage.title}</div>
          <div className="muted small">{passage.path} · lines {passage.line_start}–{passage.line_end}</div>
          <div className="muted small">{passage.heading_path.join(" › ")}</div>
        </div>
        <button className="btn" onClick={onClose} aria-label="Close">✕</button>
      </header>
      <div className="mono small muted cite-scores">
        {passage.score !== null ? <span>rerank {passage.score.toFixed(3)}</span> : null}
        <span>rrf {passage.rrf.toFixed(4)}</span>
        {passage.dense_rank !== null ? <span>dense #{passage.dense_rank}</span> : null}
        {passage.sparse_rank !== null ? <span>sparse #{passage.sparse_rank}</span> : null}
        <span>{passage.tokens} tokens</span>
      </div>
      <div className="cite-src mono" ref={ref}>
        {doc.isPending ? (
          <>
            <div className="skeleton" style={{ height: 12, width: "90%" }} />
            <div className="skeleton" style={{ height: 12, width: "70%", marginTop: 8 }} />
          </>
        ) : doc.isError ? (
          passage.text ? <pre>{passage.text}</pre> : <div className="danger">{doc.error.message}</div>
        ) : (
          lines.slice(from - 1, to).map((l, i) => {
            const n = from + i;
            const hit = n >= passage.line_start && n <= passage.line_end;
            return (
              <div key={n} className={`src-line${hit ? " hit" : ""}`}>
                <span className="ln">{n}</span>
                <span className="lt">{l || " "}</span>
              </div>
            );
          })
        )}
      </div>
      <footer>
        <Link to={`/library/${passage.document_id}?lines=${passage.line_start}-${passage.line_end}`}>Open in Library →</Link>
      </footer>
    </aside>
  );
}
