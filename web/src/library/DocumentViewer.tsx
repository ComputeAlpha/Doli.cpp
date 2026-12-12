import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useMemo, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import { CodeBlock } from "../components/CodeBlock";
import { rehypeCodeHighlight } from "../components/codeHighlight";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import remarkGfm from "remark-gfm";
import { api, ApiError, type Schemas } from "../api/client";
import { toast } from "../components/toasts";
import { fmtAgo, fmtBytes, fmtInt } from "../format";
import { projectKeys } from "../projects/queries";
import { StatusBadge } from "../projects/StatusBadge";
import { blankFrontMatter, parseLines, rehypeChunkOverlay, type ChunkSpan } from "./chunkOverlay";

type Detail = Schemas["DocumentDetail"];
type Chunk = Detail["chunks"][number];

export function DocumentViewer({ id }: { id: number }) {
  const qc = useQueryClient();
  const navigate = useNavigate();
  const [params, setParams] = useSearchParams();
  const view = params.get("view") === "source" ? "source" : "rendered";
  const [overlay, setOverlay] = useState(true);
  const [rail, setRail] = useState<"outline" | "chunks">("outline");
  const [selected, setSelected] = useState<number | null>(null);
  const body = useRef<HTMLDivElement>(null);

  const doc = useQuery({
    queryKey: projectKeys.documentContent(id),
    queryFn: ({ signal }) => api("get", "/api/documents/{id}", { path: { id }, query: { content: "true" }, signal }),
    refetchInterval: (q) => (q.state.data && (q.state.data.status === "pending" || q.state.data.status === "indexing") ? 1500 : false),
  });
  const d = doc.data;

  const reindex = useMutation({
    mutationFn: (full: boolean) => api("post", "/api/documents/{id}/reindex", { path: { id }, body: { full } }),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: projectKeys.documentContent(id) });
      if (d) void qc.invalidateQueries({ queryKey: projectKeys.documents(d.project_id) });
    },
    onError: (e) => toast(e.message, "error"),
  });
  const del = useMutation({
    mutationFn: () => api("delete", "/api/documents/{id}", { path: { id } }),
    onSuccess: () => {
      if (d) void qc.invalidateQueries({ queryKey: projectKeys.documents(d.project_id) });
      navigate(d ? `/library?project=${d.project_id}` : "/library");
    },
    onError: (e) => toast(e.message, "error"),
  });

  const chunks = d?.chunks ?? [];
  const selectedChunk = selected !== null ? chunks.find((c) => c.ordinal === selected) : undefined;
  const linked = parseLines(params.get("lines"));
  const highlight: [number, number] | null = selectedChunk ? [selectedChunk.line_start, selectedChunk.line_end] : linked;

  // Scroll to the highlighted lines once the text is there.
  useEffect(() => {
    if (!highlight || !body.current) return;
    const el = body.current.querySelector(".hl, .src-line.hit");
    el?.scrollIntoView({ block: "center", behavior: "smooth" });
  }, [highlight?.[0], highlight?.[1], view, d?.content]);

  function goToLine(line: number) {
    const root = body.current;
    if (!root) return;
    const els = [...root.querySelectorAll<HTMLElement>("[data-line]")];
    const target =
      els.find((e) => Number(e.dataset.line) <= line && Number(e.dataset.end) >= line) ??
      els.find((e) => Number(e.dataset.line) >= line);
    target?.scrollIntoView({ block: "start", behavior: "smooth" });
  }

  if (doc.isError)
    return (
      <div className="viewer-empty">
        <p className="danger">{doc.error instanceof ApiError && doc.error.status === 404 ? "This document no longer exists." : doc.error.message}</p>
      </div>
    );
  if (!d) return <div className="viewer-empty"><div className="skeleton" style={{ height: 22, width: 280 }} /><div className="skeleton" style={{ height: 300, marginTop: 16 }} /></div>;

  const content = d.content ?? "";
  const lines = content.split("\n");

  return (
    <div className="viewer">
      <div className="viewer-main">
        <header className="viewer-head">
          <div className="crumbs small mono">
            <Link to={`/library?project=${d.project_id}`}>Library</Link> / {d.path}
          </div>
          <div className="viewer-title">
            <h1>{d.title}</h1>
            <StatusBadge status={d.status} error={d.error} />
          </div>
          <div className="mono small muted viewer-meta">
            <span>{fmtInt(d.line_count)} lines</span>
            <span>{fmtInt(d.token_count)} tokens</span>
            <span>{fmtInt(d.chunk_count)} chunks</span>
            <span>{fmtBytes(d.bytes)}</span>
            <span>indexed {fmtAgo(d.indexed_at)}</span>
            {d.index_params ? <span title={JSON.stringify(d.index_params)}>chunk {String(d.index_params.chunk_tokens ?? "?")} / overlap {String(d.index_params.chunk_overlap ?? "?")} tokens</span> : null}
          </div>
          {d.error ? <div className="danger small">{d.error}</div> : null}
          <div className="row viewer-tools">
            <div className="seg" role="tablist" aria-label="View">
              <button role="tab" aria-selected={view === "rendered"} className={view === "rendered" ? "active" : ""} onClick={() => { params.delete("view"); setParams(params, { replace: true }); }}>Rendered</button>
              <button role="tab" aria-selected={view === "source"} className={view === "source" ? "active" : ""} onClick={() => { params.set("view", "source"); setParams(params, { replace: true }); }}>Source</button>
            </div>
            <label className="toggle"><input type="checkbox" checked={overlay} onChange={(e) => setOverlay(e.target.checked)} /> Chunk boundaries</label>
            {highlight ? (
              <button className="btn ghost" onClick={() => { setSelected(null); params.delete("lines"); setParams(params, { replace: true }); }}>
                Clear highlight (lines {highlight[0]}–{highlight[1]})
              </button>
            ) : null}
            <span className="spacer" />
            <button className="btn ghost" onClick={() => reindex.mutate(false)} disabled={d.status === "pending" || d.status === "indexing"}>Re-index</button>
            <button className="btn ghost" title="Also re-embed chunks whose text did not change" onClick={() => reindex.mutate(true)} disabled={d.status === "pending" || d.status === "indexing"}>Full re-index</button>
            <button className="btn ghost danger-hover" onClick={() => confirm(`Delete ${d.path}?`) && del.mutate()}>Delete</button>
          </div>
          {Object.keys(d.front_matter).length ? (
            <details className="front-matter small">
              <summary className="muted">Front matter</summary>
              <table className="data-table compact">
                <tbody>{Object.entries(d.front_matter).map(([k, v]) => <tr key={k}><th>{k}</th><td className="mono">{typeof v === "string" ? v : JSON.stringify(v)}</td></tr>)}</tbody>
              </table>
            </details>
          ) : null}
        </header>

        <div className="viewer-body" ref={body}>
          {view === "rendered" ? (
            <Rendered content={content} chunks={chunks} overlay={overlay} highlight={highlight} />
          ) : (
            <Source lines={lines} chunks={chunks} overlay={overlay} highlight={highlight} />
          )}
        </div>
      </div>

      <aside className="viewer-rail">
        <div className="seg" role="tablist" aria-label="Side panel">
          <button role="tab" aria-selected={rail === "outline"} className={rail === "outline" ? "active" : ""} onClick={() => setRail("outline")}>Outline</button>
          <button role="tab" aria-selected={rail === "chunks"} className={rail === "chunks" ? "active" : ""} onClick={() => setRail("chunks")}>Chunks ({chunks.length})</button>
        </div>
        {rail === "outline" ? (
          <nav className="outline" aria-label="Outline">
            {d.outline.map((h) => (
              <button key={h.line} className="outline-item" style={{ paddingLeft: 6 + (h.level - 1) * 12 }} onClick={() => goToLine(h.line)} title={`lines ${h.line}–${h.section_end}`}>
                {h.title}
              </button>
            ))}
            {!d.outline.length ? <div className="muted small">No headings.</div> : null}
          </nav>
        ) : (
          <ChunkBrowser chunks={chunks} lines={lines} selected={selected} onSelect={(o) => setSelected(o === selected ? null : o)} status={d.status} />
        )}
      </aside>
    </div>
  );
}

const DOC_COMPONENTS = { pre: CodeBlock };

function Rendered({ content, chunks, overlay, highlight }: { content: string; chunks: ChunkSpan[]; overlay: boolean; highlight: [number, number] | null }) {
  const md = useMemo(() => blankFrontMatter(content), [content]);
  const plugins = useMemo(() => [[rehypeCodeHighlight, { detect: true }], [rehypeChunkOverlay, { chunks, show: overlay, highlight }]] as never, [chunks, overlay, highlight]);
  return (
    <div className={`md doc-md${overlay ? " with-overlay" : ""}`}>
      <ReactMarkdown remarkPlugins={[remarkGfm]} rehypePlugins={plugins} components={DOC_COMPONENTS}>{md}</ReactMarkdown>
    </div>
  );
}

function Source({ lines, chunks, overlay, highlight }: { lines: string[]; chunks: Chunk[]; overlay: boolean; highlight: [number, number] | null }) {
  return (
    <div className="src mono">
      {lines.map((l, i) => {
        const n = i + 1;
        const cover = overlay ? chunks.filter((c) => c.line_start <= n && c.line_end >= n) : [];
        const starts = overlay ? chunks.filter((c) => c.line_start === n) : [];
        const hit = highlight !== null && n >= highlight[0] && n <= highlight[1];
        return (
          <div key={n}>
            {starts.map((c) => (
              <div key={c.ordinal} className={`chunk-marker c${c.ordinal % 4}`} aria-hidden>chunk {c.ordinal} · lines {c.line_start}–{c.line_end} · {c.token_count} tokens</div>
            ))}
            <div className={`src-line${hit ? " hit" : ""}`} data-line={n} data-end={n}>
              <span className="ln">{n}</span>
              <span className="bands">{cover.map((c) => <span key={c.ordinal} className={`band c${c.ordinal % 4}`} />)}</span>
              <span className="lt">{l || " "}</span>
            </div>
          </div>
        );
      })}
    </div>
  );
}

function ChunkBrowser({ chunks, lines, selected, onSelect, status }: { chunks: Chunk[]; lines: string[]; selected: number | null; onSelect: (o: number) => void; status: Schemas["DocumentStatus"] }) {
  if (!chunks.length) return <div className="muted small">{status === "ready" ? "No chunks." : `No chunks while the document is ${status}.`}</div>;
  return (
    <ol className="chunk-list">
      {chunks.map((c) => (
        <li key={c.id} className={selected === c.ordinal ? "selected" : ""}>
          <button className="chunk-row" onClick={() => onSelect(c.ordinal)} aria-expanded={selected === c.ordinal}>
            <span className={`band c${c.ordinal % 4}`} aria-hidden />
            <span className="mono">#{c.ordinal}</span>
            <span className="chunk-heading">{c.heading_path.at(-1) ?? "(top)"}</span>
            <span className="mono muted small">{c.line_start}–{c.line_end} · {c.token_count}t</span>
          </button>
          {selected === c.ordinal ? (
            <div className="chunk-detail">
              <div className="muted small">{c.heading_path.join(" › ")}</div>
              <pre className="mono">{lines.slice(c.line_start - 1, c.line_end).join("\n")}</pre>
            </div>
          ) : null}
        </li>
      ))}
    </ol>
  );
}
