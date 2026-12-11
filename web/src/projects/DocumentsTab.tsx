import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { api, type Schemas } from "../api/client";
import { toast } from "../components/toasts";
import { fmtAgo, fmtBytes, fmtInt } from "../format";
import { projectKeys, useDocuments } from "./queries";
import { StatusBadge } from "./StatusBadge";
import { Uploader } from "./Uploader";

type Doc = Schemas["Document"];

export function IngestProgress({ counts }: { counts: { pending: number; indexing: number; ready: number; error: number } }) {
  const total = counts.pending + counts.indexing + counts.ready + counts.error;
  const active = counts.pending + counts.indexing;
  if (!total) return null;
  const pct = ((counts.ready + counts.error) / total) * 100;
  return (
    <div className="ingest" aria-label="Indexing progress">
      <div className="ingest-bar">
        <div className={`ingest-fill${active ? " spectrum-bar" : ""}`} style={{ width: `${pct}%` }} />
      </div>
      <div className="small mono">
        <span className="ok">{fmtInt(counts.ready)} ready</span>
        {counts.indexing ? <span> · {fmtInt(counts.indexing)} indexing</span> : null}
        {counts.pending ? <span className="muted"> · {fmtInt(counts.pending)} pending</span> : null}
        {counts.error ? <span className="danger"> · {fmtInt(counts.error)} failed</span> : null}
      </div>
    </div>
  );
}

export function DocumentsTab({ projectId }: { projectId: number }) {
  const docs = useDocuments(projectId);
  const qc = useQueryClient();
  const [filter, setFilter] = useState("");
  const [status, setStatus] = useState<"all" | Schemas["DocumentStatus"]>("all");
  const refresh = () => void qc.invalidateQueries({ queryKey: projectKeys.documents(projectId) });

  const reindex = useMutation({
    mutationFn: ({ id, full }: { id: number; full: boolean }) => api("post", "/api/documents/{id}/reindex", { path: { id }, body: { full } }),
    onSuccess: refresh,
    onError: (e) => toast(e.message, "error"),
  });
  const del = useMutation({
    mutationFn: (id: number) => api("delete", "/api/documents/{id}", { path: { id } }),
    onSuccess: () => {
      refresh();
      void qc.invalidateQueries({ queryKey: projectKeys.project(projectId) });
    },
    onError: (e) => toast(e.message, "error"),
  });

  const list = useMemo(() => {
    const q = filter.trim().toLowerCase();
    return (docs.data?.documents ?? []).filter(
      (d) => (status === "all" || d.status === status) && (!q || d.path.toLowerCase().includes(q) || d.title.toLowerCase().includes(q)),
    );
  }, [docs.data, filter, status]);

  const failed = (docs.data?.documents ?? []).filter((d) => d.status === "error");

  return (
    <div className="tab-body">
      <Uploader projectId={projectId} />
      {docs.data ? <IngestProgress counts={docs.data.counts} /> : null}
      <div className="row">
        <input className="input" placeholder="Filter by path or title" value={filter} onChange={(e) => setFilter(e.target.value)} aria-label="Filter documents" />
        <select className="input" value={status} onChange={(e) => setStatus(e.target.value as typeof status)} aria-label="Status">
          <option value="all">All statuses</option>
          <option value="ready">Ready</option>
          <option value="indexing">Indexing</option>
          <option value="pending">Pending</option>
          <option value="error">Failed</option>
        </select>
        <span className="spacer" />
        {failed.length ? (
          <button className="btn" onClick={() => failed.forEach((d) => reindex.mutate({ id: d.id, full: false }))}>Retry {failed.length} failed</button>
        ) : null}
      </div>
      {docs.isPending ? <div className="skeleton" style={{ height: 160 }} /> : null}
      {docs.isError ? <p className="danger">{docs.error.message}</p> : null}
      {docs.data ? (
        <table className="data-table">
          <thead>
            <tr>
              <th>Path</th><th>Title</th><th>Status</th><th className="num">Chunks</th><th className="num">Tokens</th><th className="num">Size</th><th>Indexed</th><th />
            </tr>
          </thead>
          <tbody>
            {list.map((d: Doc) => (
              <tr key={d.id}>
                <td className="mono"><Link to={`/library/${d.id}`}>{d.path}</Link></td>
                <td>{d.title}</td>
                <td><StatusBadge status={d.status} error={d.error} />{d.error ? <div className="danger small">{d.error}</div> : null}</td>
                <td className="num mono">{fmtInt(d.chunk_count)}</td>
                <td className="num mono">{fmtInt(d.token_count)}</td>
                <td className="num mono">{fmtBytes(d.bytes)}</td>
                <td className="muted small">{fmtAgo(d.indexed_at)}</td>
                <td className="actions">
                  <button className="btn ghost" title="Index again (unchanged chunks keep their embeddings)" onClick={() => reindex.mutate({ id: d.id, full: false })}>Re-index</button>
                  <button className="btn ghost danger-hover" onClick={() => confirm(`Delete ${d.path}?`) && del.mutate(d.id)} aria-label={`Delete ${d.path}`}>Delete</button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : null}
      {docs.data && !docs.data.documents.length ? <div className="empty-state muted">No documents yet: drop a folder above.</div> : null}
    </div>
  );
}
