import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Fragment, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { api, ApiError } from "../api/client";
import { toast } from "../components/toasts";
import { fmtInt } from "../format";
import { projectKeys } from "./queries";

export function TablesTab({ projectId }: { projectId: number }) {
  const qc = useQueryClient();
  const tables = useQuery({
    queryKey: projectKeys.tables(projectId),
    queryFn: ({ signal }) => api("get", "/api/projects/{id}/tables", { path: { id: projectId }, signal }),
  });
  const [open, setOpen] = useState<string | null>(null);
  const [replace, setReplace] = useState(false);
  const picker = useRef<HTMLInputElement>(null);
  const refresh = () => {
    void qc.invalidateQueries({ queryKey: projectKeys.tables(projectId) });
    void qc.invalidateQueries({ queryKey: projectKeys.project(projectId) });
  };

  const upload = useMutation({
    mutationFn: (files: File[]) => {
      const form = new FormData();
      if (replace) form.set("replace", "true");
      for (const f of files) form.append("file", f, f.name);
      return api("post", "/api/projects/{id}/tables", { path: { id: projectId }, form });
    },
    onSuccess: (r) => {
      toast(`Imported ${r.tables.map((t) => t.name).join(", ")}`);
      refresh();
    },
    onError: (e) => toast(e instanceof ApiError && e.status === 409 ? `${e.message}. Tick “Replace existing” to overwrite it.` : e.message, "error"),
  });
  const del = useMutation({
    mutationFn: (name: string) => api("delete", "/api/projects/{id}/tables/{name}", { path: { id: projectId, name } }),
    onSuccess: refresh,
    onError: (e) => toast(e.message, "error"),
  });

  return (
    <div className="tab-body">
      <div className="row">
        <button className="btn primary" onClick={() => picker.current?.click()} disabled={upload.isPending}>Import CSV</button>
        <label className="toggle"><input type="checkbox" checked={replace} onChange={(e) => setReplace(e.target.checked)} /> Replace existing</label>
        <span className="muted small">Markdown tables in documents become tables on their own when indexed. The model reads them with <span className="mono">table_query</span>.</span>
        <input ref={picker} type="file" accept=".csv,text/csv" multiple hidden aria-label="Choose CSV files" onChange={(e) => { if (e.target.files?.length) upload.mutate([...e.target.files]); e.target.value = ""; }} />
      </div>
      {tables.data && !tables.data.sandbox ? <div className="warn small">The read-only SQL sandbox is not available, so the model cannot query tables right now.</div> : null}
      {tables.isPending ? <div className="skeleton" style={{ height: 120 }} /> : null}
      {tables.data ? (
        <table className="data-table">
          <thead><tr><th>Name</th><th>Source</th><th className="num">Rows</th><th>Columns</th><th /></tr></thead>
          <tbody>
            {tables.data.tables.map((t) => (
              <Fragment key={t.id}>
                <tr>
                  <td className="mono"><button className="linkish" onClick={() => setOpen(open === t.name ? null : t.name)} aria-expanded={open === t.name}>{t.name}</button></td>
                  <td className="small">
                    <span className="tag muted">{t.source}</span>{" "}
                    {t.document_id ? <Link to={`/library/${t.document_id}?lines=${t.source_name.split(":")[1] ?? ""}`}>{t.source_name}</Link> : t.source_name}
                  </td>
                  <td className="num mono">{fmtInt(t.row_count)}</td>
                  <td className="mono small muted">{t.columns.map((c) => `${c.name} ${c.type}`).join(", ")}</td>
                  <td className="actions">
                    {t.source === "csv" ? <button className="btn ghost danger-hover" onClick={() => confirm(`Delete table ${t.name}?`) && del.mutate(t.name)}>Delete</button> : null}
                  </td>
                </tr>
                {open === t.name ? (
                  <tr className="preview-row"><td colSpan={5}><TablePreview projectId={projectId} name={t.name} /></td></tr>
                ) : null}
              </Fragment>
            ))}
          </tbody>
        </table>
      ) : null}
      {tables.data && !tables.data.tables.length ? <div className="empty-state muted">No tables yet.</div> : null}
    </div>
  );
}

function TablePreview({ projectId, name }: { projectId: number; name: string }) {
  const t = useQuery({
    queryKey: projectKeys.table(projectId, name),
    queryFn: ({ signal }) => api("get", "/api/projects/{id}/tables/{name}", { path: { id: projectId, name }, signal }),
  });
  if (t.isPending) return <div className="skeleton" style={{ height: 60 }} />;
  if (t.isError) return <div className="danger">{t.error.message}</div>;
  return (
    <div className="table-preview">
      <table className="data-table compact">
        <thead><tr>{t.data.columns.map((c) => <th key={c.name} title={`${c.source_name} (${c.type})`}>{c.name}</th>)}</tr></thead>
        <tbody>
          {t.data.preview.map((r, i) => (
            <tr key={i}>{r.map((v, j) => <td key={j} className={v === null ? "muted" : ""}>{v ?? "NULL"}</td>)}</tr>
          ))}
        </tbody>
      </table>
      <div className="muted small">{t.data.row_count > t.data.preview.length ? `First ${t.data.preview.length} of ${fmtInt(t.data.row_count)} rows` : `${t.data.row_count} rows`}</div>
    </div>
  );
}
