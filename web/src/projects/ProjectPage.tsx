import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router-dom";
import { api, ApiError } from "../api/client";
import { keys } from "../api/queries";
import { toast } from "../components/toasts";
import { fmtAgo, fmtInt } from "../format";
import { DocumentsTab } from "./DocumentsTab";
import { projectKeys, useProject } from "./queries";
import { TablesTab } from "./TablesTab";
import "./projects.css";

const TABS = [
  ["documents", "Documents"],
  ["tables", "Tables"],
  ["settings", "Settings"],
] as const;

export function ProjectPage() {
  const id = Number(useParams().projectId);
  const [params, setParams] = useSearchParams();
  const tab = params.get("tab") ?? "documents";
  const project = useProject(id);

  if (project.isError)
    return (
      <section className="page">
        <p className="danger">{project.error instanceof ApiError && project.error.status === 404 ? "This project no longer exists." : project.error.message}</p>
        <Link to="/projects">← Projects</Link>
      </section>
    );
  const p = project.data;
  return (
    <section className="page wide">
      <div className="crumbs small"><Link to="/projects">Projects</Link> /</div>
      <div className="page-head">
        <h1>{p?.name ?? "…"}</h1>
        {p ? (
          <span className="mono small muted">
            {fmtInt(p.document_count)} documents · {fmtInt(p.table_count)} tables · {fmtInt(p.chat_count)} chats · updated {fmtAgo(p.updated_at)}
          </span>
        ) : null}
        <span className="spacer" />
        <Link className="btn" to={`/library?project=${id}`}>Retrieval debugger</Link>
        <Link className="btn primary" to={`/chat?new=1&project=${id}`}>New chat</Link>
      </div>
      {p?.description ? <p className="muted project-description">{p.description}</p> : null}
      <div className="tabs" role="tablist">
        {TABS.map(([k, label]) => (
          <button key={k} role="tab" aria-selected={tab === k} className={`tab${tab === k ? " active" : ""}`} onClick={() => setParams({ tab: k }, { replace: true })}>
            {label}
          </button>
        ))}
      </div>
      {tab === "documents" ? <DocumentsTab projectId={id} /> : null}
      {tab === "tables" ? <TablesTab projectId={id} /> : null}
      {tab === "settings" && p ? <ProjectSettings id={id} name={p.name} description={p.description} /> : null}
    </section>
  );
}

function ProjectSettings({ id, name: initialName, description: initialDescription }: { id: number; name: string; description: string }) {
  const qc = useQueryClient();
  const navigate = useNavigate();
  const [name, setName] = useState(initialName);
  const [description, setDescription] = useState(initialDescription);
  useEffect(() => { setName(initialName); setDescription(initialDescription); }, [initialName, initialDescription]);
  const save = useMutation({
    mutationFn: () => api("patch", "/api/projects/{id}", { path: { id }, body: { name: name.trim(), description } }),
    onSuccess: (p) => {
      qc.setQueryData(projectKeys.project(id), p);
      void qc.invalidateQueries({ queryKey: keys.projects });
      toast("Saved");
    },
    onError: (e) => toast(e.message, "error"),
  });
  const del = useMutation({
    mutationFn: () => api("delete", "/api/projects/{id}", { path: { id } }),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: keys.projects });
      void qc.invalidateQueries({ queryKey: ["chats"] });
      navigate("/projects");
    },
    onError: (e) => toast(e instanceof ApiError && e.status === 409 ? "A chat in this project is generating; stop it first." : e.message, "error"),
  });
  return (
    <div className="tab-body settings-form">
      <label>
        <span className="muted small">Name</span>
        <input className="input" maxLength={200} value={name} onChange={(e) => setName(e.target.value)} aria-label="Project name" />
      </label>
      <label>
        <span className="muted small">Description</span>
        <textarea className="input" rows={3} maxLength={10000} value={description} onChange={(e) => setDescription(e.target.value)} aria-label="Project description" />
      </label>
      <div className="row">
        <button className="btn primary" disabled={!name.trim() || save.isPending || (name === initialName && description === initialDescription)} onClick={() => save.mutate()}>Save</button>
      </div>
      <div className="danger-zone panel">
        <h3>Delete project</h3>
        <p className="muted small">Deletes the project with its chats, documents and tables. This cannot be undone.</p>
        <button className="btn danger" onClick={() => confirm(`Delete the project "${initialName}" with all its chats (and their runs), documents and tables?`) && del.mutate()}>Delete project</button>
      </div>
    </div>
  );
}
