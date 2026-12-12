import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api } from "../api/client";
import { keys } from "../api/queries";
import { toast } from "../components/toasts";
import { fmtAgo, fmtInt } from "../format";
import { useProjects } from "./queries";
import "./projects.css";

export function ProjectsPage() {
  const projects = useProjects();
  const qc = useQueryClient();
  const navigate = useNavigate();
  const [creating, setCreating] = useState(false);
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const create = useMutation({
    mutationFn: () => api("post", "/api/projects", { body: { name: name.trim(), description } }),
    onSuccess: (p) => {
      void qc.invalidateQueries({ queryKey: keys.projects });
      navigate(`/projects/${p.id}`);
    },
    onError: (e) => toast(e.message, "error"),
  });

  return (
    <section className="page">
      <div className="page-head">
        <h1>Projects</h1>
        <span className="muted">{projects.data ? `${projects.data.projects.length} projects` : ""}</span>
        <span className="spacer" />
        <button className="btn primary" onClick={() => setCreating((c) => !c)}>New project</button>
      </div>

      {creating ? (
        <form
          className="panel card new-project"
          onSubmit={(e) => {
            e.preventDefault();
            if (name.trim()) create.mutate();
          }}
        >
          <label>
            <span className="muted small">Name</span>
            <input className="input" autoFocus maxLength={200} value={name} onChange={(e) => setName(e.target.value)} aria-label="Project name" />
          </label>
          <label>
            <span className="muted small">Description</span>
            <textarea className="input" rows={2} maxLength={10000} value={description} onChange={(e) => setDescription(e.target.value)} aria-label="Project description" />
          </label>
          <div className="row">
            <button className="btn primary" type="submit" disabled={!name.trim() || create.isPending}>Create</button>
            <button className="btn ghost" type="button" onClick={() => setCreating(false)}>Cancel</button>
          </div>
        </form>
      ) : null}

      {projects.isPending ? <div className="grid cols-2">{[0, 1].map((i) => <div key={i} className="skeleton" style={{ height: 120 }} />)}</div> : null}
      {projects.isError ? <p className="danger">{projects.error.message}</p> : null}
      <div className="grid cols-2">
        {projects.data?.projects.map((p) => (
          <Link key={p.id} to={`/projects/${p.id}`} className="panel card project-card">
            <h2>{p.name}</h2>
            <p className="muted small project-desc">{p.description || "No description"}</p>
            <div className="project-counts mono small">
              <span>{fmtInt(p.document_count)} documents</span>
              <span>{fmtInt(p.table_count)} tables</span>
              <span>{fmtInt(p.chat_count)} chats</span>
            </div>
            <div className="muted small">Updated {fmtAgo(p.updated_at)}</div>
          </Link>
        ))}
      </div>
      {projects.data && !projects.data.projects.length && !creating ? (
        <div className="empty-state muted">No projects yet. A project holds Markdown documents and tables that its chats search and cite.</div>
      ) : null}
    </section>
  );
}
