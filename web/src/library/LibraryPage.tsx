import { useQuery } from "@tanstack/react-query";
import { Link, useParams, useSearchParams } from "react-router-dom";
import { api } from "../api/client";
import { IngestProgress } from "../projects/DocumentsTab";
import { projectKeys, useDocuments, useProjects } from "../projects/queries";
import { DocTree } from "./DocTree";
import { DocumentViewer } from "./DocumentViewer";
import { RetrievalDebugger } from "./RetrievalDebugger";
import "../chat/chat.css";
import "../projects/projects.css";
import "./library.css";

export function LibraryPage() {
  const params = useParams();
  const [search, setSearch] = useSearchParams();
  const documentId = params.documentId && /^\d+$/.test(params.documentId) ? Number(params.documentId) : null;
  const projects = useProjects();
  // The document's own project, else ?project=, else the first project.
  const doc = useQuery({
    queryKey: projectKeys.document(documentId ?? 0),
    queryFn: ({ signal }) => api("get", "/api/documents/{id}", { path: { id: documentId! }, signal }),
    enabled: documentId !== null,
  });
  const asked = search.get("project");
  const projectId = doc.data?.project_id ?? (asked && /^\d+$/.test(asked) ? Number(asked) : (projects.data?.projects[0]?.id ?? null));
  const docs = useDocuments(projectId);

  return (
    <div className="library">
      <aside className="library-side">
        <h1>Library</h1>
        <select
          className="input"
          value={projectId ?? ""}
          onChange={(e) => setSearch({ project: e.target.value })}
          aria-label="Project"
        >
          {projects.data?.projects.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
        </select>
        {projectId !== null ? (
          <div className="library-links small">
            <Link to={`/library?project=${projectId}`}>Retrieval debugger</Link>
            <Link to={`/projects/${projectId}`}>Manage documents →</Link>
          </div>
        ) : null}
        {docs.data ? <IngestProgress counts={docs.data.counts} /> : null}
        <DocTree docs={docs.data?.documents ?? []} activeId={documentId} />
      </aside>
      <div className="library-main">
        {documentId !== null ? (
          <DocumentViewer key={documentId} id={documentId} />
        ) : projectId !== null ? (
          <RetrievalDebugger key={projectId} projectId={projectId} />
        ) : projects.data ? (
          <div className="viewer-empty muted">No projects yet. <Link to="/projects">Create one</Link> to add documents.</div>
        ) : null}
      </div>
    </div>
  );
}
