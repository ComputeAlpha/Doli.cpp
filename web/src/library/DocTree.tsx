import { useMemo, useState } from "react";
import { NavLink } from "react-router-dom";
import type { Schemas } from "../api/client";

type Doc = Schemas["Document"];
interface Folder { name: string; path: string; folders: Map<string, Folder>; docs: Doc[] }

function build(docs: Doc[]): Folder {
  const root: Folder = { name: "", path: "", folders: new Map(), docs: [] };
  for (const d of docs) {
    const parts = d.path.split("/");
    let f = root;
    for (const p of parts.slice(0, -1)) {
      let next = f.folders.get(p);
      if (!next) {
        next = { name: p, path: f.path ? `${f.path}/${p}` : p, folders: new Map(), docs: [] };
        f.folders.set(p, next);
      }
      f = next;
    }
    f.docs.push(d);
  }
  return root;
}

const DOT: Record<string, string> = { ready: "ok", indexing: "warn", pending: "", error: "bad" };

export function DocTree({ docs, activeId }: { docs: Doc[]; activeId: number | null }) {
  const [q, setQ] = useState("");
  const [closed, setClosed] = useState<Set<string>>(new Set());
  const filtered = useMemo(() => {
    const s = q.trim().toLowerCase();
    return s ? docs.filter((d) => d.path.toLowerCase().includes(s) || d.title.toLowerCase().includes(s)) : docs;
  }, [docs, q]);
  const tree = useMemo(() => build(filtered), [filtered]);
  const toggle = (p: string) => setClosed((c) => { const n = new Set(c); if (n.has(p)) n.delete(p); else n.add(p); return n; });

  function render(f: Folder, depth: number) {
    return (
      <>
        {[...f.folders.values()].sort((a, b) => a.name.localeCompare(b.name)).map((sub) => (
          <div key={sub.path}>
            <button className="tree-folder" style={{ paddingLeft: 6 + depth * 12 }} onClick={() => toggle(sub.path)} aria-expanded={!closed.has(sub.path)}>
              <span className="chev">{closed.has(sub.path) ? "▸" : "▾"}</span> {sub.name}
            </button>
            {!closed.has(sub.path) || q ? render(sub, depth + 1) : null}
          </div>
        ))}
        {f.docs.map((d) => (
          <NavLink key={d.id} to={`/library/${d.id}`} className={() => `tree-doc${d.id === activeId ? " active" : ""}`} style={{ paddingLeft: 18 + depth * 12 }} title={d.title}>
            <span className={`dot ${DOT[d.status] ?? ""}`} aria-hidden />
            <span className="tree-name">{d.path.split("/").pop()}</span>
          </NavLink>
        ))}
      </>
    );
  }

  return (
    <div className="doc-tree">
      <input className="input" placeholder="Filter documents" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Filter documents" />
      <nav aria-label="Documents" className="tree-items">{render(tree, 0)}</nav>
      {!docs.length ? <div className="muted small empty">No documents in this project.</div> : null}
    </div>
  );
}
