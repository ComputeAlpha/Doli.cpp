import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { NavLink } from "react-router-dom";
import { api, type Schemas } from "../api/client";
import { useStreams } from "./streams";

type Chat = Schemas["Chat"];

export const chatListKey = (filter: string, limit: number) => ["chats", filter, limit] as const;

function group(updated: string, now: Date): string {
  const d = new Date(updated);
  const day = (x: Date) => new Date(x.getFullYear(), x.getMonth(), x.getDate()).getTime();
  const diff = (day(now) - day(d)) / 86_400_000;
  if (diff <= 0) return "Today";
  if (diff === 1) return "Yesterday";
  if (diff < 7) return "This week";
  return "Earlier";
}

export function chatTitle(c: Pick<Chat, "title" | "id">): string {
  return c.title.trim() || `Chat ${c.id}`;
}

interface Props {
  projects: Schemas["Project"][];
  onNew: (projectId: number | null) => void;
}

export function ChatList({ projects, onNew }: Props) {
  const [filter, setFilter] = useState("all"); // all | adhoc | <project id>
  const [limit, setLimit] = useState(50);
  const [query, setQuery] = useState("");
  const live = useStreams((s) => s.live);
  const projectId = /^\d+$/.test(filter) ? Number(filter) : undefined;
  const chats = useQuery({
    queryKey: chatListKey(filter, limit),
    queryFn: ({ signal }) => api("get", "/api/chats", { query: { limit, ...(projectId !== undefined ? { project_id: projectId } : {}) }, signal }),
    refetchInterval: 15_000,
  });
  const names = new Map(projects.map((p) => [p.id, p.name]));
  const now = new Date();
  const q = query.trim().toLowerCase();
  const list = (chats.data?.chats ?? [])
    .filter((c) => (filter === "adhoc" ? c.project_id === null : true))
    .filter((c) => !q || chatTitle(c).toLowerCase().includes(q));
  const groups: [string, Chat[]][] = [];
  for (const c of list) {
    const g = group(c.updated_at, now);
    const last = groups.at(-1);
    if (last && last[0] === g) last[1].push(c);
    else groups.push([g, [c]]);
  }

  return (
    <div className="chat-list">
      <div className="chat-list-head">
        <button className="btn primary" onClick={() => onNew(projectId ?? null)}>New chat{projectId !== undefined ? ` in ${names.get(projectId) ?? "project"}` : ""}</button>
        <select className="input" value={filter} onChange={(e) => { setFilter(e.target.value); setLimit(50); }} aria-label="Show chats">
          <option value="all">All chats</option>
          <option value="adhoc">Ad hoc</option>
          {projects.map((p) => <option key={p.id} value={String(p.id)}>{p.name}</option>)}
        </select>
        <input className="input" placeholder="Filter by title" value={query} onChange={(e) => setQuery(e.target.value)} aria-label="Filter chats by title" />
      </div>
      <nav className="chat-items" aria-label="Chats">
        {chats.isPending ? [0, 1, 2, 3].map((i) => <div key={i} className="skeleton" style={{ height: 30, margin: "6px 0" }} />) : null}
        {chats.isError ? <div className="danger small">{chats.error.message}</div> : null}
        {groups.map(([g, items]) => (
          <div key={g}>
            <h3 className="chat-group">{g}</h3>
            {items.map((c) => (
              <NavLink key={c.id} to={`/chat/${c.id}`} className={({ isActive }) => `chat-item${isActive ? " active" : ""}`}>
                <span className="chat-item-title">{chatTitle(c)}</span>
                <span className="chat-item-meta">
                  {live[c.id]?.turn.status === "streaming" ? <span className="spectrum-bar chat-item-busy" aria-label="generating" /> : null}
                  {c.project_id !== null ? <span className="tag">{names.get(c.project_id) ?? `project ${c.project_id}`}</span> : null}
                </span>
              </NavLink>
            ))}
          </div>
        ))}
        {chats.data && !list.length ? <div className="muted small empty">No chats yet.</div> : null}
        {chats.data && chats.data.total > chats.data.chats.length ? (
          <button className="btn small-btn" onClick={() => setLimit((l) => Math.min(l + 50, 500))}>Load more ({chats.data.total - chats.data.chats.length})</button>
        ) : null}
      </nav>
    </div>
  );
}
