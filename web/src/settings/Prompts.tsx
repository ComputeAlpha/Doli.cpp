import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { api, type Schemas } from "../api/client";
import { modelLabel, useModel } from "../api/model";
import { toast } from "../components/toasts";
import { fmtAgo } from "../format";
import { diffStats, lineDiff } from "./diff";

type Version = Schemas["PromptVersion"] & { runs: number };

const NAMES: { name: string; title: string; help: string }[] = [
  { name: "persona", title: "Persona", help: "The system prompt: who Doli is and how she answers." },
  { name: "tools", title: "Tool descriptions", help: "A JSON object of tool name to description, over the built-in ones." },
  { name: "summary", title: "Summary prompt", help: "Instructions for the running summary that replaces older messages." },
];
const TOOLS = ["rag_search", "doc_outline", "doc_read", "doc_grep", "table_query", "web_search", "web_fetch"];

export const promptKey = ["prompts"] as const;

export function Prompts() {
  const qc = useQueryClient();
  const model = useModel();
  const [params, setParams] = useSearchParams();
  const list = useQuery({ queryKey: promptKey, queryFn: ({ signal }) => api("get", "/api/prompts", { signal }) });
  const all = (list.data?.prompts ?? []) as Version[];
  const name = params.get("name") ?? (all.find((p) => p.id === Number(params.get("version")))?.name ?? "persona");
  const versions = all.filter((p) => p.name === name).sort((a, b) => b.id - a.id);
  const active = versions.find((p) => p.active) ?? null;
  const [left, setLeft] = useState<number | null>(null);
  const [right, setRight] = useState<number | null>(null);
  const [editing, setEditing] = useState(false);
  const pick = Number(params.get("version")) || null;
  useEffect(() => {
    // Default comparison: the selected (or newest) version against the one before it.
    const r = versions.find((v) => v.id === pick) ?? versions[0];
    setRight(r?.id ?? null);
    setLeft(versions[versions.indexOf(r!) + 1]?.id ?? null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [name, pick, versions.length]);
  const others = [...new Set(all.map((p) => p.name))].filter((n) => !NAMES.some((x) => x.name === n));
  const setName = (n: string) => setParams({ tab: "prompts", name: n }, { replace: true });

  const activate = useMutation({
    mutationFn: (id: number) => api("post", "/api/prompts/{id}/activate", { path: { id } }),
    onSuccess: (p) => { toast(`Version #${p.id} of ${p.name} is active; new turns use it`); void qc.invalidateQueries({ queryKey: promptKey }); },
    onError: (e) => toast(e.message, "error"),
  });

  const a = versions.find((v) => v.id === left);
  const b = versions.find((v) => v.id === right);
  return (
    <div className="prompts">
      <nav className="prompt-names" aria-label="Prompts">
        {[...NAMES, ...others.map((n) => ({ name: n, title: n, help: "Not read by the server." }))].map((n) => (
          <button key={n.name} className={`prompt-name${n.name === name ? " active" : ""}`} onClick={() => setName(n.name)}>
            <strong>{n.title}</strong>
            <span className="muted small">{all.filter((p) => p.name === n.name).length} versions{all.some((p) => p.name === n.name && p.active) ? "" : " · built-in in use"}</span>
          </button>
        ))}
      </nav>
      <div className="prompt-main">
        <p className="muted small">{NAMES.find((n) => n.name === name)?.help}{" "}
          {active ? <>Version <strong>#{active.id}</strong> is active.</> : <>No version is active, so the server uses its <strong>built-in</strong> text (which the API does not expose).</>}
        </p>
        {list.isError ? <p className="danger">{list.error.message}</p> : null}
        <table className="data-table compact prompt-versions">
          <thead><tr><th>Version</th><th>Model</th><th>Note</th><th>Created</th><th className="num">Runs</th><th>Compare</th><th /></tr></thead>
          <tbody>
            {versions.map((v) => (
              <tr key={v.id} className={v.active ? "active-row" : ""}>
                <td className="mono">#{v.id} {v.active ? <span className="status-badge ok">active</span> : null}</td>
                <td className="small">{v.profile ? <span className={`tag${model && v.profile !== model.id ? " muted" : ""}`}>{modelLabel(model, v.profile)}</span> : <span className="muted">every model</span>}</td>
                <td>{v.note || <span className="muted">—</span>}</td>
                <td className="small" title={v.created_at}>{fmtAgo(v.created_at)}</td>
                <td className="num mono small">{v.runs}</td>
                <td className="small compare-picks">
                  <label><input type="radio" name="left" checked={left === v.id} onChange={() => setLeft(v.id)} aria-label={`Compare from #${v.id}`} /> from</label>
                  <label><input type="radio" name="right" checked={right === v.id} onChange={() => setRight(v.id)} aria-label={`Compare to #${v.id}`} /> to</label>
                </td>
                <td className="actions">
                  {!v.active ? <button className="btn" disabled={activate.isPending} onClick={() => activate.mutate(v.id)}>Activate</button> : null}
                </td>
              </tr>
            ))}
            {!versions.length && !list.isPending ? <tr><td colSpan={7} className="muted">No versions yet.</td></tr> : null}
          </tbody>
        </table>
        <div className="row">
          <button className="btn primary" onClick={() => setEditing(true)} disabled={editing}>New version</button>
        </div>
        {editing ? <Editor name={name} base={b ?? active ?? null} onDone={() => setEditing(false)} /> : null}
        {b ? <DiffView a={a ?? null} b={b} /> : null}
      </div>
    </div>
  );
}

function DiffView({ a, b, title }: { a: Version | null; b: Version; title?: string }) {
  const d = useMemo(() => lineDiff(a?.body ?? "", b.body), [a, b]);
  const st = diffStats(d);
  return (
    <section className="card prompt-diff" aria-label="Difference">
      <h2 className="section-title">
        {title ?? (a ? `#${a.id} → #${b.id}` : `#${b.id}`)} <span className="muted small">{a ? `+${st.added} −${st.removed} lines` : "first version"}</span>
      </h2>
      <pre className="diff">
        {d.map((l, i) => (
          <div key={i} className={`diff-line ${l.op}`}>
            <span className="ln">{l.a ?? ""}</span><span className="ln">{l.b ?? ""}</span>
            <span className="sign">{l.op === "add" ? "+" : l.op === "del" ? "−" : " "}</span>
            <span className="text">{l.text || " "}</span>
          </div>
        ))}
      </pre>
    </section>
  );
}

function Editor({ name, base, onDone }: { name: string; base: Version | null; onDone: () => void }) {
  const qc = useQueryClient();
  const starter = name === "tools" ? JSON.stringify(Object.fromEntries(TOOLS.slice(0, 1).map((t) => [t, ""])), null, 2) : "";
  const [body, setBody] = useState(base?.body ?? starter);
  const [note, setNote] = useState("");
  const [activate, setActivate] = useState(true);
  const model = useModel();
  // A version for every model (null) or for the served one only.
  const [profile, setProfile] = useState<string>(base?.profile ?? "");
  let jsonError: string | null = null;
  if (name === "tools") {
    try {
      const v = JSON.parse(body) as unknown;
      if (typeof v !== "object" || v === null || Array.isArray(v)) jsonError = "must be a JSON object";
      else {
        const bad = Object.entries(v).find(([k, x]) => typeof x !== "string" || !TOOLS.includes(k));
        if (bad) jsonError = typeof bad[1] !== "string" ? `${bad[0]}: the description must be a string` : `${bad[0]} is not a tool (${TOOLS.join(", ")})`;
      }
    } catch (e) {
      jsonError = (e as Error).message;
    }
  }
  const create = useMutation({
    mutationFn: () => api("post", "/api/prompts", { body: { name, body, note, activate, profile: profile || null } }),
    onSuccess: (p) => {
      toast(`Version #${p.id} saved${p.active ? " and active" : ""}`);
      void qc.invalidateQueries({ queryKey: promptKey });
      onDone();
    },
    onError: (e) => toast(e.message, "error"),
  });
  return (
    <form className="card prompt-editor" onSubmit={(e) => { e.preventDefault(); create.mutate(); }}>
      <h2 className="section-title">New {name} version{base ? <span className="muted small"> · from #{base.id}</span> : null}</h2>
      <textarea className="input mono" aria-label="Prompt text" rows={14} value={body} onChange={(e) => setBody(e.target.value)} />
      {jsonError ? <p className="danger small">{jsonError}</p> : null}
      {base && body !== base.body ? <DiffView a={base} b={{ ...base, body }} title={`Changes from #${base.id}`} /> : null}
      <input className="input" aria-label="Note" placeholder="What changed, and why" value={note} onChange={(e) => setNote(e.target.value)} />
      <div className="row">
        <label className="small"><input type="checkbox" checked={activate} onChange={(e) => setActivate(e.target.checked)} /> Make it active</label>
        <label className="small muted">For{" "}
          <select className="input" aria-label="Model" value={profile} onChange={(e) => setProfile(e.target.value)}>
            <option value="">every model</option>
            {model ? <option value={model.id}>{model.label} only</option> : null}
            {profile && profile !== model?.id ? <option value={profile}>{modelLabel(model, profile)} only</option> : null}
          </select>
        </label>
        <span className="spacer" />
        <button type="button" className="btn" onClick={onDone}>Cancel</button>
        <button className="btn primary" disabled={create.isPending || !!jsonError || (base !== null && body === base.body)}>{create.isPending ? "Saving…" : "Save version"}</button>
      </div>
    </form>
  );
}
