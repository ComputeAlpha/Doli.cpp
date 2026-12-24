import { useInfiniteQuery } from "@tanstack/react-query";
import { Link, useNavigate, useParams, useSearchParams } from "react-router-dom";
import { api, type Schemas } from "../api/client";
import { shortLabel, modelLabel, useModel } from "../api/model";
import { fmtAgo, fmtInt, fmtMs } from "../format";
import { RunDetail } from "./RunDetail";
import "../chat/chat.css";
import "./runs.css";

const PAGE = 50;
const KINDS = ["", "chat", "replay", "eval", "summary"] as const;

export const runKeys = {
  list: (kind: string, chat: string, model = "", source = "", session = "") => ["runs", "list", kind, chat, model, source, session] as const,
  run: (id: number) => ["runs", id] as const,
};

export function RunsPage() {
  const { runId } = useParams();
  return runId ? <RunDetail id={Number(runId)} /> : <RunList />;
}

function RunList() {
  const [params, setParams] = useSearchParams();
  const navigate = useNavigate();
  const kind = params.get("kind") ?? "";
  const chat = params.get("chat") ?? "";
  const modelFilter = params.get("model") ?? "";
  const source = params.get("source") ?? "";
  const session = params.get("session") ?? "";
  const model = useModel();
  const runs = useInfiniteQuery({
    queryKey: runKeys.list(kind, chat, modelFilter, source, session),
    initialPageParam: 0,
    queryFn: ({ pageParam, signal }) =>
      api("get", "/api/runs", {
        query: {
          limit: PAGE, offset: pageParam,
          ...(kind ? { kind: kind as Schemas["RunKind"] } : {}),
          ...(chat ? { chat_id: Number(chat) } : {}),
          ...(modelFilter ? { model_id: modelFilter } : {}),
          ...(source ? { source: source as "web" | "api" } : {}),
          ...(session ? { session_of: Number(session) } : {}),
        },
        signal,
      }),
    getNextPageParam: (last, all) => (last.runs.length < PAGE ? undefined : all.length * PAGE),
    refetchInterval: 10_000,
  });
  const rows = runs.data?.pages.flatMap((p) => p.runs) ?? [];
  const filtered = Boolean(kind || chat || modelFilter || source || session);
  const profiles = model?.profiles ?? [];
  const set = (k: string, v: string) => {
    const p = new URLSearchParams(params);
    if (v) p.set(k, v);
    else p.delete(k);
    setParams(p, { replace: true });
  };

  return (
    <section className="page wide">
      <div className="page-head">
        <h1>Runs</h1>
        <span className="muted small">Every generation the engine ran: chat turns, replays, evaluation cases and summaries.</span>
      </div>
      <div className="row run-filters">
        <label className="small muted">
          Kind{" "}
          <select className="input" aria-label="Kind" value={kind} onChange={(e) => set("kind", e.target.value)}>
            {KINDS.map((k) => <option key={k} value={k}>{k || "all"}</option>)}
          </select>
        </label>
        <label className="small muted">
          Chat{" "}
          <input className="input" aria-label="Chat id" inputMode="numeric" placeholder="any" value={chat} style={{ width: 80 }}
            onChange={(e) => set("chat", e.target.value.replace(/\D/g, ""))} />
        </label>
        <label className="small muted">
          Model{" "}
          <select className="input" aria-label="Model" value={modelFilter} onChange={(e) => set("model", e.target.value)}>
            <option value="">all</option>
            {profiles.map((p) => <option key={p.id} value={p.id}>{p.label}{p.id === model?.id ? " (served)" : ""}</option>)}
          </select>
        </label>
        <label className="small muted">
          Source{" "}
          <select className="input" aria-label="Source" value={source} onChange={(e) => set("source", e.target.value)}>
            <option value="">all</option>
            <option value="web">Doli</option>
            <option value="api">Agents (API)</option>
          </select>
        </label>
        {session ? (
          <span className="small">
            Agent session <span className="mono">#{session}</span>{" "}
            <button className="linkish small" aria-label="Show all sessions" onClick={() => set("session", "")}>×</button>
          </span>
        ) : null}
        {filtered ? <button className="linkish small" onClick={() => setParams({}, { replace: true })}>Clear</button> : null}
      </div>
      {runs.isError ? <p className="danger">{runs.error.message}</p> : null}
      <table className="data-table runs-table">
        <thead>
          <tr>
            <th className="num">Run</th><th>When</th><th>Kind</th><th>Model</th><th>Chat / session</th><th>Mode</th><th>Effort</th><th>Stop</th>
            <th className="num">Prompt</th><th className="num">Output</th><th className="num">Reused</th><th className="num">TTFT</th><th className="num">tok/s</th><th className="num">Frames</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.id} className="clickable" onClick={(e) => { if (!(e.target as HTMLElement).closest("a")) void navigate(`/runs/${r.id}`); }}>
              <td className="num mono"><Link to={`/runs/${r.id}`}>#{r.id}</Link></td>
              <td className="small" title={r.created_at}>{fmtAgo(r.created_at)}</td>
              <td><span className="status-badge">{r.kind}</span>{r.replay_of !== null ? <span className="small muted"> of <Link to={`/runs/${r.replay_of}`}>#{r.replay_of}</Link></span> : null}</td>
              <td className="small" title={modelLabel(model, r.model_id)}>
                <span className={model && r.model_id && r.model_id !== model.id ? "muted" : ""}>{shortLabel(model, r.model_id)}</span>
                {r.source === "api" ? <span className="status-badge" title="OpenAI-compatible API"> api</span> : null}
              </td>
              <td className="mono small">
                {r.chat_id !== null ? <Link to={`/chat/${r.chat_id}`}>{r.chat_id}</Link>
                  : r.session_of !== null ? (
                    <Link to={`/runs?source=api&session=${r.session_of}`} title="Show this agent session's requests">
                      #{r.session_of}{r.round ? <span className="muted"> · r{r.round}</span> : null}
                    </Link>
                  ) : "—"}
              </td>
              <td className="mono small">{r.context_mode ?? "—"}</td>
              <td className="mono small">{r.reasoning_effort ?? "—"}</td>
              <td className="small"><StopReason r={r.stop_reason} error={r.error} /></td>
              <td className="num mono small">{fmtInt(r.prompt_tokens)}</td>
              <td className="num mono small" title={r.reasoning_tokens ? `${fmtInt(r.reasoning_tokens)} of them reasoning` : undefined}>
                {fmtInt(r.output_tokens)}{r.reasoning_tokens ? <span className="muted"> ({fmtInt(r.reasoning_tokens)} r)</span> : null}
              </td>
              <td className="num mono small">{r.reused_tokens ? fmtInt(r.reused_tokens) : "—"}</td>
              <td className="num mono small">{fmtMs(r.ttft_ms)}</td>
              <td className="num mono small">{r.decode_tps === null ? "—" : r.decode_tps.toFixed(1)}</td>
              <td className="num mono small">{r.frame_count === null ? <span className="muted" title="no trace file">—</span> : fmtInt(r.frame_count)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {runs.isPending ? <div className="skeleton" style={{ height: 120 }} /> : null}
      {!runs.isPending && !rows.length ? <p className="muted">No runs{filtered ? " match these filters" : " yet"}.</p> : null}
      {runs.hasNextPage ? (
        <button className="btn" disabled={runs.isFetchingNextPage} onClick={() => void runs.fetchNextPage()}>
          {runs.isFetchingNextPage ? "Loading…" : "Load more"}
        </button>
      ) : null}
    </section>
  );
}

export function StopReason({ r, error }: { r: string | null; error: string | null }) {
  if (error) return <span className="danger" title={error}>error</span>;
  const cls = r === "stop" ? "ok" : r === "cancelled" ? "warn" : r === "length" ? "warn" : "";
  return <span className={cls}>{r ?? "—"}</span>;
}
