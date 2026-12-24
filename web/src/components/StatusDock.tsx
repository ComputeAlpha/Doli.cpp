import { useQuery } from "@tanstack/react-query";
import { api, type Schemas } from "../api/client";
import { keys, useHealth } from "../api/queries";
import { useLive, useLiveStore } from "../stores/live";

type EngineState = Schemas["EngineStatus"]["state"];

function engineDot(state: EngineState | undefined, enabled: boolean | undefined): string {
  if (!enabled || state === undefined) return "";
  if (state === "ready") return "ok";
  if (state === "starting" || state === "backoff" || state === "stopping") return "warn";
  return "bad";
}

/** Bottom of the sidebar: database, engines, live TPS and context mode. */
export function StatusDock() {
  useLive();
  const health = useHealth();
  const stats = useLiveStore((s) => s.stats);
  const conn = useLiveStore((s) => s.conn);
  const h = health.data;
  const llm = h?.engines.llm;
  const aux = h?.engines.aux;
  const unreachable = health.isError;
  const starting = (s: EngineState | undefined) => s === "starting" || s === "backoff";
  // The served model and the drafter's verdict, from /api/system (shared with the System screen).
  const sys = useQuery({
    queryKey: keys.system,
    queryFn: ({ signal }) => api("get", "/api/system", { signal }),
    refetchInterval: 30_000,
    staleTime: 10_000,
    select: (x) => ({ model: x.model, drafter: (x.llm as Record<string, unknown> | null | undefined)?.drafter_stats as { acceptance?: number; pays?: boolean } | undefined }),
  });
  const model = sys.data?.model;
  const ds = sys.data?.drafter;

  return (
    <div className="status-dock" aria-label="System status">
      <div className="status-row">
        <span className="muted">Model</span>
        <span className="mono" title={model ? `${model.label} (${model.id})` : undefined} data-testid="served-model">{model?.label ?? "—"}</span>
      </div>
      <Row label="Server" dot={unreachable ? "bad" : h ? "ok" : ""} value={unreachable ? "unreachable" : (h?.server.version ?? "…")} />
      <Row label="Database" dot={h ? (h.database.ok ? "ok" : "bad") : ""} value={h ? (h.database.ok ? "ok" : "down") : "…"} />
      <Row label="LLM" dot={engineDot(llm?.state, llm?.enabled)} value={llm ? llm.state : "…"} processing={starting(llm?.state)} />
      <Row label="Aux" dot={engineDot(aux?.state, aux?.enabled)} value={aux ? aux.state : "…"} processing={starting(aux?.state)} />
      <div className="status-row">
        <span className="muted">TPS</span>
        <span className="mono" title={`live feed: ${conn}`}>{stats?.tps !== undefined ? stats.tps.toFixed(1) : "—"}</span>
      </div>
      {ds ? (
        <Row label="Drafter" dot={ds.pays === false ? "warn" : "ok"}
          value={typeof ds.acceptance === "number" ? `${Math.round(ds.acceptance * 100)} %${ds.pays === false ? " · off?" : ""}` : "on"} />
      ) : null}
      <div className="status-row">
        <span className="muted">Mode</span>
        <span className="mono">{llm?.hello && typeof llm.hello === "object" && "mode" in llm.hello ? String(llm.hello.mode) : "—"}</span>
      </div>
    </div>
  );
}

function Row({ label, dot, value, processing }: { label: string; dot: string; value: string; processing?: boolean | undefined }) {
  return (
    <div className="status-row">
      <span className="status-label">
        <span className={`dot ${dot}`} aria-hidden />
        <span className="muted">{label}</span>
      </span>
      <span className="mono">{value}</span>
      {processing ? <div className="spectrum-bar status-progress" role="progressbar" aria-label={`${label} starting`} /> : null}
    </div>
  );
}
