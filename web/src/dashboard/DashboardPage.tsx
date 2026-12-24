import { useQuery } from "@tanstack/react-query";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { api, type Schemas } from "../api/client";
import { shapeOf, shapeOfVersion, shortLabel } from "../api/model";
import { useSystem } from "../api/queries";
import { useProjects } from "../projects/queries";
import { useLive, useLiveStore } from "../stores/live";
import { isPlan, type Plan } from "../system/plan";
import { fetchRunFrames } from "../telemetry/fetchFrames";
import type { Frames } from "../telemetry/frames";
import { ExpertGraphPanel } from "./ExpertGraphPanel";
import { LiveWindow } from "./liveBuffer";
import { LoopPanel } from "./LoopPanel";
import { MemoryPanel } from "./MemoryPanel";
import { QsaPanel, TiersPanel } from "./Qwen4Panels";
import { RoutingGridPanel } from "./RoutingGridPanel";
import { ThroughputPanel } from "./ThroughputPanel";
import { TimelinePanel } from "./TimelinePanel";
import "../runs/runs.css";
import "../system/system.css";
import "./dashboard.css";

export type Source = { kind: "live" } | { kind: "run"; id: number };
/** Filters for /api/analytics/* (the RunFilter parameters). */
export type Scope = { kind?: string; project_id?: number; chat_id?: number; run_id?: number; limit?: number };
export interface PlanInfo { head: "core" | "edge"; coreColor: string; edgeColor: string }

const DEVICE_COLORS = ["#00e5ff", "#00ff9c"];

export function DashboardPage() {
  const [params, setParams] = useSearchParams();
  const runId = Number(params.get("run")) || null;
  const projectId = Number(params.get("project")) || null;
  const source: Source = useMemo(() => (runId ? { kind: "run", id: runId } : { kind: "live" }), [runId]);
  const scope: Scope = useMemo(() => ({
    kind: "chat",
    ...(projectId ? { project_id: projectId } : {}),
    ...(runId ? { run_id: runId, kind: "" } : {}),
  }), [projectId, runId]);
  const set = (k: string, v: string | null) => {
    const p = new URLSearchParams(params);
    if (v) p.set(k, v); else p.delete(k);
    setParams(p, { replace: true });
  };

  const sys = useSystem();
  const model = sys.data?.model;
  const llm = (sys.data?.llm ?? null) as Record<string, unknown> | null;
  const plan = llm && isPlan(llm.plan) ? (llm.plan as Plan) : null;
  const planInfo: PlanInfo = {
    head: plan?.head ?? "edge",
    coreColor: DEVICE_COLORS[(plan?.core.index ?? 0) % 2]!,
    edgeColor: DEVICE_COLORS[(plan?.edge.index ?? 1) % 2]!,
  };
  const liveDevices = useLiveStore((s) => s.stats?.devices);
  const devices = liveDevices?.length ? liveDevices : sys.data?.devices ?? [];
  const conn = useLiveStore((s) => s.conn);
  const tps = useLiveStore((s) => s.stats?.tps ?? 0);

  // Live frames: a rolling window, re-published to React at most 5 times a second.
  const win = useRef(new LiveWindow());
  const [liveFrames, setLiveFrames] = useState<Frames | null>(null);
  const [sampling, setSampling] = useState(1);
  const onFrame = useCallback((f: Schemas["LiveFrame"]) => win.current.push(f), []);
  useLive(onFrame);
  useEffect(() => {
    if (source.kind !== "live") return;
    let seen = -1;
    const t = setInterval(() => {
      if (win.current.version === seen) return;
      seen = win.current.version;
      setLiveFrames(win.current.frames());
      setSampling(win.current.sampling());
    }, 200);
    return () => clearInterval(t);
  }, [source.kind]);

  // A stored run's frames.
  const runFrames = useQuery({
    queryKey: ["dashboard", "frames", runId],
    queryFn: ({ signal }) => fetchRunFrames(runId!, { signal }),
    enabled: !!runId,
    staleTime: Infinity,
  });
  const frames = source.kind === "live" ? liveFrames : runFrames.data?.frames ?? null;

  const runs = useQuery({
    queryKey: ["runs", "dashboard-picker"],
    queryFn: ({ signal }) => api("get", "/api/runs", { query: { limit: 50 }, signal }),
  });
  // The served model's shape; a stored run of another model draws in its frames' shape.
  const served = shapeOf(model);
  // An empty window says nothing about the model (it reports version 1), so only frames count.
  const shape = frames && frames.count > 0 && frames.version !== served.version ? shapeOfVersion(frames.version) : served;
  const projects = useProjects();
  const [fps, setFps] = useState(0);

  return (
    <section className="page wide dashboard">
      <div className="page-head">
        <h1>Dashboard</h1>
        <label className="small muted">Source{" "}
          <select className="input" aria-label="Source" value={runId ?? ""} onChange={(e) => set("run", e.target.value || null)}>
            <option value="">Live</option>
            {(runs.data?.runs ?? []).filter((r) => r.frame_count).map((r) => (
              <option key={r.id} value={r.id}>Run #{r.id} · {r.kind} · {r.frame_count} tokens{r.model_id && model && r.model_id !== model.id ? ` · ${shortLabel(model, r.model_id)}` : ""}</option>
            ))}
            {runId && !(runs.data?.runs ?? []).some((r) => r.id === runId) ? <option value={runId}>Run #{runId}</option> : null}
          </select>
        </label>
        <label className="small muted">History of{" "}
          <select className="input" aria-label="History scope" value={projectId ?? ""} disabled={!!runId} onChange={(e) => set("project", e.target.value || null)}>
            <option value="">all chats</option>
            {(projects.data?.projects ?? []).map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
          </select>
        </label>
        <span className="spacer" />
        <span className="small mono muted dash-status" aria-live="polite">
          {source.kind === "live" ? (
            <>
              <span className={`conn-dot ${conn}`} /> {conn === "open" ? "live" : conn}
              {" · "}{tps.toFixed(1)} tok/s
              {sampling > 1.05 ? ` · showing 1 in ${sampling.toFixed(1)} tokens` : ""}
            </>
          ) : (
            <><Link to={`/runs/${source.id}`}>run #{source.id}</Link>{runFrames.isPending ? " · loading frames…" : runFrames.data?.noTrace ? " · no trace" : ` · ${frames?.count ?? 0} tokens`}</>
          )}
          {" · "}<span title="frames drawn per second by the routing grid" data-testid="grid-fps">{fps} fps</span>
        </span>
      </div>
      {runFrames.isError ? <p className="danger small">{runFrames.error.message}</p> : null}
      <RoutingGridPanel source={source} frames={frames} scope={scope} shape={shape} onFps={setFps} />
      <TimelinePanel frames={frames} plan={planInfo} live={source.kind === "live"} />
      {shape.loop ? (
        <div className="dash-two">
          <LoopPanel frames={frames} scope={scope} live={source.kind === "live"} />
          <ExpertGraphPanel scope={scope} shape={shape} />
        </div>
      ) : (
        <>
          <div className="dash-two">
            <TiersPanel frames={frames} scope={scope} live={source.kind === "live"} />
            <QsaPanel frames={frames} scope={scope} live={source.kind === "live"} />
          </div>
          <ExpertGraphPanel scope={scope} shape={shape} />
        </>
      )}
      <div className="dash-two">
        <ThroughputPanel scope={scope} modelId={model?.id} />
        <MemoryPanel plan={plan} devices={devices} maxCtx={typeof llm?.max_ctx === "number" ? llm.max_ctx : null} frames={frames} live={source.kind === "live"} />
      </div>
    </section>
  );
}
