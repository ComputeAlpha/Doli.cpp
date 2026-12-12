import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { api, type Schemas } from "../api/client";
import { keys, useSystem } from "../api/queries";
import { Sparkline } from "../components/Sparkline";
import { toast } from "../components/toasts";
import { fmtAgo, fmtBytes, fmtInt, fmtMs } from "../format";
import { useLive, useLiveStore } from "../stores/live";
import { deviceSegments, isPlan, layerMap, type Plan, type PlanDevice } from "./plan";
import "./system.css";

type Device = Schemas["Device"];
type Engine = Schemas["EngineStatus"];
type Mode = Schemas["ContextMode"];
const MODES: Mode[] = ["32k", "64k", "128k"];
const HISTORY = 90;

function fmtUptime(s: number) {
  const d = Math.floor(s / 86400), h = Math.floor((s % 86400) / 3600), m = Math.floor((s % 3600) / 60);
  return d ? `${d} d ${h} h` : h ? `${h} h ${m} min` : m ? `${m} min` : `${Math.round(s)} s`;
}

/** Live device readings (from /api/live, else /api/system) with a short history per card. */
function useDevices(fallback: Device[] | undefined) {
  useLive();
  const live = useLiveStore((s) => s.stats?.devices);
  const devices = live?.length ? live : fallback ?? [];
  const hist = useRef(new Map<number, { temp: number[]; util: number[]; power: number[] }>());
  const [, bump] = useState(0);
  useEffect(() => {
    for (const d of devices) {
      const h = hist.current.get(d.index) ?? { temp: [], util: [], power: [] };
      h.temp.push(d.temperature_c ?? 0);
      h.util.push(d.utilization_gpu ?? 0);
      h.power.push(d.power_w ?? 0);
      for (const a of [h.temp, h.util, h.power]) if (a.length > HISTORY) a.shift();
      hist.current.set(d.index, h);
    }
    bump((n) => n + 1);
  }, [devices]);
  return { devices, history: hist.current, live: !!live?.length };
}

export function SystemPage() {
  const sys = useSystem();
  const s = sys.data;
  const { devices, history, live } = useDevices(s?.devices);
  const llm = (s?.llm ?? null) as Record<string, unknown> | null;
  const plan = llm && isPlan(llm.plan) ? (llm.plan as Plan) : null;

  return (
    <section className="page wide system">
      <div className="page-head">
        <h1>System</h1>
        {s ? (
          <span className="mono small muted">
            doli-server {s.server.version} · {s.server.git_revision} · {s.server.host}:{s.server.port} · pid {s.server.pid} · up {fmtUptime(s.server.uptime_s)}
          </span>
        ) : null}
      </div>
      {sys.isError ? <p className="danger">Cannot read the system state: {sys.error.message}</p> : null}

      <div className="system-grid">
        <section className="card devices-card" aria-label="Devices">
          <h2 className="section-title">Devices {live ? <span className="live-dot" title="live, once a second" /> : null}</h2>
          {s?.devices_error ? <p className="warn small">{s.devices_error}</p> : null}
          {devices.map((d) => <DeviceRow key={d.index} d={d} h={history.get(d.index)} plan={plan} />)}
          {!devices.length && s ? <p className="muted small">No devices reported.</p> : null}
        </section>

        <section className="card" aria-label="Engines">
          <h2 className="section-title">Engines</h2>
          <div className="engines">
            {s?.engines.llm ? <EngineCard e={s.engines.llm} /> : null}
            {s?.engines.aux ? <EngineCard e={s.engines.aux} /> : null}
          </div>
        </section>
      </div>

      <ModeCard mode={s?.context_mode} llm={llm} busy={!!s?.queue?.active} />

      <section className="card" aria-label="Placement plan">
        <h2 className="section-title">Placement plan</h2>
        {plan ? <PlanView plan={plan} devices={s?.devices ?? []} /> : <p className="muted small">{llm ? "The engine reported no plan." : "The LLM engine is not connected."}</p>}
      </section>

      <div className="system-grid">
        <section className="card" aria-label="Queue">
          <h2 className="section-title">Queue</h2>
          <QueueView q={s?.queue} />
        </section>
        <section className="card" aria-label="Telemetry">
          <h2 className="section-title">Telemetry</h2>
          <TelemetryView s={s} />
        </section>
        <section className="card" aria-label="Storage">
          <h2 className="section-title">Storage</h2>
          <StorageView st={s?.storage} />
        </section>
      </div>
    </section>
  );
}

/** Disk use of run records and the database, and the retention sweep (store/retention.h). */
function StorageView({ st }: { st: Schemas["Storage"] | undefined }) {
  if (!st) return <p className="muted small">Not measured yet (the server measures within a minute of starting).</p>;
  const sweep = st.last_sweep;
  return (
    <dl className="kv">
      <dt>run records</dt>
      <dd>
        {fmtBytes(st.runs_bytes)} · {fmtInt(st.run_dirs)} runs
        <div className="mono small muted">{st.runs_dir}</div>
      </dd>
      <dt>database</dt><dd>{st.database_bytes === null ? "—" : fmtBytes(st.database_bytes)}</dd>
      <dt>kept for</dt>
      <dd>
        {st.retention_days ? `${st.retention_days} days` : "ever (retention off)"}
        <div className="small muted">Older runs keep their summary and statistics, but not their frames (no playback or replay).</div>
      </dd>
      <dt>last cleanup</dt>
      <dd>
        {sweep ? `${fmtAgo(sweep.at)} · ${fmtInt(sweep.expired)} expired, ${fmtInt(sweep.orphans)} unreferenced, ${fmtBytes(sweep.bytes)} freed` : "not yet"}
      </dd>
      <dt>measured</dt><dd>{fmtAgo(st.measured_at)}</dd>
    </dl>
  );
}

function DeviceRow({ d, h, plan }: { d: Device; h: { temp: number[]; util: number[]; power: number[] } | undefined; plan: Plan | null }) {
  const pct = d.memory_total_mib ? (d.memory_used_mib / d.memory_total_mib) * 100 : 0;
  const role = plan ? (plan.core.index === d.index && plan.edge.index === d.index ? "core + edge" : plan.core.index === d.index ? "core" : plan.edge.index === d.index ? "edge" : null) : null;
  const color = `var(--device-${d.index % 2})`;
  const hot = (d.temperature_c ?? 0) >= 85;
  return (
    <div className="device" aria-label={`GPU ${d.index}`}>
      <div className="device-head">
        <span className="device-swatch" style={{ background: color }} />
        <strong>{d.name}</strong>
        <span className="mono small muted">GPU {d.index}{role ? ` · ${role}` : ""} · {d.pci_bus_id}</span>
      </div>
      <div className="membar" role="meter" aria-label={`GPU ${d.index} memory`} aria-valuemin={0} aria-valuemax={d.memory_total_mib} aria-valuenow={d.memory_used_mib}>
        <div className="membar-fill" style={{ width: `${pct}%`, background: color }} />
      </div>
      <div className="device-figures mono small">
        <span>{fmtInt(Math.round(d.memory_used_mib))} / {fmtInt(Math.round(d.memory_total_mib))} MiB</span>
        <span className={hot ? "danger" : ""}>{d.temperature_c ?? "—"} °C</span>
        <span>{d.utilization_gpu ?? "—"} % busy</span>
        <span>{d.power_w === null ? "—" : `${d.power_w.toFixed(0)} W`}</span>
      </div>
      {h ? (
        <div className="device-sparks">
          <span className="small muted">temp</span><Sparkline values={h.temp} max={100} color={hot ? "var(--danger)" : color} label={`GPU ${d.index} temperature`} />
          <span className="small muted">busy</span><Sparkline values={h.util} max={100} color={color} label={`GPU ${d.index} utilisation`} />
          <span className="small muted">power</span><Sparkline values={h.power} color={color} label={`GPU ${d.index} power`} />
        </div>
      ) : null}
    </div>
  );
}

function EngineCard({ e }: { e: Engine }) {
  const qc = useQueryClient();
  const restart = useMutation({
    mutationFn: (now: boolean) => api("post", "/api/system/engine/restart", { body: { role: e.role, now } }),
    onSuccess: (r) => {
      const ms = (r as Record<string, unknown>).restart_ms;
      toast(`${e.role === "llm" ? "LLM" : "Aux"} engine restarted${typeof ms === "number" ? ` in ${fmtMs(ms)}` : ""}`);
      void qc.invalidateQueries({ queryKey: keys.system });
    },
    onError: (err) => toast(`Restart failed: ${err.message}`, "error"),
  });
  const hello = (e.hello ?? {}) as Record<string, unknown>;
  const models = Array.isArray(hello.models) ? (hello.models as string[]) : [];
  const busy = restart.isPending || ["starting", "stopping"].includes(e.state);
  return (
    <div className={`engine${busy ? " spectrum-border" : ""}`} aria-label={`${e.role} engine`}>
      <div className="engine-head">
        <strong>{e.role === "llm" ? "LLM engine" : "Aux engine"}</strong>
        <span className={`status-badge ${e.state === "ready" ? "ok" : e.state}`}>{e.state}</span>
        {!e.enabled ? <span className="status-badge">disabled</span> : null}
      </div>
      <ul className="engine-models mono small">{models.map((m) => <li key={m}>{m}</li>)}</ul>
      <dl className="kv">
        <dt>pid</dt><dd>{e.pid ?? "—"}</dd>
        <dt>build</dt><dd>{typeof hello.engine_build === "string" ? hello.engine_build || "—" : "—"}</dd>
        <dt>starts</dt><dd>{e.starts}{e.consecutive_failures ? <span className="danger"> · {e.consecutive_failures} failed in a row</span> : null}</dd>
        <dt>load</dt><dd>{e.load_s.toFixed(2)} s</dd>
        <dt>ready for</dt><dd>{e.state === "ready" ? fmtUptime(e.ready_for_s) : "—"}</dd>
        {e.last_ping_ms !== null ? (<><dt>ping</dt><dd>{e.last_ping_ms.toFixed(1)} ms{e.missed_pings ? ` · ${e.missed_pings} missed` : ""}</dd></>) : null}
        {e.last_exit ? (<><dt>last exit</dt><dd>{e.last_exit}</dd></>) : null}
        {e.next_start_in_s !== undefined ? (<><dt>next start</dt><dd>in {e.next_start_in_s.toFixed(0)} s</dd></>) : null}
      </dl>
      {e.last_error ? <p className="danger small engine-error">{e.last_error}</p> : null}
      <div className="row">
        <button className="btn" disabled={busy || !e.enabled} onClick={() => restart.mutate(false)}>
          {restart.isPending ? "Restarting…" : "Restart"}
        </button>
        {e.role === "llm" ? (
          <button className="btn danger" disabled={busy || !e.enabled}
            onClick={() => window.confirm("Restart the LLM engine now? A turn that is running stops.") && restart.mutate(true)}>
            Restart now
          </button>
        ) : null}
      </div>
      {e.role === "llm" ? <p className="muted small">Restart waits for the running turn; Restart now does not.</p> : null}
    </div>
  );
}

function ModeCard({ mode, llm, busy }: { mode: Mode | undefined; llm: Record<string, unknown> | null; busy: boolean }) {
  const qc = useQueryClient();
  const [want, setWant] = useState<Mode | null>(null);
  const [drafter, setDrafter] = useState<"default" | "on" | "off">("default");
  const sw = useMutation({
    mutationFn: (m: Mode) => api("post", "/api/system/context-mode", { body: { mode: m, drafter: drafter === "default" ? null : drafter === "on" } }),
    onSuccess: (r, m) => {
      const ms = (r as Record<string, unknown>).switch_ms;
      toast(`Context mode is now ${m}${typeof ms === "number" ? ` (switched in ${fmtMs(ms)})` : ""}`);
      setWant(null);
      void qc.invalidateQueries({ queryKey: keys.system });
      void qc.invalidateQueries({ queryKey: ["settings"] });
    },
    onError: (err) => toast(`Mode switch failed: ${err.message}`, "error"),
  });
  const target = want ?? mode;
  return (
    <section className={`card mode-card${sw.isPending ? " spectrum-border" : ""}`} aria-label="Context mode">
      <h2 className="section-title">Context mode</h2>
      <div className="row mode-row">
        <div className="seg" role="group" aria-label="Context mode">
          {MODES.map((m) => (
            <button key={m} aria-pressed={target === m} disabled={sw.isPending} onClick={() => setWant(m === mode ? null : m)}>{m}</button>
          ))}
        </div>
        <label className="small muted">
          Drafter{" "}
          <select className="input" value={drafter} disabled={sw.isPending} onChange={(e) => setDrafter(e.target.value as typeof drafter)}>
            <option value="default">mode default</option>
            <option value="on">on</option>
            <option value="off">off</option>
          </select>
        </label>
        <button className="btn primary" disabled={sw.isPending || !target || (target === mode && drafter === "default")} onClick={() => target && sw.mutate(target)}>
          {sw.isPending ? "Switching…" : "Switch"}
        </button>
        <span className="mono small muted">
          {llm ? `now ${String(llm.mode ?? mode)} · ${fmtInt(llm.max_ctx as number)} tokens · drafter ${llm.drafter ? "on" : "off"} · global KV ${String(llm.global_kv ?? "—")}` : null}
        </span>
      </div>
      <p className="muted small">
        The switch goes through the queue{busy ? ", after the turn that is running," : ""} and reloads the engine's caches; chats wait meanwhile. Per-chat modes switch the
        same way when the chat sends. The default for new chats is in <Link to="/settings">Settings</Link>.
      </p>
    </section>
  );
}

function PlanView({ plan, devices }: { plan: Plan; devices: Device[] }) {
  const same = plan.core.index === plan.edge.index;
  const cards: [string, PlanDevice][] = same ? [["core + edge", plan.core]] : [["core", plan.core], ["edge", plan.edge]];
  const layers = layerMap(plan);
  const t2Used = plan.t2.kv_mib + plan.t2.experts_mib > 0;
  return (
    <div className="plan">
      <p className="small">
        <span className={`status-badge ${plan.feasible ? "ok" : "failed"}`}>{plan.feasible ? "feasible" : "not feasible"}</span>{" "}
        <span className="mono muted">mode {plan.mode} · output head on the {plan.head}</span>
        {plan.reason ? <span className="danger"> · {plan.reason}</span> : null}
      </p>
      <h3 className="tier-title">Tier 1 · GPU memory</h3>
      {cards.map(([role, d]) => {
        const total = devices.find((x) => x.index === d.index)?.memory_total_mib;
        const segs = deviceSegments(d, total);
        const sum = segs.reduce((n, x) => n + x.mib, 0);
        return (
          <div key={role} className="plan-device" aria-label={`Plan for ${role}`}>
            <div className="plan-device-head small">
              <span className="device-swatch" style={{ background: `var(--device-${d.index % 2})` }} />
              <strong>{role}</strong> <span className="muted">{d.name} · sm {d.sm}</span>
              <span className="spacer" />
              <span className="mono muted">plan {fmtInt(d.total_mib)} of {fmtInt(d.free_mib)} MiB free · margin {fmtInt(d.margin_mib)} MiB</span>
            </div>
            <div className="plan-bar">
              {segs.map((x) => (
                <div key={x.key} className={`seg-${x.key}`} style={{ flexGrow: x.mib }} title={`${x.label}: ${fmtInt(x.mib)} MiB`}>
                  {x.mib / sum > 0.07 ? <span>{x.label} {fmtInt(x.mib)}</span> : null}
                </div>
              ))}
            </div>
          </div>
        );
      })}
      <div className="plan-legend small muted">
        {["other:in use elsewhere", "reserved:reserved", "weights:weights", "head:output head", "kv:KV cache", "scratch:scratch", "staging:staging", "margin:margin"].map((x) => {
          const [k, l] = x.split(":");
          return <span key={k}><i className={`seg-${k!}`} />{l}</span>;
        })}
      </div>
      <h3 className="tier-title">Layers</h3>
      <div className="layer-map" aria-label="Layer placement">
        {layers.map((l, i) => {
          const dev = l.device === "core" ? plan.core : l.device === "edge" ? plan.edge : null;
          return (
            <div key={i} className={`layer${l.loops ? " loops" : ""}${l.hostExperts ? " host" : ""}`}
              style={dev ? { borderColor: `var(--device-${dev.index % 2})`, color: `var(--device-${dev.index % 2})`, backgroundColor: `color-mix(in srgb, var(--device-${dev.index % 2}) 14%, transparent)` } : undefined}
              title={`layer ${i}: ${l.device}${l.loops ? ", runs 3 times per token" : ""}${l.hostExperts ? ", experts in host memory" : ""}`}>
              {i}
            </div>
          );
        })}
      </div>
      <p className="muted small">
        Colour: the card a layer lives on ({same ? plan.core.name : <><span style={{ color: `var(--device-${plan.core.index % 2})` }}>core</span>, <span style={{ color: `var(--device-${plan.edge.index % 2})` }}>edge</span></>}).
        Layers 6–17 (bold outline) run three times per token. Hatched layers read their experts from host memory.
      </p>
      <h3 className="tier-title">Tier 2 · host memory</h3>
      {t2Used ? (
        <dl className="kv">
          <dt>KV cache</dt><dd>{fmtInt(plan.t2.kv_mib)} MiB · {plan.t2.kv_host_blocks.filter((b) => b > 0).length} layers with host blocks</dd>
          <dt>experts</dt><dd>{fmtInt(plan.t2.experts_mib)} MiB</dd>
          <dt>PCIe per token</dt><dd>{plan.t2.pcie_mib_per_token.toFixed(1)} MiB</dd>
        </dl>
      ) : <p className="muted small">Unused: everything fits on the cards.</p>}
      <h3 className="tier-title">Tier 3 · disk</h3>
      <p className="muted small">{plan.t3 === "unused" ? "Unused." : plan.t3}</p>
    </div>
  );
}

function QueueView({ q }: { q: Schemas["Queue"] | undefined }) {
  if (!q) return <p className="muted small">—</p>;
  const entry = (e: Schemas["QueueEntry"]) => (
    <li key={e.job_id} className="mono small">
      #{e.job_id} {e.kind}
      {e.chat_id !== undefined ? <> · <Link to={`/chat/${e.chat_id}`}>chat {e.chat_id}</Link></> : null}
      {e.running_ms !== undefined ? ` · running ${fmtMs(e.running_ms)}` : e.waited_ms !== undefined ? ` · waiting ${fmtMs(e.waited_ms)}` : ""}
    </li>
  );
  return (
    <dl className="kv">
      <dt>running</dt><dd>{q.active ? <ul className="plain">{entry(q.active)}</ul> : "nothing"}</dd>
      <dt>waiting</dt><dd>{q.waiting.length ? <ul className="plain">{q.waiting.map(entry)}</ul> : "none"}</dd>
      <dt>retrieving</dt><dd>{q.preparing.length ? <ul className="plain">{q.preparing.map(entry)}</ul> : "none"}</dd>
    </dl>
  );
}

function TelemetryView({ s }: { s: Schemas["System"] | undefined }) {
  const stats = useLiveStore((x) => x.stats) ?? s?.live;
  const llm = (s?.llm ?? {}) as Record<string, unknown>;
  if (!stats) return <p className="muted small">—</p>;
  return (
    <dl className="kv">
      <dt>ring</dt><dd>{stats.ring ? <span className="ok">attached</span> : <span className="muted">not attached</span>}</dd>
      <dt>tokens/s</dt><dd>{(stats.tps ?? 0).toFixed(1)}</dd>
      <dt>frames read</dt><dd>{fmtInt(stats.frames)}{stats.lost ? <span className="warn"> · {fmtInt(stats.lost)} lost</span> : null}</dd>
      <dt>Tier B</dt><dd>{typeof llm.tier_b_every === "number" ? `every ${llm.tier_b_every} tokens` : "—"}</dd>
    </dl>
  );
}
