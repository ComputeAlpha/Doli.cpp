import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Fragment, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, ApiError, type Schemas } from "../api/client";
import { Markdown } from "../chat/Markdown";
import { chatKeys } from "../chat/streams";
import { toast } from "../components/toasts";
import { fmtAgo, fmtInt, fmtMs } from "../format";
import { fetchRunFrames, type RunFrames } from "../telemetry/fetchFrames";
import { modelLabel, useModel } from "../api/model";
import { stageKeys } from "../dashboard/ThroughputPanel";
import { EntropyGrid, SelectBars, type QsaV2, type TiersV2 } from "../dashboard/Qwen4Panels";
import { QSA_BINS, QSA_HEADS, QSA_LAYERS, qsaLayer, stagesOf } from "../telemetry/frames";
import { MiniBars } from "./MiniBars";
import { RoutingGrid } from "./RoutingGrid";
import { runKeys, StopReason } from "./RunsPage";
import { Timeline } from "./Timeline";
import { tokenMs } from "./timeline";

type Run = Schemas["Run"];
type Replay = Schemas["ReplayResult"];
type Obj = Record<string, unknown>;
const num = (v: unknown) => (typeof v === "number" ? v : undefined);

export function RunDetail({ id }: { id: number }) {
  const run = useQuery({
    queryKey: runKeys.run(id),
    queryFn: ({ signal }) => api("get", "/api/runs/{id}", { path: { id }, signal }),
    // Aggregates are computed in the background after the run ends.
    refetchInterval: (q) => (q.state.data && q.state.data.aggregates === null && q.state.data.frame_count ? 3000 : false),
  });
  if (run.isError)
    return (
      <section className="page">
        <p className="danger">{run.error instanceof ApiError && run.error.status === 404 ? `There is no run #${id}.` : run.error.message}</p>
        <Link to="/runs">← Runs</Link>
      </section>
    );
  const r = run.data;
  return (
    <section className="page wide run-detail">
      <div className="crumbs small"><Link to="/runs">Runs</Link> /</div>
      <div className="page-head">
        <h1>Run #{id}</h1>
        {r ? (
          <span className="mono small muted">
            {r.kind}{r.replay_of !== null ? <> of <Link to={`/runs/${r.replay_of}`}>#{r.replay_of}</Link></> : null}
            {r.chat_id !== null ? <> · <Link to={`/chat/${r.chat_id}`}>chat {r.chat_id}</Link></> : null}
            {" · "}<span title={r.created_at}>{fmtAgo(r.created_at)}</span> · <StopReason r={r.stop_reason} error={r.error} />
          </span>
        ) : null}
        <span className="spacer" />
        {r ? <ReplayButton run={r} /> : null}
      </div>
      {!r ? <div className="skeleton" style={{ height: 200 }} /> : (
        <>
          {r.error ? <p className="danger">{r.error}</p> : null}
          <RunFacts r={r} />
          <ReplayInfo r={r} />
          <TimelineSection r={r} />
          <Aggregates r={r} />
          {r.chat_id !== null && r.message_id !== null ? <Answer chatId={r.chat_id} messageId={r.message_id} /> : null}
        </>
      )}
    </section>
  );
}

function RunFacts({ r }: { r: Run }) {
  const model = useModel();
  const t = r.timings as Obj;
  const spec = (t.speculative ?? null) as { drafted?: number; accepted?: number } | null;
  return (
    <div className="run-facts">
      <div className="stat-tiles">
        <Tile label="time to first token" value={fmtMs(num(t.ttft_ms))} />
        <Tile label="decode" value={num(t.decode_tps) !== undefined ? `${num(t.decode_tps)!.toFixed(1)} tok/s` : "—"} />
        <Tile label="prefill" value={num(t.prefill_tps) !== undefined ? `${fmtInt(Math.round(num(t.prefill_tps)!))} tok/s` : "—"} />
        <Tile label="total" value={fmtMs(num(t.total_ms))} />
        <Tile label="prompt tokens" value={fmtInt(r.prompt_tokens)}
          sub={r.reused_tokens ? `${fmtInt(r.reused_tokens)} reused${r.prompt_tokens ? ` (${Math.round((r.reused_tokens / r.prompt_tokens) * 100)} %)` : ""}` : undefined} />
        <Tile label="output tokens" value={fmtInt(r.output_tokens)}
          sub={num(t.reasoning_tokens) ? `${fmtInt(num(t.reasoning_tokens))} reasoning` : undefined} />
        {spec && spec.drafted ? <Tile label="drafts accepted" value={`${(((spec.accepted ?? 0) / spec.drafted) * 100).toFixed(0)} %`} sub={`${fmtInt(spec.accepted)} of ${fmtInt(spec.drafted)}`} /> : null}
      </div>
      <details className="card run-more">
        <summary className="small">Engine, sampling and timings</summary>
        <div className="run-more-body">
          <dl className="kv">
            <dt>model</dt><dd>{modelLabel(model, r.model_id)}{model && r.model_id && r.model_id !== model.id ? <span className="muted"> (not the served model)</span> : null}</dd>
            <dt>source</dt><dd>{r.source === "api" ? "OpenAI-compatible API" : "Doli"}</dd>
            {r.session_of !== null ? (
              <><dt>agent session</dt><dd>
                <Link to={`/runs?source=api&session=${r.session_of}`}>#{r.session_of}</Link>
                {r.round ? `, round ${r.round}` : ""} · {fmtInt(r.session_runs)} request{r.session_runs === 1 ? "" : "s"}
              </dd></>
            ) : null}
            <dt>engine run</dt><dd>{r.engine_run_id ?? "—"}</dd>
            <dt>engine build</dt><dd>{r.engine_build || "—"}</dd>
            <dt>plan</dt><dd>{r.plan_id ?? "—"}</dd>
            <dt>context mode</dt><dd>{r.context_mode ?? "—"}</dd>
            <dt>effort</dt><dd>{r.reasoning_effort ?? "—"}</dd>
            <dt>prompt version</dt><dd>{r.prompt_version_id !== null ? <Link to={`/settings?tab=prompts&version=${r.prompt_version_id}`}>#{r.prompt_version_id}</Link> : "built-in"}</dd>
            <dt>seed</dt><dd>{r.seed ?? "—"}</dd>
            <dt>trace</dt><dd>{r.trace_path ?? "none"}</dd>
          </dl>
          <dl className="kv">
            {Object.entries(r.sampler).filter(([k]) => k !== "seed").map(([k, v]) => (<Fragment key={k}><dt>{k}</dt><dd>{String(v)}</dd></Fragment>))}
          </dl>
          <dl className="kv">
            {(["queue_ms", "server_queue_ms", "render_ms", "prefill_ms", "generate_ms"] as const).filter((k) => num(t[k]) !== undefined).map((k) => (
              <Fragment key={k}><dt>{k.replace(/_ms$/, "").replace(/_/g, " ")}</dt><dd>{fmtMs(num(t[k]))}</dd></Fragment>
            ))}
          </dl>
        </div>
      </details>
    </div>
  );
}

function Tile({ label, value, sub }: { label: string; value: string; sub?: string | undefined }) {
  return (
    <div className="tile">
      <div className="tile-value mono">{value}</div>
      <div className="tile-label small muted">{label}{sub ? ` · ${sub}` : ""}</div>
    </div>
  );
}

function ReplayButton({ run }: { run: Run }) {
  const qc = useQueryClient();
  const replay = useMutation({
    mutationFn: () => api("post", "/api/runs/{id}/replay", { path: { id: run.id } }),
    onSuccess: (res) => {
      toast(res.match ? `Replay #${res.run_id} matches, token for token` : `Replay #${res.run_id} differs from token ${String(res.first_mismatch)}`, res.match || !res.exact_expected ? "info" : "error");
      void qc.invalidateQueries({ queryKey: runKeys.run(run.id) });
      void qc.invalidateQueries({ queryKey: ["runs", "list"] });
    },
    onError: (e) => {
      const code = e instanceof ApiError ? e.code : "";
      const why: Record<string, string> = {
        not_replayable: "This run cannot be replayed.",
        mode_mismatch: "The engine is in another context mode than this run used. Switch modes on the System screen, then replay.",
        cancelled: "The run was cancelled, so there is no complete output to compare against.",
      };
      toast(why[code] ? `${why[code]} (${e.message})` : `Replay failed: ${e.message}`, "error");
    },
  });
  const can = run.kind === "chat" || run.kind === "eval";
  return (
    <button className={`btn${replay.isPending ? " spectrum-border" : ""}`} disabled={!can || replay.isPending || run.stop_reason === "cancelled"}
      title={!can ? `A ${run.kind} run cannot be replayed` : run.stop_reason === "cancelled" ? "Cancelled runs cannot be replayed" : "Run the same prompt with the same seed and compare the tokens"}
      onClick={() => replay.mutate()}>
      {replay.isPending ? "Replaying…" : "Replay"}
    </button>
  );
}

function ReplayInfo({ r }: { r: Run }) {
  const own = (r.timings as Obj).replay as Replay | undefined;
  if (!own && !r.replays.length) return null;
  return (
    <section className="card replay-info" aria-label="Replays">
      {own ? (
        <p className="small">
          Replay of <Link to={`/runs/${r.replay_of ?? ""}`}>#{r.replay_of}</Link>:{" "}
          {own.match ? <span className="ok">identical, {fmtInt(own.replay_tokens)} tokens</span>
            : <span className={own.exact_expected ? "danger" : "warn"}>differs from token {own.first_mismatch} ({fmtInt(own.replay_tokens)} vs {fmtInt(own.original_tokens)} tokens)</span>}
          {!own.exact_expected ? <span className="muted"> · an exact match was not expected (speculation, images or reused cache)</span> : null}
        </p>
      ) : null}
      {r.replays.length ? (
        <p className="small">
          Replayed as {r.replays.map((id, i) => <span key={id}>{i ? ", " : ""}<Link to={`/runs/${id}`}>#{id}</Link></span>)}
        </p>
      ) : null}
    </section>
  );
}

function TimelineSection({ r }: { r: Run }) {
  const [state, setState] = useState<{ data?: RunFrames; error?: string; loaded: number; total: number }>({ loaded: 0, total: 0 });
  const [sel, setSel] = useState<number | null>(null);
  useEffect(() => {
    if (r.frame_count === null) return;
    const ac = new AbortController();
    setState({ loaded: 0, total: r.frame_count });
    setSel(null);
    fetchRunFrames(r.id, { signal: ac.signal, onProgress: (loaded, total) => setState((s) => ({ ...s, loaded, total })) })
      .then((data) => setState((s) => ({ ...s, data })))
      .catch((e: unknown) => { if (!ac.signal.aborted) setState((s) => ({ ...s, error: (e as Error).message })); });
    return () => ac.abort();
  }, [r.id, r.frame_count]);

  if (r.frame_count === null || state.data?.noTrace)
    return <section className="card"><h2 className="section-title">Token timeline</h2><p className="muted small">This run has no trace file, so there is no timeline.</p></section>;
  const f = state.data?.frames;
  return (
    <section className="card" aria-label="Token timeline">
      <h2 className="section-title">Token timeline</h2>
      {state.error ? <p className="danger small">{state.error}</p> : null}
      {!f && !state.error ? (
        <div className="frames-loading small muted">
          <div className="spectrum-bar" style={{ width: `${state.total ? Math.max(5, (state.loaded / state.total) * 100) : 5}%` }} />
          Loading frames {fmtInt(state.loaded)} / {fmtInt(state.total)}…
        </div>
      ) : null}
      {f ? (
        <>
          <Timeline frames={f} selected={sel} onSelect={setSel} />
          {sel !== null ? <TokenPanel f={f} i={sel} /> : <p className="muted small">Select a token to see its stages and routing.</p>}
        </>
      ) : null}
    </section>
  );
}

function TokenPanel({ f, i }: { f: NonNullable<RunFrames["frames"]>; i: number }) {
  const { stages, total } = tokenMs(f, i);
  const flags = f.flags[i]!;
  const tierB = (flags & 1) !== 0;
  return (
    <div className="token-panel">
      <div className="token-facts">
        <h3 className="small">Token {i + 1} of {f.count}</h3>
        <dl className="kv">
          <dt>position</dt><dd>{fmtInt(f.pos[i])}</dd>
          <dt>token → next</dt><dd>{f.token[i]} → {f.next[i]}</dd>
          <dt>total</dt><dd>{total.toFixed(2)} ms · round {f.roundMs[i]!.toFixed(2)} ms</dd>
          {stagesOf(f.version).map((s, k) => (s === "reserved" ? null : <Fragment key={s}><dt>{s}</dt><dd>{stages[k]!.toFixed(3)} ms</dd></Fragment>))}
          <dt>hand-offs</dt><dd>{f.hopMs[i * 2]!.toFixed(3)} / {f.hopMs[i * 2 + 1]!.toFixed(3)} ms</dd>
          <dt>speculation</dt><dd>{f.mtpLen[i] ? `draft ${f.mtpLen[i]}, accepted ${f.mtpAccepted[i]}, row ${f.mtpRow[i]}` : "plain step"}</dd>
          <dt>host memory</dt><dd>{f.t2Layers[i] || f.kvHostBlocks[i] ? `${f.t2Layers[i]} expert layers · ${f.kvHostBlocks[i]} KV blocks` : "none"}</dd>
          {f.version === 2 ? (
            <>
              <dt>cold experts</dt><dd>{Array.from(f.cold.subarray(i * f.visits, (i + 1) * f.visits)).reduce((a, b) => a + b, 0)} of {f.visits * 8} not in VRAM</dd>
              <dt>QSA host rows</dt><dd>{fmtInt(Array.from(f.qsaHostRows.subarray(i * QSA_LAYERS, (i + 1) * QSA_LAYERS)).reduce((a, b) => a + b, 0))}</dd>
              {tierB ? <><dt>K/V rows</dt><dd>{fmtInt(f.kvRowsVram[i])} VRAM · {fmtInt(f.kvRowsHost[i])} host</dd></> : null}
            </>
          ) : null}
          <dt>KV rows</dt><dd>{fmtInt(f.kvRows[i])}</dd>
          <dt>Tier B</dt><dd>{tierB ? "yes" : "no"}</dd>
        </dl>
        <p className="muted small">Token ids only: the API has no detokenizer.</p>
      </div>
      <div className="token-routing">
        <RoutingGrid frames={f} index={i} />
        {tierB && f.version === 2 ? (
          <div>
            <h3 className="small">QSA selection of token {i + 1}</h3>
            <SelectBars select={Array.from(f.qsaSelect.subarray(i * QSA_LAYERS * QSA_BINS.length, (i + 1) * QSA_LAYERS * QSA_BINS.length))} bins={QSA_BINS} />
          </div>
        ) : null}
        {tierB && f.version === 1 ? (
          <MiniBars label={`Loop change of token ${i + 1}`} labels={(k) => `L${k + 6}`} height={48}
            series={[
              { name: "pass 1 → 2", values: Array.from(f.loopDelta.subarray(i * 24, i * 24 + 12)), color: "#00e5ff" },
              { name: "pass 2 → 3", values: Array.from(f.loopDelta.subarray(i * 24 + 12, i * 24 + 24)), color: "#d500f9" },
            ]} />
        ) : null}
      </div>
    </div>
  );
}

function Aggregates({ r }: { r: Run }) {
  const a = r.aggregates as { loop_stats: Obj; throughput_breakdown: Obj; computed_at: string } | null;
  if (!a) return r.frame_count ? <p className="muted small">Aggregates are being computed…</p> : null;
  const tb = a.throughput_breakdown;
  const ms = (tb.ms_per_token ?? {}) as Record<string, number>;
  const stages = stageKeys(ms);
  const sum = stages.reduce((n, s) => n + Math.max(0, ms[s.key] ?? 0), 0);
  const ls = a.loop_stats;
  const ld = (ls.loop_delta ?? {}) as { pass12?: number[]; pass23?: number[] };
  const ro = (ls.routing_overlap ?? {}) as { pass12?: number[]; pass23?: number[]; pass13?: number[] };
  const ent = (ls.router_entropy ?? []) as number[];
  const spec = (tb.speculative ?? {}) as { rounds?: number; drafted?: number; accepted?: number };
  const spill = (tb.spill ?? {}) as { t2_layers_mean?: number; kv_host_blocks_max?: number; cold_experts_per_token?: number };
  const tiers = ls.frame_version === 2 ? (ls.tiers as TiersV2 | undefined) : undefined;
  const qsa = ls.frame_version === 2 ? (ls.qsa as QsaV2 | undefined) : undefined;
  return (
    <section className="card aggregates" aria-label="Aggregates">
      <h2 className="section-title">Where the time went <span className="muted small">({fmtInt(num(tb.tokens))} tokens, {fmtInt(num(tb.rounds))} rounds)</span></h2>
      <div className="stage-bar" role="img" aria-label="Milliseconds per token by stage">
        {stages.filter(({ key: k }) => (ms[k] ?? 0) > 0).map(({ key: k, color }) => (
          <div key={k} style={{ flexGrow: ms[k], background: color }} title={`${k}: ${ms[k]!.toFixed(3)} ms`}>
            {(ms[k] ?? 0) / sum > 0.08 ? <span>{k} {ms[k]!.toFixed(2)}</span> : null}
          </div>
        ))}
      </div>
      <p className="small muted">
        GPU {sum.toFixed(2)} ms per token · wall {num(tb.wall_ms_per_token)?.toFixed(2) ?? "—"} ms per token
        {spec.drafted ? ` · ${fmtInt(spec.accepted)} of ${fmtInt(spec.drafted)} drafts accepted` : " · no speculation"}
        {spill.t2_layers_mean || spill.kv_host_blocks_max ? ` · host spill: ${spill.t2_layers_mean?.toFixed(1)} expert layers, ${spill.kv_host_blocks_max} KV blocks` : ""}
        {typeof spill.cold_experts_per_token === "number" ? ` · ${spill.cold_experts_per_token.toFixed(2)} cold experts per token` : ""}
      </p>
      <div className="agg-charts">
        {ld.pass12 ? (
          <div>
            <h3 className="small">Loop change by core layer <span className="muted">(L2 norm, Tier B tokens)</span></h3>
            <MiniBars label="Loop change by core layer" labels={(k) => `L${k + 6}`}
              series={[{ name: "pass 1 → 2", values: ld.pass12, color: "#00e5ff" }, ...(ld.pass23 ? [{ name: "pass 2 → 3", values: ld.pass23, color: "#d500f9" }] : [])]} />
          </div>
        ) : null}
        {ro.pass12 ? (
          <div>
            <h3 className="small">Routing overlap between passes <span className="muted">(share of experts kept)</span></h3>
            <MiniBars label="Routing overlap between passes" labels={(k) => `L${k + 6}`}
              format={(v) => `${(v * 100).toFixed(0)} %`}
              series={[{ name: "1 ↔ 2", values: ro.pass12, color: "#00e5ff" }, ...(ro.pass23 ? [{ name: "2 ↔ 3", values: ro.pass23, color: "#d500f9" }] : []), ...(ro.pass13 ? [{ name: "1 ↔ 3", values: ro.pass13, color: "#3d5afe" }] : [])]} />
          </div>
        ) : null}
        {tiers?.cold_per_visit?.length ? (
          <div>
            <h3 className="small">Cold experts by layer <span className="muted">(not in VRAM, mean per token{typeof tiers.vram_share === "number" ? `; ${(tiers.vram_share * 100).toFixed(1)} % found in VRAM` : ""})</span></h3>
            <MiniBars label="Cold experts by layer" labels={(k) => `L${k}`} height={48} series={[{ name: "cold", values: tiers.cold_per_visit, color: "#ff8a00" }]} />
          </div>
        ) : null}
        {qsa?.select?.length ? (
          <div>
            <h3 className="small">QSA selection by distance <span className="muted">(Tier B tokens)</span></h3>
            <SelectBars select={qsa.select} bins={qsa.bins?.length === QSA_BINS.length ? qsa.bins : QSA_BINS} />
          </div>
        ) : null}
        {qsa?.attn_entropy?.length ? (
          <div>
            <h3 className="small">Attention entropy per QSA layer and head <span className="muted">(nats)</span></h3>
            <EntropyGrid values={qsa.attn_entropy} heads={qsa.heads ?? QSA_HEADS} label="Attention entropy per QSA layer and head" />
          </div>
        ) : null}
        {qsa?.host_rows?.some((x) => x > 0) ? (
          <div>
            <h3 className="small">Rows read from host RAM per QSA layer</h3>
            <MiniBars label="Rows read from host RAM" labels={(k) => `L${qsaLayer(k)}`} height={40} format={(v) => v.toFixed(0)} series={[{ name: "rows", values: qsa.host_rows, color: "#ff8a00" }]} />
          </div>
        ) : null}
        {ent.length === 48 || ent.length === 40 ? (
          <div>
            <h3 className="small">Router entropy by visit <span className="muted">(nats, mean over tokens)</span></h3>
            <MiniBars label="Router entropy by visit" labels={(k) => String(k)} height={48} series={[{ name: "entropy", values: ent, color: "#00ff9c" }]} />
          </div>
        ) : null}
      </div>
      <p className="muted small">Computed {fmtAgo(a.computed_at)}.</p>
    </section>
  );
}

function Answer({ chatId, messageId }: { chatId: number; messageId: number }) {
  const msgs = useQuery({
    queryKey: chatKeys.messages(chatId),
    queryFn: ({ signal }) => api("get", "/api/chats/{id}/messages", { path: { id: chatId }, signal }),
  });
  const m = msgs.data?.messages.find((x) => x.id === messageId);
  if (!m) return null;
  return (
    <details className="card run-answer">
      <summary className="small">The answer this run produced</summary>
      <div className="answer"><Markdown text={m.content} /></div>
    </details>
  );
}
